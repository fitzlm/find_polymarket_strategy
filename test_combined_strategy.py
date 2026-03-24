"""
无确认晚期反转策略 + 复合V3策略 组合测试
==========================================
1. 单独测试无确认策略的每日盈利比例 (每笔盈利50%/亏损100%)
2. 测试无确认+V3复合信号是否能提升每日盈利比例

V3策略逻辑: 连续K线方向一致(streak>=2) + 量能放大(vol_ratio>1.0) → 跟随方向
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")


# ==================== 数据获取 ====================

def fetch_1s():
    conn = psycopg2.connect(dbname="trading_bot", user="fitztalbot",
                            password="fitz-1992", host="localhost",
                            sslmode="disable")
    df = pd.read_sql("""
        SELECT time, open, close FROM klines
        WHERE symbol='BTCUSDT' AND interval='1s'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    df["time"] = df["time"].dt.tz_convert("Asia/Shanghai")
    return df


def fetch_5m():
    """获取5min K线数据 (含volume, 用于V3策略)"""
    conn = psycopg2.connect(dbname="trading_bot", user="fitztalbot",
                            password="fitz-1992", host="localhost",
                            sslmode="disable")
    df = pd.read_sql("""
        SELECT time, open, high, low, close, volume
        FROM klines WHERE symbol='BTCUSDT' AND interval='5m'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    if df["time"].dt.tz is not None:
        df["time"] = df["time"].dt.tz_convert("Asia/Shanghai")
    else:
        df["time"] = df["time"].dt.tz_localize("UTC").dt.tz_convert("Asia/Shanghai")
    return df


# ==================== 晚期反转检测 (from test_late_reversal.py) ====================

def build_bars(df_1s):
    """构建5min K线, 提取每秒快照"""
    df = df_1s.copy()
    df["bar_5m"] = df["time"].dt.floor("5min")

    bars = []
    for bar_time, grp in df.groupby("bar_5m"):
        if len(grp) < 250:
            continue
        o = grp.iloc[0]["open"]
        c = grp.iloc[-1]["close"]
        final_dir = 1 if c > o else (-1 if c < o else 0)

        snaps = {}
        for sec in range(300, 0, -1):
            t = bar_time + pd.Timedelta(seconds=sec)
            before = grp[grp["time"] <= t]
            if len(before) == 0:
                continue
            price = before.iloc[-1]["close"]
            spread = price - o
            snaps[sec] = {
                "price": price,
                "spread": spread,
                "abs_spread": abs(spread),
                "dir": 1 if spread > 0 else (-1 if spread < 0 else 0),
            }

        bars.append({
            "time": bar_time,
            "open": o, "close": c,
            "final_dir": final_dir,
            "final_spread": abs(c - o),
            "snaps": snaps,
            "date": bar_time.date(),
        })

    return bars


def detect_late_reversal(bar, stable_start=180, stable_end=270,
                          reversal_window_start=280, reversal_window_end=296,
                          confirm_secs=0, min_stable_pct=0.7):
    snaps = bar["snaps"]

    dir_counts = {1: 0, -1: 0, 0: 0}
    for sec in range(stable_start, stable_end + 1):
        s = snaps.get(sec)
        if s:
            dir_counts[s["dir"]] += 1

    total_samples = dir_counts[1] + dir_counts[-1] + dir_counts[0]
    if total_samples < (stable_end - stable_start) * 0.5:
        return None

    if dir_counts[1] > dir_counts[-1]:
        established_dir = 1
        stable_ratio = dir_counts[1] / (total_samples - dir_counts[0]) if (total_samples - dir_counts[0]) > 0 else 0
    elif dir_counts[-1] > dir_counts[1]:
        established_dir = -1
        stable_ratio = dir_counts[-1] / (total_samples - dir_counts[0]) if (total_samples - dir_counts[0]) > 0 else 0
    else:
        return None

    if stable_ratio < min_stable_pct:
        return None

    reversal_sec = None
    for sec in range(reversal_window_start, reversal_window_end + 1):
        s = snaps.get(sec)
        s_prev = snaps.get(sec - 1)
        if s is None or s_prev is None:
            continue
        if s_prev["dir"] == established_dir and s["dir"] == -established_dir:
            reversal_sec = sec
            break

    if reversal_sec is None:
        return None

    new_dir = -established_dir

    if confirm_secs > 0:
        for sec in range(reversal_sec + 1, min(reversal_sec + confirm_secs + 1, 300)):
            s = snaps.get(sec)
            if s is None:
                continue
            if s["dir"] != new_dir:
                return None

    entry_sec = min(reversal_sec + confirm_secs, 299) if confirm_secs > 0 else reversal_sec
    entry_snap = snaps.get(entry_sec)
    if entry_snap is None:
        return None

    return {
        "established_dir": established_dir,
        "new_dir": new_dir,
        "reversal_sec": reversal_sec,
        "entry_sec": entry_sec,
        "stable_ratio": stable_ratio,
        "spread_at_entry": entry_snap["abs_spread"],
    }


# ==================== V3复合策略信号 ====================

def prepare_v3(df_5m):
    """计算V3所需指标: streak + vol_ratio"""
    df = df_5m.copy()
    df["direction"] = np.sign(df["close"] - df["open"])
    df["vol_ma_10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_10"].replace(0, np.nan)

    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.iloc[i]["direction"] == df.iloc[i - 1]["direction"] and df.iloc[i]["direction"] != 0:
            streak[i] = streak[i - 1] + df.iloc[i]["direction"]
        else:
            streak[i] = df.iloc[i]["direction"]
    df["streak"] = streak
    return df


def get_v3_signals(df_5m_prepared):
    """返回 {bar_time: signal} 字典, signal=+1/-1/0
    V3信号: 用当前K线的streak和vol_ratio来预测下一根K线方向
    """
    signals = {}
    for i in range(len(df_5m_prepared)):
        row = df_5m_prepared.iloc[i]
        s, v = row["streak"], row["vol_ratio"]
        t = row["time"]
        if pd.isna(s) or pd.isna(v):
            signals[t] = 0
            continue
        if abs(s) >= 2 and v > 1.0:
            signals[t] = 1 if s > 0 else -1
        else:
            signals[t] = 0
    return signals


# ==================== 回测引擎 ====================

def run_backtest(bars, v3_signals, mode="reversal_only",
                 stable_start=180, stable_end=270,
                 reversal_ws=280, reversal_we=296,
                 min_stable_pct=0.7,
                 profit_pct=0.50, loss_pct=1.00):
    """
    mode:
      - "reversal_only": 只用晚期反转信号
      - "v3_only": 只用V3信号
      - "reversal_and_v3": 反转信号 + V3信号同方向时才下注
      - "reversal_or_v3_filter": 反转信号为主, V3不反对时下注
      - "reversal_v3_boost": 反转为主, V3同方向时加倍置信
    """
    daily = defaultdict(lambda: {"bets": 0, "wins": 0, "pnl": 0.0, "details": []})

    for bar in bars:
        if bar["final_dir"] == 0:
            continue

        rev = detect_late_reversal(bar, stable_start, stable_end,
                                    reversal_ws, reversal_we, 0, min_stable_pct)

        # 获取上一根5min K线的V3信号
        bar_time = bar["time"]
        prev_bar_time = bar_time - pd.Timedelta(minutes=5)
        v3_sig = v3_signals.get(prev_bar_time, 0)

        bet_dir = None

        if mode == "reversal_only":
            if rev is not None:
                bet_dir = rev["new_dir"]

        elif mode == "v3_only":
            if v3_sig != 0:
                bet_dir = int(v3_sig)

        elif mode == "reversal_and_v3":
            # 两个信号同方向才下注
            if rev is not None and v3_sig != 0:
                if rev["new_dir"] == int(v3_sig):
                    bet_dir = rev["new_dir"]

        elif mode == "reversal_or_v3_filter":
            # 反转信号为主, V3不反对(同向或无信号)
            if rev is not None:
                if v3_sig == 0 or int(v3_sig) == rev["new_dir"]:
                    bet_dir = rev["new_dir"]

        elif mode == "reversal_minus_v3_conflict":
            # 反转信号为主, V3反对时不下注
            if rev is not None:
                if v3_sig == 0:
                    bet_dir = rev["new_dir"]
                elif int(v3_sig) == rev["new_dir"]:
                    bet_dir = rev["new_dir"]
                # v3_sig 反对 → 不下注

        if bet_dir is None:
            continue

        win = (bet_dir == bar["final_dir"])
        pnl = profit_pct if win else -loss_pct

        d = bar["date"]
        daily[d]["bets"] += 1
        daily[d]["wins"] += 1 if win else 0
        daily[d]["pnl"] += pnl

    return dict(daily)


def summarize(daily, test_dates, label):
    """汇总并打印结果"""
    test_daily = {d: daily[d] for d in sorted(daily.keys()) if d in test_dates}
    if not test_daily:
        print(f"  {label}: 无交易")
        return None

    total_bets = sum(v["bets"] for v in test_daily.values())
    total_wins = sum(v["wins"] for v in test_daily.values())
    total_pnl = sum(v["pnl"] for v in test_daily.values())
    days = len(test_daily)
    wr = total_wins / total_bets if total_bets > 0 else 0
    avg_daily_bets = total_bets / days
    avg_daily_pnl = total_pnl / days
    profitable_days = sum(1 for v in test_daily.values() if v["pnl"] > 0)
    profit_day_pct = profitable_days / days

    return {
        "label": label,
        "total_bets": total_bets,
        "total_wins": total_wins,
        "wr": wr,
        "total_pnl": total_pnl,
        "days": days,
        "avg_daily_bets": avg_daily_bets,
        "avg_daily_pnl": avg_daily_pnl,
        "profitable_days": profitable_days,
        "profit_day_pct": profit_day_pct,
        "daily": test_daily,
    }


def print_summary_table(results):
    """打印汇总对比表"""
    print(f"\n{'策略':<35} │ {'总笔':>4} {'胜率':>5} │ {'总PnL':>7} {'日均笔':>5} {'日均PnL':>8} │ {'盈利天':>5} {'盈日%':>5}")
    print("─" * 100)
    for r in results:
        if r is None:
            continue
        print(f"  {r['label']:<33} │ {r['total_bets']:>4} {r['wr']:>4.0%} │ "
              f"{r['total_pnl']:>+7.2f} {r['avg_daily_bets']:>5.1f} {r['avg_daily_pnl']:>+8.2f} │ "
              f"{r['profitable_days']:>3}/{r['days']:<2} {r['profit_day_pct']:>4.0%}")


def print_daily_detail(result):
    """打印每日明细"""
    if result is None:
        return
    print(f"\n  [{result['label']}] 每日明细:")
    print(f"  {'日期':<12} {'笔数':>4} {'胜':>3} {'负':>3} {'胜率':>5} {'日PnL':>8} {'累计PnL':>8}")
    print(f"  {'─'*55}")
    cumul = 0.0
    for d in sorted(result["daily"].keys()):
        dd = result["daily"][d]
        t = dd["bets"]
        w = dd["wins"]
        l = t - w
        wr = w / t if t > 0 else 0
        cumul += dd["pnl"]
        bar = "█" * max(0, int(dd["pnl"] * 2)) if dd["pnl"] > 0 else "▒" * max(0, int(-dd["pnl"] * 2))
        print(f"  {str(d):<12} {t:>4} {w:>3} {l:>3} {wr:>4.0%} {dd['pnl']:>+8.2f} {cumul:>+8.2f}  {bar}")


def main():
    print("=" * 80)
    print("无确认晚期反转策略 + 复合V3策略 组合测试")
    print("赔率: 每笔盈利50%, 亏损100% (每次投资$1)")
    print("=" * 80)

    # 加载数据
    print("\n加载1s数据...")
    df_1s = fetch_1s()
    print(f"1s数据: {len(df_1s)}条, {df_1s['time'].min()} ~ {df_1s['time'].max()}")

    print("加载5m数据...")
    df_5m = fetch_5m()
    print(f"5m数据: {len(df_5m)}条")

    # 构建反转所需的bars
    print("\n构建5min K线 (含秒级快照)...")
    bars = build_bars(df_1s)
    print(f"有效5min K线: {len(bars)}根")

    # V3信号
    print("计算V3信号...")
    df_5m_prep = prepare_v3(df_5m)
    v3_signals = get_v3_signals(df_5m_prep)
    v3_active = sum(1 for v in v3_signals.values() if v != 0)
    print(f"V3信号: 共{len(v3_signals)}根, 有信号{v3_active}根 ({v3_active/len(v3_signals):.1%})")

    # 训练/测试拆分
    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    train = [b for b in bars if b["date"] in train_dates]
    test = [b for b in bars if b["date"] in test_dates]

    print(f"\n训练集: {sorted(train_dates)[0]} ~ {sorted(train_dates)[-1]} ({len(train_dates)}天)")
    print(f"测试集: {sorted(test_dates)[0]} ~ {sorted(test_dates)[-1]} ({len(test_dates)}天)")

    # ==================== 测试配置 ====================
    # 使用 3:00-4:30稳定(70%), 4:40后反转, 无确认
    cfg = {
        "stable_start": 180, "stable_end": 270,
        "reversal_ws": 280, "reversal_we": 296,
        "min_stable_pct": 0.7,
    }

    modes = [
        ("reversal_only",           "晚期反转(无确认) 单独"),
        ("v3_only",                 "V3(连续K线+量) 单独"),
        ("reversal_and_v3",         "反转 AND V3 (双信号同向)"),
        ("reversal_or_v3_filter",   "反转为主, V3不反对"),
        ("reversal_minus_v3_conflict", "反转为主, V3反对则不下"),
    ]

    # ==================== Part 1: 测试集结果 ====================
    print(f"\n\n{'='*80}")
    print("Part 1: 测试集结果对比 (赔率: 盈利50%/亏损100%)")
    print(f"{'='*80}")

    all_results = []
    for mode, label in modes:
        daily = run_backtest(test, v3_signals, mode=mode, **cfg)
        r = summarize(daily, test_dates, label)
        all_results.append(r)

    print_summary_table(all_results)

    # 打印每个策略的每日明细
    for r in all_results:
        print_daily_detail(r)

    # ==================== Part 2: 训练集验证 ====================
    print(f"\n\n{'='*80}")
    print("Part 2: 训练集验证")
    print(f"{'='*80}")

    train_results = []
    for mode, label in modes:
        daily = run_backtest(train, v3_signals, mode=mode, **cfg)
        r = summarize(daily, train_dates, label + " [训练]")
        train_results.append(r)

    print_summary_table(train_results)

    # ==================== Part 3: 参数敏感性 (其他无确认配置 + V3) ====================
    print(f"\n\n{'='*80}")
    print("Part 3: 多种无确认配置 × 策略模式对比 (测试集)")
    print(f"{'='*80}")

    configs = [
        ("3:00-4:30(70%),4:40后", 180, 270, 280, 296, 0.7),
        ("3:00-4:30(80%),4:40后", 180, 270, 280, 296, 0.8),
        ("3:00-4:40(80%),4:40后", 180, 280, 280, 296, 0.8),
        ("2:30-4:30(80%),4:40后", 150, 270, 280, 296, 0.8),
        ("3:00-4:30(70%),4:30后", 180, 270, 270, 295, 0.7),
        # 带确认的作为对照
        ("3:00-4:30(70%),4:30后,确认5s", 180, 270, 270, 295, 0.7),
        ("3:00-4:30(70%),4:30后,确认8s", 180, 270, 270, 295, 0.7),
    ]

    # 对于带确认的配置, 需要特殊处理
    print(f"\n{'配置':<28} {'模式':<20} │ {'笔':>3} {'胜率':>5} {'日均笔':>5} {'日均PnL':>8} {'盈日%':>5}")
    print("─" * 85)

    for cfg_name, ss, se, rws, rwe, msp in configs:
        confirm = 0
        if "确认5s" in cfg_name:
            confirm = 5
        elif "确认8s" in cfg_name:
            confirm = 8

        for mode_key, mode_label in [
            ("reversal_only", "反转单独"),
            ("reversal_minus_v3_conflict", "反转-V3过滤"),
        ]:
            daily_data = defaultdict(lambda: {"bets": 0, "wins": 0, "pnl": 0.0})

            for bar in test:
                if bar["final_dir"] == 0:
                    continue

                rev = detect_late_reversal(bar, ss, se, rws, rwe, confirm, msp)
                if rev is None:
                    continue

                prev_bar_time = bar["time"] - pd.Timedelta(minutes=5)
                v3_sig = v3_signals.get(prev_bar_time, 0)

                bet_dir = None
                if mode_key == "reversal_only":
                    bet_dir = rev["new_dir"]
                elif mode_key == "reversal_minus_v3_conflict":
                    if v3_sig == 0 or int(v3_sig) == rev["new_dir"]:
                        bet_dir = rev["new_dir"]

                if bet_dir is None:
                    continue

                win = (bet_dir == bar["final_dir"])
                pnl = 0.50 if win else -1.00
                d = bar["date"]
                daily_data[d]["bets"] += 1
                daily_data[d]["wins"] += 1 if win else 0
                daily_data[d]["pnl"] += pnl

            test_d = {d: daily_data[d] for d in sorted(daily_data.keys()) if d in test_dates}
            if not test_d:
                continue

            total_b = sum(v["bets"] for v in test_d.values())
            total_w = sum(v["wins"] for v in test_d.values())
            total_pnl = sum(v["pnl"] for v in test_d.values())
            days = len(test_d)
            wr = total_w / total_b if total_b > 0 else 0
            avg_db = total_b / days
            avg_dp = total_pnl / days
            prof_days = sum(1 for v in test_d.values() if v["pnl"] > 0)
            pdp = prof_days / days

            mark = " ★" if avg_dp > 0 else ""
            print(f"  {cfg_name:<26} {mode_label:<18} │ {total_b:>3} {wr:>4.0%} {avg_db:>5.1f} {avg_dp:>+8.2f} {pdp:>4.0%}{mark}")


if __name__ == "__main__":
    main()

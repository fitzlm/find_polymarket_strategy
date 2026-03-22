"""
反转策略回测
============
策略: 5min K线最后50-30秒内发生价格方向反转,
      反转后价差稳定在较小范围 → 下注反转后的方向

赔率:
  价差 < 6:  盈利40%, 亏损100% (需胜率>71.4%)
  价差 6-10: 盈利30%, 亏损100% (需胜率>76.9%)

数据: 15天1s BTC数据
训练: 前7天, 测试: 后8天
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")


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


def analyze_5m_bars(df_1s):
    """
    从1s数据构建5min K线，并分析最后50秒内的反转行为
    """
    df = df_1s.copy()
    df["bar_5m"] = df["time"].dt.floor("5min")

    bars = []
    for bar_time, grp in df.groupby("bar_5m"):
        if len(grp) < 200:  # 至少200秒数据
            continue

        bar_end = bar_time + pd.Timedelta(minutes=5)
        o = grp.iloc[0]["open"]
        c = grp.iloc[-1]["close"]
        final_dir = 1 if c > o else (-1 if c < o else 0)
        final_spread = c - o  # 有符号

        # 分析最后60秒内每秒的状态
        snapshots = []
        for sec in range(60, 0, -1):
            t = bar_end - pd.Timedelta(seconds=sec)
            before = grp[grp["time"] <= t]
            if len(before) == 0:
                continue
            price = before.iloc[-1]["close"]
            spread = price - o
            direction = 1 if spread > 0 else (-1 if spread < 0 else 0)
            snapshots.append({
                "sec_before": sec,
                "price": price,
                "spread": spread,
                "abs_spread": abs(spread),
                "dir": direction,
            })

        bars.append({
            "time": bar_time,
            "open": o,
            "close": c,
            "final_dir": final_dir,
            "final_spread": final_spread,
            "snapshots": snapshots,
            "date": bar_time.date(),
        })

    return bars


def detect_reversal_and_bet(bar, window_start=50, window_end=30,
                            check_sec=25, stable_window=5):
    """
    检测反转信号:
    1. 在 window_start ~ window_end 秒前这个窗口内, 发生了方向反转
    2. 反转后在 check_sec 秒前, 价差稳定在较小范围
    3. 如果满足条件, 返回下注方向和价差

    反转定义: 窗口开始时的方向 != check_sec时的方向
    稳定定义: check_sec前后stable_window秒内价差变化不大
    """
    snaps = {s["sec_before"]: s for s in bar["snapshots"]}

    # 窗口开始时的方向 (50秒前)
    s_start = snaps.get(window_start)
    if s_start is None:
        return None

    dir_at_start = s_start["dir"]
    if dir_at_start == 0:
        return None

    # 检查点 (25秒前) 的状态
    s_check = snaps.get(check_sec)
    if s_check is None:
        return None

    dir_at_check = s_check["dir"]
    if dir_at_check == 0:
        return None

    # 是否发生了反转
    if dir_at_start == dir_at_check:
        return None  # 没有反转

    # 检查反转确实发生在窗口内 (50-30秒前之间)
    # 找到反转发生的时刻
    reversed_at = None
    for sec in range(window_start, window_end - 1, -1):
        s = snaps.get(sec)
        s_next = snaps.get(sec - 1)
        if s and s_next and s["dir"] != 0 and s_next["dir"] != 0:
            if s["dir"] != s_next["dir"]:
                reversed_at = sec
                break

    if reversed_at is None:
        return None

    # 反转后价差稳定性检查
    # 看 check_sec 附近 stable_window 秒内价差是否稳定
    spreads_near = []
    for sec in range(check_sec + stable_window, check_sec - stable_window - 1, -1):
        s = snaps.get(sec)
        if s:
            spreads_near.append(s["abs_spread"])

    if len(spreads_near) < 3:
        return None

    avg_spread = np.mean(spreads_near)
    spread_volatility = np.std(spreads_near)

    # 最终下注: 反转后的方向
    bet_dir = dir_at_check
    bet_spread = s_check["abs_spread"]

    return {
        "bet_dir": bet_dir,
        "spread": bet_spread,
        "avg_spread": avg_spread,
        "spread_vol": spread_volatility,
        "reversed_at": reversed_at,
        "final_dir": bar["final_dir"],
    }


def run_backtest(bars, params):
    """运行回测, 返回结果"""
    window_start = params.get("window_start", 50)
    window_end = params.get("window_end", 30)
    check_sec = params.get("check_sec", 25)
    stable_window = params.get("stable_window", 5)
    spread_tiers = params.get("spread_tiers", [(0, 6, 0.40), (6, 10, 0.30)])
    max_spread_vol = params.get("max_spread_vol", 999)

    daily = defaultdict(lambda: {"bets": 0, "wins": 0, "pnl": 0.0})
    trades = []

    for bar in bars:
        if bar["final_dir"] == 0:
            continue

        sig = detect_reversal_and_bet(bar, window_start, window_end,
                                       check_sec, stable_window)
        if sig is None:
            continue

        if sig["spread_vol"] > max_spread_vol:
            continue

        # 确定赔率
        profit_pct = None
        for smin, smax, pct in spread_tiers:
            if smin <= sig["spread"] < smax:
                profit_pct = pct
                break
        if profit_pct is None:
            continue

        win = (sig["bet_dir"] == sig["final_dir"])
        pnl = profit_pct if win else -1.0

        d = bar["date"]
        daily[d]["bets"] += 1
        daily[d]["wins"] += 1 if win else 0
        daily[d]["pnl"] += pnl

        trades.append({
            "time": bar["time"], "win": win, "pnl": pnl,
            "spread": sig["spread"], "profit_pct": profit_pct,
            "date": d,
        })

    dates = sorted(daily.keys())
    dp = [daily[d]["pnl"] for d in dates]
    db = [daily[d]["bets"] for d in dates]

    total = len(trades)
    wins = sum(1 for t in trades if t["win"])

    return {
        "total": total,
        "wins": wins,
        "wr": wins / total if total > 0 else 0,
        "pnl": sum(t["pnl"] for t in trades),
        "days": len(dates),
        "avg_db": np.mean(db) if db else 0,
        "avg_dp": np.mean(dp) if dp else 0,
        "pd_pct": sum(1 for p in dp if p > 0) / len(dp) if dp else 0,
        "sharpe": np.mean(dp) / np.std(dp) if dp and np.std(dp) > 0 else 0,
        "trades": trades,
        "daily": dict(daily),
    }


def print_daily_table(result, label):
    """打印每日明细"""
    daily = result["daily"]
    if not daily:
        return
    dates = sorted(daily.keys())
    print(f"\n  {label} — 每日明细:")
    print(f"  {'日期':<12} {'笔数':>4} {'胜':>3} {'负':>3} {'胜率':>6} {'盈亏':>7}")
    print(f"  {'─'*42}")
    for d in dates:
        dd = daily[d]
        n = dd["bets"]
        w = dd["wins"]
        l = n - w
        wr = w / n if n > 0 else 0
        bar = "█" * max(0, int(dd["pnl"] * 2)) if dd["pnl"] > 0 else "▒" * max(0, int(-dd["pnl"] * 2))
        print(f"  {str(d):<12} {n:>4} {w:>3} {l:>3} {wr:>5.0%} {dd['pnl']:>+7.2f}  {bar}")


def main():
    print("加载1s数据...")
    df_1s = fetch_1s()
    print(f"数据: {len(df_1s)}条, {df_1s['time'].min()} ~ {df_1s['time'].max()}")

    print("\n构建5min K线并分析反转...")
    bars = analyze_5m_bars(df_1s)
    print(f"有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    print(f"日期范围: {dates[0]} ~ {dates[-1]}, 共{len(dates)}天")

    # 训练/测试拆分: 前7天 / 后面
    train_end = dates[6]  # 第7天(含)
    train_bars = [b for b in bars if b["date"] <= train_end]
    test_bars = [b for b in bars if b["date"] > train_end]

    train_dates = sorted(set(b["date"] for b in train_bars))
    test_dates = sorted(set(b["date"] for b in test_bars))
    print(f"\n训练集: {train_dates[0]} ~ {train_dates[-1]} ({len(train_dates)}天, {len(train_bars)}根)")
    print(f"测试集: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天, {len(test_bars)}根)")

    # ===== 先做基础统计: 反转率 =====
    print(f"\n{'='*70}")
    print("反转后方向维持率 (全量数据)")
    print(f"{'='*70}")

    for ws, we, cs in [(50, 30, 25), (50, 30, 20), (50, 30, 15),
                        (45, 25, 20), (40, 20, 15), (40, 20, 10)]:
        counts = {"total": 0, "hold": 0}
        spread_holds = defaultdict(lambda: {"total": 0, "hold": 0})

        for bar in bars:
            if bar["final_dir"] == 0: continue
            sig = detect_reversal_and_bet(bar, ws, we, cs, 5)
            if sig is None: continue
            counts["total"] += 1
            if sig["bet_dir"] == sig["final_dir"]:
                counts["hold"] += 1

            tier = "<6" if sig["spread"] < 6 else ("6-10" if sig["spread"] < 10 else ">10")
            spread_holds[tier]["total"] += 1
            if sig["bet_dir"] == sig["final_dir"]:
                spread_holds[tier]["hold"] += 1

        if counts["total"] > 0:
            print(f"\n  反转窗口{ws}-{we}s, 检查点{cs}s前:")
            print(f"    总信号: {counts['total']}, 维持率: {counts['hold']/counts['total']:.1%}")
            for tier in ["<6", "6-10", ">10"]:
                if spread_holds[tier]["total"] > 0:
                    t = spread_holds[tier]
                    print(f"    价差{tier}: {t['total']}笔, 维持率{t['hold']/t['total']:.1%}")

    # ===== 策略回测 =====
    print(f"\n\n{'='*70}")
    print("策略回测")
    print(f"{'='*70}")

    configs = [
        {"name": "基础_50-30_c25", "window_start": 50, "window_end": 30, "check_sec": 25},
        {"name": "基础_50-30_c20", "window_start": 50, "window_end": 30, "check_sec": 20},
        {"name": "基础_50-30_c15", "window_start": 50, "window_end": 30, "check_sec": 15},
        {"name": "稍晚_45-25_c20", "window_start": 45, "window_end": 25, "check_sec": 20},
        {"name": "稍晚_45-25_c15", "window_start": 45, "window_end": 25, "check_sec": 15},
        {"name": "更晚_40-20_c15", "window_start": 40, "window_end": 20, "check_sec": 15},
        {"name": "更晚_40-20_c10", "window_start": 40, "window_end": 20, "check_sec": 10},
        {"name": "最晚_35-15_c10", "window_start": 35, "window_end": 15, "check_sec": 10},
        {"name": "最晚_30-10_c8",  "window_start": 30, "window_end": 10, "check_sec": 8},
    ]

    # 不同赔率档位组合
    tier_sets = [
        ("T1_<6(40%)+6-10(30%)", [(0, 6, 0.40), (6, 10, 0.30)]),
        ("T2_<10(30%)", [(0, 10, 0.30)]),
        ("T3_<6(40%)", [(0, 6, 0.40)]),
        ("T4_<15(25%)", [(0, 15, 0.25)]),
        ("T5_<20(20%)", [(0, 20, 0.20)]),
    ]

    print(f"\n{'策略':<22} {'赔率档':>20} │ {'训笔':>4} {'训WR':>5} {'训PnL':>7} │ "
          f"{'测笔':>4} {'测WR':>5} {'测PnL':>7} {'日注':>4} {'日均$':>6} {'盈日':>4}")
    print("─" * 110)

    best_results = []
    for cfg in configs:
        for tier_name, tiers in tier_sets:
            params = {
                "window_start": cfg["window_start"],
                "window_end": cfg["window_end"],
                "check_sec": cfg["check_sec"],
                "stable_window": 5,
                "spread_tiers": tiers,
            }
            rtr = run_backtest(train_bars, params)
            rte = run_backtest(test_bars, params)

            if rte["total"] < 5:
                continue

            mark = ""
            if rte["avg_dp"] > 0 and rte["wr"] > 0.70:
                mark = " ★★"
            elif rte["avg_dp"] > 0:
                mark = " ★"

            print(f"{cfg['name']:<22} {tier_name:>20} │ "
                  f"{rtr['total']:>4} {rtr['wr']:>4.0%} {rtr['pnl']:>+7.2f} │ "
                  f"{rte['total']:>4} {rte['wr']:>4.0%} {rte['pnl']:>+7.2f} "
                  f"{rte['avg_db']:>4.1f} {rte['avg_dp']:>+6.2f} "
                  f"{rte['pd_pct']:>3.0%}{mark}")

            if rte["avg_dp"] > 0:
                best_results.append((cfg["name"], tier_name, params, rte))

    # 最佳策略每日明细
    if best_results:
        best_results.sort(key=lambda x: x[3]["avg_dp"], reverse=True)
        for name, tier, params, rte in best_results[:3]:
            print_daily_table(rte, f"{name} {tier}")

    # ===== 额外: 加入稳定性过滤 =====
    print(f"\n\n{'='*70}")
    print("加入价差稳定性过滤 (反转后价差波动小)")
    print(f"{'='*70}")

    best_cfg = configs[0]  # 用第一个配置做稳定性实验
    for max_sv in [1, 2, 3, 5, 8, 999]:
        for tier_name, tiers in tier_sets[:3]:
            params = {
                "window_start": best_cfg["window_start"],
                "window_end": best_cfg["window_end"],
                "check_sec": best_cfg["check_sec"],
                "stable_window": 5,
                "spread_tiers": tiers,
                "max_spread_vol": max_sv,
            }
            rte = run_backtest(test_bars, params)
            if rte["total"] < 3: continue
            print(f"  稳定<{max_sv:>3} {tier_name:>25}: "
                  f"{rte['total']:>3}笔 WR={rte['wr']:>4.0%} "
                  f"PnL={rte['pnl']:>+6.2f} 日均{rte['avg_dp']:>+5.2f}")


if __name__ == "__main__":
    main()

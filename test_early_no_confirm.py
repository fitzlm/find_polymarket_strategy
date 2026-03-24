"""
无确认 + 提前入场策略 — 盈利率随入场时机变化
===============================================
核心: 在Polymarket上, 入场越早(离收盘越远), 赔率越好, 盈利比例越高

同时对比两种反转检测方式:
  A. close模式: 用1s K线的收盘价判断方向 (原逻辑)
  B. extreme模式: 用1s K线的最低/最高价判断方向 (更敏感)
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")


def fetch_1s_full():
    """获取包含 open/high/low/close 的1s数据"""
    conn = psycopg2.connect(dbname="trading_bot", user="fitztalbot",
                            password="fitz-1992", host="localhost",
                            sslmode="disable")
    df = pd.read_sql("""
        SELECT time, open, high, low, close FROM klines
        WHERE symbol='BTCUSDT' AND interval='1s'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    df["time"] = df["time"].dt.tz_convert("Asia/Shanghai")
    return df


def build_bars_dual(df_1s):
    """构建5min K线, 同时保存close和extreme两套快照"""
    df = df_1s.copy()
    df["bar_5m"] = df["time"].dt.floor("5min")

    bars = []
    for bar_time, grp in df.groupby("bar_5m"):
        if len(grp) < 250:
            continue

        o = grp.iloc[0]["open"]
        c = grp.iloc[-1]["close"]
        final_dir = 1 if c > o else (-1 if c < o else 0)

        snaps_close = {}
        snaps_extreme = {}

        for sec in range(300, 0, -1):
            t = bar_time + pd.Timedelta(seconds=sec)
            before = grp[grp["time"] <= t]
            if len(before) == 0:
                continue

            row = before.iloc[-1]

            # close模式: 用收盘价
            price_c = row["close"]
            spread_c = price_c - o
            snaps_close[sec] = {
                "price": price_c,
                "spread": spread_c,
                "abs_spread": abs(spread_c),
                "dir": 1 if spread_c > 0 else (-1 if spread_c < 0 else 0),
            }

            # extreme模式: 如果此前方向是涨(spread>0), 用low判断是否跌穿;
            #              如果方向是跌(spread<0), 用high判断是否涨穿
            # 简化: 同时记录low和high相对open的关系
            low_spread = row["low"] - o
            high_spread = row["high"] - o
            # 如果low < open, 说明这1秒内价格曾低于开盘 → dir可以是-1
            # 如果high > open, 说明这1秒内价格曾高于开盘 → dir可以是+1
            # 如果两者都满足, 以close为准
            if low_spread < 0 and high_spread > 0:
                # 这1秒内穿越了open, 以close为准
                ext_dir = 1 if spread_c > 0 else (-1 if spread_c < 0 else 0)
            elif low_spread < 0:
                ext_dir = -1
            elif high_spread > 0:
                ext_dir = 1
            else:
                ext_dir = 0

            snaps_extreme[sec] = {
                "price": price_c,
                "spread": spread_c,
                "abs_spread": abs(spread_c),
                "dir": ext_dir,
                "low": row["low"],
                "high": row["high"],
                "low_spread": low_spread,
                "high_spread": high_spread,
            }

        bars.append({
            "time": bar_time,
            "open": o, "close": c,
            "final_dir": final_dir,
            "final_spread": abs(c - o),
            "snaps_close": snaps_close,
            "snaps_extreme": snaps_extreme,
            "date": bar_time.date(),
        })

    return bars


def profit_ratio(secs_before_close):
    """根据入场时距离收盘的秒数, 估算Polymarket盈利比例"""
    if secs_before_close <= 0:
        return 0.05
    elif secs_before_close <= 5:
        return 0.05 + (0.20 - 0.05) * (secs_before_close / 5)
    elif secs_before_close <= 15:
        return 0.20 + (0.50 - 0.20) * ((secs_before_close - 5) / 10)
    elif secs_before_close <= 30:
        return 0.50 + (1.00 - 0.50) * ((secs_before_close - 15) / 15)
    elif secs_before_close <= 60:
        return 1.00 + (1.20 - 1.00) * ((secs_before_close - 30) / 30)
    else:
        return 1.20


def detect_reversal(snaps, stable_start, stable_end,
                     reversal_window_start, reversal_window_end,
                     min_stable_pct):
    """通用反转检测 (无确认), 传入哪套snaps就用哪套"""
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
        non_zero = total_samples - dir_counts[0]
        stable_ratio = dir_counts[1] / non_zero if non_zero > 0 else 0
    elif dir_counts[-1] > dir_counts[1]:
        established_dir = -1
        non_zero = total_samples - dir_counts[0]
        stable_ratio = dir_counts[-1] / non_zero if non_zero > 0 else 0
    else:
        return None

    if stable_ratio < min_stable_pct:
        return None

    for sec in range(reversal_window_start, reversal_window_end + 1):
        s = snaps.get(sec)
        s_prev = snaps.get(sec - 1)
        if s is None or s_prev is None:
            continue
        if s_prev["dir"] == established_dir and s["dir"] == -established_dir:
            secs_left = 300 - sec
            return {
                "established_dir": established_dir,
                "new_dir": -established_dir,
                "reversal_sec": sec,
                "entry_sec": sec,
                "stable_ratio": stable_ratio,
                "spread_at_entry": s["abs_spread"],
                "secs_before_close": secs_left,
                "profit_if_win": profit_ratio(secs_left),
            }

    return None


def run_strategy(bars, snaps_key, ss, se, rws, rwe, msp, dates_set):
    """对一组bars运行策略, 返回统计"""
    trades = []
    daily = defaultdict(lambda: {"w": 0, "l": 0})

    for bar in bars:
        if bar["final_dir"] == 0:
            continue
        if bar["date"] not in dates_set:
            continue
        snaps = bar[snaps_key]
        rev = detect_reversal(snaps, ss, se, rws, rwe, msp)
        if rev is None:
            continue
        win = (rev["new_dir"] == bar["final_dir"])
        trades.append({
            "win": win,
            "date": bar["date"],
            "secs_before_close": rev["secs_before_close"],
            "profit_if_win": rev["profit_if_win"],
        })
        if win:
            daily[bar["date"]]["w"] += 1
        else:
            daily[bar["date"]]["l"] += 1

    return trades, daily


def calc_stats(trades, n_days):
    """计算统计指标"""
    if not trades:
        return None
    n = len(trades)
    wins = sum(1 for t in trades if t["win"])
    wr = wins / n
    per_day = n / n_days
    avg_secs = np.mean([t["secs_before_close"] for t in trades])
    avg_profit = np.mean([t["profit_if_win"] for t in trades])

    ev_fixed = (wr * 0.5) - ((1 - wr) * 1.0)
    daily_ev_fixed = ev_fixed * per_day

    total_pnl_var = sum(t["profit_if_win"] if t["win"] else -1.0 for t in trades)
    ev_var = total_pnl_var / n
    daily_ev_var = total_pnl_var / n_days

    return {
        "n": n, "wins": wins, "wr": wr, "per_day": per_day,
        "avg_secs": avg_secs, "avg_profit": avg_profit,
        "ev_fixed": ev_fixed, "daily_ev_fixed": daily_ev_fixed,
        "ev_var": ev_var, "daily_ev_var": daily_ev_var,
    }


def main():
    print("=" * 130)
    print("无确认 + 提前入场策略 (close vs extreme 对比)")
    print("=" * 130)

    print("\n盈利率模型:")
    for s in [5, 10, 15, 20, 25, 30, 40, 50, 60]:
        print(f"  距收盘{s:>2}s → 盈利率 {profit_ratio(s):.0%}")

    print("\n加载1s数据 (含high/low)...")
    df_1s = fetch_1s_full()
    print(f"数据: {len(df_1s)}条, {df_1s['time'].min()} ~ {df_1s['time'].max()}")

    # 检查high/low是否有数据
    has_hl = df_1s["high"].notna().all() and df_1s["low"].notna().all()
    print(f"high/low数据: {'有' if has_hl else '无'}")

    print("\n构建5min K线 (双模式快照)...")
    bars = build_bars_dual(df_1s)
    print(f"有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    n_train_days = len(train_dates)
    n_test_days = len(test_dates)

    print(f"训练集: {sorted(train_dates)[0]} ~ {sorted(train_dates)[-1]} ({n_train_days}天)")
    print(f"测试集: {sorted(test_dates)[0]} ~ {sorted(test_dates)[-1]} ({n_test_days}天)")

    # ========================================================================
    # 参数配置
    # ========================================================================
    configs = []
    for ss in [60, 90, 120, 150, 180]:
        for se in [200, 210, 220, 230, 240, 250, 260, 270, 280]:
            if se <= ss + 30:
                continue
            for rwe_offset in [20, 25, 30]:
                rwe = min(se + rwe_offset, 296)
                if rwe <= se + 5:
                    continue
                for msp in [0.7, 0.8, 0.9]:
                    configs.append((ss, se, se, rwe, msp))

    modes = [
        ("close", "snaps_close"),
        ("extreme", "snaps_extreme"),
    ]

    # ========================================================================
    # 第一部分: close vs extreme 全面对比
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("第一部分: close模式 vs extreme模式 全面对比")
    print("close: 用1s收盘价判断方向翻转")
    print("extreme: 用1s最低/最高价判断方向翻转 (更敏感, 可更早检测到穿越)")
    print(f"{'='*130}")

    all_results = []

    for ss, se, rws, rwe, msp in configs:
        for mode_name, snaps_key in modes:
            tr_trades, _ = run_strategy(bars, snaps_key, ss, se, rws, rwe, msp, train_dates)
            te_trades, te_daily = run_strategy(bars, snaps_key, ss, se, rws, rwe, msp, test_dates)

            if len(tr_trades) < 10 or len(te_trades) < 10:
                continue

            tr = calc_stats(tr_trades, n_train_days)
            te = calc_stats(te_trades, n_test_days)

            all_results.append({
                "params": (ss, se, rws, rwe, msp),
                "mode": mode_name,
                "tr": tr, "te": te,
                "te_trades": te_trades, "te_daily": te_daily,
            })

    # 按可变赔率日EV排序
    all_results.sort(key=lambda x: -x["te"]["daily_ev_var"])

    # 筛选测试集胜率>60%
    good = [r for r in all_results if r["te"]["wr"] >= 0.60 and r["te"]["n"] >= 20]

    print(f"\n测试集胜率≥60%且≥20笔 (共{len(good)}个, 按可变赔率日EV降序):")
    print(f"\n{'排':>2} {'模式':<8} {'配置':<38} │ {'训天':>3} {'训笔':>4} {'训日均':>5} {'训胜率':>5} │ {'测天':>3} {'测笔':>4} {'测日均':>5} {'测胜率':>5} │ {'剩余秒':>5} {'盈利率':>5} │ {'固EV/笔':>7} {'固日EV':>6} │ {'变EV/笔':>7} {'变日EV':>6}")
    print("─" * 150)

    for i, r in enumerate(good[:60], 1):
        ss, se, rws, rwe, msp = r["params"]
        ss_m = f"{ss//60}:{ss%60:02d}"
        se_m = f"{se//60}:{se%60:02d}"
        desc = f"{ss_m}-{se_m}稳({msp:.0%}) {se_m}反转"
        tr, te = r["tr"], r["te"]
        gap = abs(tr["wr"] - te["wr"])
        mark = " ★★" if te["daily_ev_var"] > 3 and gap < 0.08 else (" ★" if te["daily_ev_var"] > 1 else "")

        print(f"  {i:>2} {r['mode']:<7} {desc:<37} │ {n_train_days:>3} {tr['n']:>4} {tr['per_day']:>5.1f} {tr['wr']:>4.1%} │ {n_test_days:>3} {te['n']:>4} {te['per_day']:>5.1f} {te['wr']:>4.1%} │ {te['avg_secs']:>4.1f}s {te['avg_profit']:>4.0%} │ {te['ev_fixed']:>6.1%} {te['daily_ev_fixed']:>5.2f} │ {te['ev_var']:>6.1%} {te['daily_ev_var']:>5.2f}{mark}")

    # ========================================================================
    # 第二部分: 同配置 close vs extreme 直接对比
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("第二部分: 同参数下 close vs extreme 直接对比")
    print(f"{'='*130}")

    # 收集同参数的close和extreme结果
    by_params = defaultdict(dict)
    for r in all_results:
        key = r["params"]
        by_params[key][r["mode"]] = r

    # 找到两种模式都有结果、且至少一种测试EV>0的
    compare_pairs = []
    for key, modes_dict in by_params.items():
        if "close" in modes_dict and "extreme" in modes_dict:
            c = modes_dict["close"]
            e = modes_dict["extreme"]
            if c["te"]["daily_ev_var"] > 0 or e["te"]["daily_ev_var"] > 0:
                compare_pairs.append((key, c, e))

    compare_pairs.sort(key=lambda x: -max(x[1]["te"]["daily_ev_var"], x[2]["te"]["daily_ev_var"]))

    print(f"\n{'配置':<38} │ {'close':^42} │ {'extreme':^42} │ {'差异':>6}")
    print(f"{'':38} │ {'训日均':>5} {'训胜率':>5} {'测日均':>5} {'测胜率':>5} {'变日EV':>7} │ {'训日均':>5} {'训胜率':>5} {'测日均':>5} {'测胜率':>5} {'变日EV':>7} │ {'ext-cls':>6}")
    print("─" * 140)

    for key, c, e in compare_pairs[:40]:
        ss, se, rws, rwe, msp = key
        ss_m = f"{ss//60}:{ss%60:02d}"
        se_m = f"{se//60}:{se%60:02d}"
        desc = f"{ss_m}-{se_m}稳({msp:.0%}) {se_m}反转"
        ct, et = c["tr"], c["te"]
        et_tr, et_te = e["tr"], e["te"]
        diff = et_te["daily_ev_var"] - et["daily_ev_var"]
        diff_str = f"+{diff:.2f}" if diff >= 0 else f"{diff:.2f}"
        better = "←ext" if diff > 0.5 else ("←cls" if diff < -0.5 else "≈")

        print(f"  {desc:<36} │ {ct['per_day']:>5.1f} {ct['wr']:>4.1%} {et['per_day']:>5.1f} {et['wr']:>4.1%} {et['daily_ev_var']:>6.2f} │ {et_tr['per_day']:>5.1f} {et_tr['wr']:>4.1%} {et_te['per_day']:>5.1f} {et_te['wr']:>4.1%} {et_te['daily_ev_var']:>6.2f} │ {diff_str:>5} {better}")

    # ========================================================================
    # 第三部分: Top 15 策略盈利明细表
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("第三部分: Top 15 策略盈利明细")
    print(f"{'='*130}")

    top = good[:15]
    for i, r in enumerate(top, 1):
        ss, se, rws, rwe, msp = r["params"]
        ss_m = f"{ss//60}:{ss%60:02d}"
        se_m = f"{se//60}:{se%60:02d}"
        desc = f"{ss_m}-{se_m}稳({msp:.0%}) {se_m}反转"
        tr, te = r["tr"], r["te"]

        print(f"\n{'─'*90}")
        print(f"  #{i} [{r['mode']}] {desc}")
        print(f"{'─'*90}")
        print(f"  训练集: {n_train_days}天, {tr['n']}笔, 日均{tr['per_day']:.1f}笔, 胜率{tr['wr']:.1%}")
        print(f"  测试集: {n_test_days}天, {te['n']}笔, 日均{te['per_day']:.1f}笔, 胜率{te['wr']:.1%}")
        print(f"  平均入场: 距收盘{te['avg_secs']:.1f}秒, 平均盈利率{te['avg_profit']:.0%}")
        print(f"  训测胜率差: {abs(tr['wr'] - te['wr']):.1%}")
        print(f"  固定赔率(+50%/-100%): EV {te['ev_fixed']:.1%}/笔, 日EV {te['daily_ev_fixed']:.2f}")
        print(f"  可变赔率(按时间):     EV {te['ev_var']:.1%}/笔, 日EV {te['daily_ev_var']:.2f}")

        # 每日明细
        daily_data = defaultdict(lambda: {"wins": 0, "losses": 0, "pnl_fixed": 0, "pnl_var": 0, "secs": []})
        for t in r["te_trades"]:
            d = t["date"]
            if t["win"]:
                daily_data[d]["wins"] += 1
                daily_data[d]["pnl_fixed"] += 0.5
                daily_data[d]["pnl_var"] += t["profit_if_win"]
            else:
                daily_data[d]["losses"] += 1
                daily_data[d]["pnl_fixed"] -= 1.0
                daily_data[d]["pnl_var"] -= 1.0
            daily_data[d]["secs"].append(t["secs_before_close"])

        print(f"\n  {'日期':<12} │ {'笔数':>4} {'胜':>3} {'负':>3} {'胜率':>5} │ {'固定PnL':>7} │ {'可变PnL':>7} │ {'平均剩余秒':>8} │ {'平均盈利率':>8}")
        print(f"  {'─'*85}")

        total_pf, total_pv = 0, 0
        profit_days_f, profit_days_v = 0, 0

        for d in sorted(daily_data.keys()):
            dd = daily_data[d]
            n = dd["wins"] + dd["losses"]
            wr = dd["wins"] / n if n > 0 else 0
            avg_s = np.mean(dd["secs"])
            avg_pr = np.mean([profit_ratio(s) for s in dd["secs"]])
            total_pf += dd["pnl_fixed"]
            total_pv += dd["pnl_var"]
            if dd["pnl_fixed"] >= 0: profit_days_f += 1
            if dd["pnl_var"] >= 0: profit_days_v += 1
            pf = "+" if dd["pnl_fixed"] >= 0 else ""
            pv = "+" if dd["pnl_var"] >= 0 else ""
            bar_vis = "█" * dd["wins"] + "░" * dd["losses"]
            print(f"  {d}  │ {n:>4} {dd['wins']:>3} {dd['losses']:>3} {wr:>4.0%} │ {pf}{dd['pnl_fixed']:>6.2f} │ {pv}{dd['pnl_var']:>6.2f} │ {avg_s:>7.1f}s │ {avg_pr:>7.0%}  {bar_vis}")

        td = len(daily_data)
        print(f"  {'─'*85}")
        print(f"  {'合计':<12} │ {te['n']:>4}                │ {'+' if total_pf>=0 else ''}{total_pf:>6.2f} │ {'+' if total_pv>=0 else ''}{total_pv:>6.2f}")
        print(f"  盈利天数(固定): {profit_days_f}/{td}={profit_days_f/td:.0%}, 盈利天数(可变): {profit_days_v}/{td}={profit_days_v/td:.0%}")

    # ========================================================================
    # 第四部分: 汇总对比表
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("第四部分: 策略汇总对比表")
    print("=" * 130)
    print(f"  盈利率模型: 赢+{profit_ratio(60):.0%}(60s前)~+{profit_ratio(10):.0%}(10s前), 输-100%")

    print(f"\n{'排':>2} {'模式':<7} {'配置':<35} │ {'训练天':>4} {'训笔':>4} {'训日均':>5} {'训胜率':>5} │ {'测试天':>4} {'测笔':>4} {'测日均':>5} {'测胜率':>5} │ {'距盘':>4} {'盈率':>4} │ {'固日EV':>6} │ {'变日EV':>6}")
    print("─" * 135)

    for i, r in enumerate(top[:20], 1):
        ss, se, rws, rwe, msp = r["params"]
        ss_m = f"{ss//60}:{ss%60:02d}"
        se_m = f"{se//60}:{se%60:02d}"
        desc = f"{ss_m}-{se_m}稳({msp:.0%}) {se_m}反转"
        tr, te = r["tr"], r["te"]
        gap = abs(tr["wr"] - te["wr"])
        mark = " ★★" if te["daily_ev_var"] > 5 else (" ★" if te["daily_ev_var"] > 3 else "")

        print(f"  {i:>2} {r['mode']:<6} {desc:<34} │ {n_train_days:>4} {tr['n']:>4} {tr['per_day']:>5.1f} {tr['wr']:>4.1%} │ {n_test_days:>4} {te['n']:>4} {te['per_day']:>5.1f} {te['wr']:>4.1%} │ {te['avg_secs']:>3.0f}s {te['avg_profit']:>3.0%} │ {te['daily_ev_fixed']:>5.2f} │ {te['daily_ev_var']:>5.2f}{mark}")

    # ========================================================================
    # 第五部分: 敏感度分析
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("第五部分: 敏感度分析 — 不同盈利率曲线")
    print("=" * 130)

    def profit_conservative(secs):
        return profit_ratio(secs) * 0.7

    def profit_optimistic(secs):
        return min(profit_ratio(secs) * 1.3, 1.5)

    scenarios = [("保守×0.7", profit_conservative), ("基准", profit_ratio), ("乐观×1.3", profit_optimistic)]

    print(f"\n{'排':>2} {'模式':<7} {'配置':<35} │ {'测胜率':>5} {'测日均':>5} │", end="")
    for name, _ in scenarios:
        print(f" {name+' 日EV':>12} │", end="")
    print()
    print("─" * 120)

    for i, r in enumerate(top[:20], 1):
        ss, se, rws, rwe, msp = r["params"]
        ss_m = f"{ss//60}:{ss%60:02d}"
        se_m = f"{se//60}:{se%60:02d}"
        desc = f"{ss_m}-{se_m}稳({msp:.0%}) {se_m}反转"
        te = r["te"]

        print(f"  {i:>2} {r['mode']:<6} {desc:<34} │ {te['wr']:>4.1%} {te['per_day']:>5.1f} │", end="")
        for name, pfunc in scenarios:
            pnl = sum(pfunc(t["secs_before_close"]) if t["win"] else -1.0 for t in r["te_trades"])
            daily = pnl / n_test_days
            print(f" {daily:>10.2f}/d │", end="")
        print()

    print(f"\n\n{'='*130}")
    print("完成!")
    print(f"{'='*130}")


if __name__ == "__main__":
    main()

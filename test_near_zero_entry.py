"""
接近零点入场策略 — "Price to Beat"线突破前入场
=============================================
核心思路: 稳定期|spread|较大(如>5), 当|spread|缩小到接近0(如<2)时,
认为价格即将穿越"price to beat"线, 在穿越前入场.
此时反转尚未发生(spread仍同号), 但入场更早, 盈利比例按100%计.

与之前收缩策略的区别:
  - 之前: 收缩到peak的X% (相对阈值, 如peak的10%)
  - 现在: |spread|降到绝对阈值以下 (如<2), 且之前|spread|>某值

盈利: 固定100%, 亏损: 100%
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

PROFIT_RATIO = 1.00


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


def build_bars(df_1s):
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
                "price": price, "spread": spread,
                "abs_spread": abs(spread),
                "dir": 1 if spread > 0 else (-1 if spread < 0 else 0),
            }
        bars.append({
            "time": bar_time, "open": o, "close": c,
            "final_dir": final_dir, "snaps": snaps,
            "date": bar_time.date(), "hour": bar_time.hour,
        })
    return bars


def get_stable_dir(snaps, stable_start, stable_end, min_stable_pct):
    dir_counts = {1: 0, -1: 0, 0: 0}
    for sec in range(stable_start, stable_end + 1):
        s = snaps.get(sec)
        if s:
            dir_counts[s["dir"]] += 1
    total = dir_counts[1] + dir_counts[-1] + dir_counts[0]
    if total < (stable_end - stable_start) * 0.5:
        return None
    if dir_counts[1] > dir_counts[-1]:
        ed = 1
        nz = total - dir_counts[0]
        sr = dir_counts[1] / nz if nz > 0 else 0
    elif dir_counts[-1] > dir_counts[1]:
        ed = -1
        nz = total - dir_counts[0]
        sr = dir_counts[-1] / nz if nz > 0 else 0
    else:
        return None
    if sr < min_stable_pct:
        return None
    return ed, sr


def calc_stats(results, n_days):
    if not results:
        return None
    wins = sum(1 for r in results if r["win"])
    total = len(results)
    wr = wins / total
    pnl = sum(r["pnl"] for r in results)
    avg_secs = np.mean([r["secs_before"] for r in results])
    day_pnl = defaultdict(float)
    for r in results:
        day_pnl[r["date"]] += r["pnl"]
    profit_days = sum(1 for v in day_pnl.values() if v > 0)
    return {
        "trades": total, "daily": total / n_days, "wr": wr,
        "pnl": pnl, "daily_ev": pnl / n_days, "avg_secs": avg_secs,
        "profit_days": profit_days, "total_days": n_days,
    }


def print_header():
    print(f"{'描述':<60}│ {'训笔':>5} {'训日均':>6} {'训胜率':>6} {'训日EV':>7} {'训盈日':>5} │"
          f" {'测笔':>5} {'测日均':>6} {'测胜率':>6} {'测日EV':>7} {'测盈日':>5} │ {'距盘':>4}")
    print("─" * 145)


def print_row(desc, tr, te):
    if tr is None or te is None:
        return
    star = ""
    if te["daily_ev"] > 5: star = " ★★"
    elif te["daily_ev"] > 2: star = " ★"
    print(f"  {desc:<58}│ {tr['trades']:>4} {tr['daily']:>5.1f} {tr['wr']:>5.1%}"
          f" {tr['daily_ev']:>+6.2f} {tr['profit_days']:>2}/{tr['total_days']} │"
          f" {te['trades']:>4} {te['daily']:>5.1f} {te['wr']:>5.1%}"
          f" {te['daily_ev']:>+6.2f} {te['profit_days']:>2}/{te['total_days']} │"
          f" {te['avg_secs']:>3.0f}s{star}")


def main():
    print("=" * 145)
    print(f"接近零点入场策略 — spread从高值降到接近0时入场 (盈利{PROFIT_RATIO:.0%}, 亏损100%)")
    print("=" * 145)

    print("\n加载数据...")
    df_1s = fetch_1s()
    bars = build_bars(df_1s)
    print(f"数据: {len(df_1s)}条, 有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    n_train = len(dates[:mid])
    n_test = len(dates[mid:])
    print(f"训练: {dates[0]}~{dates[mid-1]} ({n_train}天)")
    print(f"测试: {dates[mid]}~{dates[-1]} ({n_test}天)")

    # 先看spread的分布, 了解合理的阈值
    print(f"\n\n{'='*145}")
    print("参考: 稳定期内spread绝对值的分布")
    print(f"{'='*145}")
    all_stable_spreads = []
    for bar in bars:
        snaps = bar["snaps"]
        for sec in range(180, 221):
            s = snaps.get(sec)
            if s:
                all_stable_spreads.append(s["abs_spread"])
    arr = np.array(all_stable_spreads)
    print(f"  稳定期(3:00-3:40) |spread| 统计:")
    print(f"  mean={arr.mean():.2f}, median={np.median(arr):.2f}, "
          f"p25={np.percentile(arr,25):.2f}, p75={np.percentile(arr,75):.2f}, "
          f"p90={np.percentile(arr,90):.2f}, max={arr.max():.2f}")

    # =========================================================================
    # 测试1: 基础 — 稳定期|spread|均值>X, 监控期|spread|<Y时入场
    # 稳定期确定方向 + 确认spread够大, 然后等spread缩到接近0
    # =========================================================================
    print(f"\n\n{'='*145}")
    print("测试1: 稳定期方向+spread均值>min_avg, 当|spread|<entry_thr时入场(spread仍同号)")
    print(f"{'='*145}\n")

    stable_windows = [
        (180, 220, 221, "3:00-3:40稳 3:40监"),
        (180, 240, 241, "3:00-4:00稳 4:00监"),
        (120, 220, 221, "2:00-3:40稳 3:40监"),
        (1,   180, 181, "0:00-3:00稳 3:00监"),
    ]
    min_avg_spreads = [3, 5, 8, 10]
    entry_thresholds = [1, 2, 3, 5]

    print_header()
    for ss, se, ms, slabel in stable_windows:
        for min_avg in min_avg_spreads:
            for entry_thr in entry_thresholds:
                if entry_thr >= min_avg:
                    continue
                desc = f"{slabel} 均|sp|>{min_avg} 入|sp|<{entry_thr}"

                tr_res, te_res = [], []
                for bar in bars:
                    if bar["final_dir"] == 0:
                        continue
                    snaps = bar["snaps"]
                    is_train = bar["date"] in train_dates
                    is_test = bar["date"] in test_dates
                    if not is_train and not is_test:
                        continue

                    sd = get_stable_dir(snaps, ss, se, 0.70)
                    if sd is None:
                        continue
                    ed, sr = sd

                    # 稳定期|spread|均值
                    spreads = []
                    for sec in range(ss, se + 1):
                        s = snaps.get(sec)
                        if s:
                            spreads.append(s["abs_spread"])
                    if not spreads or np.mean(spreads) < min_avg:
                        continue

                    # 监控期: 找|spread|<entry_thr且方向仍同号的入场点
                    entry_sec = None
                    for sec in range(ms, 296):
                        s = snaps.get(sec)
                        if s is None:
                            continue
                        directed = s["spread"] * ed
                        if directed <= 0:
                            break  # 已反转, 不算
                        if directed < entry_thr:
                            entry_sec = sec
                            break
                    if entry_sec is None:
                        continue

                    secs_before = 300 - entry_sec
                    bet_dir = -ed
                    win = (bar["final_dir"] == bet_dir)
                    result = {
                        "win": win, "entry_sec": entry_sec, "secs_before": secs_before,
                        "pnl": PROFIT_RATIO if win else -1.0, "date": bar["date"],
                    }
                    if is_train:
                        tr_res.append(result)
                    else:
                        te_res.append(result)

                tr = calc_stats(tr_res, n_train)
                te = calc_stats(te_res, n_test)
                print_row(desc, tr, te)
        print()

    # =========================================================================
    # 测试2: 用peak而非均值 — 稳定期peak>X, |spread|<Y入场
    # =========================================================================
    print(f"\n{'='*145}")
    print("测试2: 稳定期peak|spread|>min_peak, 当|spread|<entry_thr时入场")
    print(f"{'='*145}\n")

    min_peaks = [5, 8, 10, 15]

    print_header()
    for ss, se, ms, slabel in stable_windows:
        for min_pk in min_peaks:
            for entry_thr in [1, 2, 3, 5]:
                if entry_thr >= min_pk:
                    continue
                desc = f"{slabel} peak>{min_pk} 入|sp|<{entry_thr}"

                tr_res, te_res = [], []
                for bar in bars:
                    if bar["final_dir"] == 0:
                        continue
                    snaps = bar["snaps"]
                    is_train = bar["date"] in train_dates
                    is_test = bar["date"] in test_dates
                    if not is_train and not is_test:
                        continue

                    sd = get_stable_dir(snaps, ss, se, 0.70)
                    if sd is None:
                        continue
                    ed, sr = sd

                    # 稳定期peak
                    peak = 0
                    for sec in range(ss, se + 1):
                        s = snaps.get(sec)
                        if s:
                            d = s["spread"] * ed
                            if d > peak:
                                peak = d
                    if peak < min_pk:
                        continue

                    entry_sec = None
                    for sec in range(ms, 296):
                        s = snaps.get(sec)
                        if s is None:
                            continue
                        directed = s["spread"] * ed
                        if directed <= 0:
                            break
                        if directed < entry_thr:
                            entry_sec = sec
                            break
                    if entry_sec is None:
                        continue

                    secs_before = 300 - entry_sec
                    bet_dir = -ed
                    win = (bar["final_dir"] == bet_dir)
                    result = {
                        "win": win, "entry_sec": entry_sec, "secs_before": secs_before,
                        "pnl": PROFIT_RATIO if win else -1.0, "date": bar["date"],
                    }
                    if is_train:
                        tr_res.append(result)
                    else:
                        te_res.append(result)

                tr = calc_stats(tr_res, n_train)
                te = calc_stats(te_res, n_test)
                print_row(desc, tr, te)
        print()

    # =========================================================================
    # 测试3: peak扩展到监控前 — peak可能在稳定期后继续增长
    # =========================================================================
    print(f"\n{'='*145}")
    print("测试3: peak取到监控开始前(稳定期外也算), 入场用绝对阈值")
    print(f"{'='*145}\n")

    extended_configs = [
        (180, 220, 240, 241, "3:00-3:40稳 peak至4:00 4:00监"),
        (180, 220, 260, 261, "3:00-3:40稳 peak至4:20 4:20监"),
        (1,   180, 220, 221, "0:00-3:00稳 peak至3:40 3:40监"),
        (1,   180, 240, 241, "0:00-3:00稳 peak至4:00 4:00监"),
        (120, 200, 240, 241, "2:00-3:20稳 peak至4:00 4:00监"),
    ]

    print_header()
    for ss, se, pe, ms, slabel in extended_configs:
        for min_pk in [5, 8, 10, 15]:
            for entry_thr in [1, 2, 3, 5]:
                if entry_thr >= min_pk:
                    continue
                desc = f"{slabel} pk>{min_pk} 入<{entry_thr}"

                tr_res, te_res = [], []
                for bar in bars:
                    if bar["final_dir"] == 0:
                        continue
                    snaps = bar["snaps"]
                    is_train = bar["date"] in train_dates
                    is_test = bar["date"] in test_dates
                    if not is_train and not is_test:
                        continue

                    sd = get_stable_dir(snaps, ss, se, 0.70)
                    if sd is None:
                        continue
                    ed, sr = sd

                    peak = 0
                    for sec in range(ss, pe + 1):
                        s = snaps.get(sec)
                        if s:
                            d = s["spread"] * ed
                            if d > peak:
                                peak = d
                    if peak < min_pk:
                        continue

                    entry_sec = None
                    for sec in range(ms, 296):
                        s = snaps.get(sec)
                        if s is None:
                            continue
                        directed = s["spread"] * ed
                        if directed <= 0:
                            break
                        if directed < entry_thr:
                            entry_sec = sec
                            break
                    if entry_sec is None:
                        continue

                    secs_before = 300 - entry_sec
                    bet_dir = -ed
                    win = (bar["final_dir"] == bet_dir)
                    result = {
                        "win": win, "entry_sec": entry_sec, "secs_before": secs_before,
                        "pnl": PROFIT_RATIO if win else -1.0, "date": bar["date"],
                    }
                    if is_train:
                        tr_res.append(result)
                    else:
                        te_res.append(result)

                tr = calc_stats(tr_res, n_train)
                te = calc_stats(te_res, n_test)
                print_row(desc, tr, te)
        print()

    # =========================================================================
    # 测试4: 要求spread从大到小持续下降(趋势), 而非只看当前值
    # 在入场点前N秒, spread每秒都在缩小(单调递减)
    # =========================================================================
    print(f"\n{'='*145}")
    print("测试4: 入场前要求连续N秒spread单调递减(趋势确认)")
    print(f"{'='*145}\n")

    print_header()
    for ss, se, ms, slabel in [(180, 220, 221, "3:00-3:40稳 3:40监"),
                                 (180, 240, 241, "3:00-4:00稳 4:00监"),
                                 (1, 180, 181, "0:00-3:00稳 3:00监")]:
        for min_pk in [5, 10]:
            for entry_thr in [1, 2, 3]:
                for consec_shrink in [3, 5, 8]:
                    desc = f"{slabel} pk>{min_pk} 入<{entry_thr} 连缩{consec_shrink}s"

                    tr_res, te_res = [], []
                    for bar in bars:
                        if bar["final_dir"] == 0:
                            continue
                        snaps = bar["snaps"]
                        is_train = bar["date"] in train_dates
                        is_test = bar["date"] in test_dates
                        if not is_train and not is_test:
                            continue

                        sd = get_stable_dir(snaps, ss, se, 0.70)
                        if sd is None:
                            continue
                        ed, sr = sd

                        peak = 0
                        for sec in range(ss, se + 1):
                            s = snaps.get(sec)
                            if s:
                                d = s["spread"] * ed
                                if d > peak:
                                    peak = d
                        if peak < min_pk:
                            continue

                        entry_sec = None
                        for sec in range(ms, 296):
                            s = snaps.get(sec)
                            if s is None:
                                continue
                            directed = s["spread"] * ed
                            if directed <= 0:
                                break
                            if directed < entry_thr:
                                # 检查前consec_shrink秒是否单调递减
                                ok = True
                                for k in range(1, consec_shrink + 1):
                                    s1 = snaps.get(sec - k)
                                    s2 = snaps.get(sec - k + 1)
                                    if s1 is None or s2 is None:
                                        ok = False
                                        break
                                    d1 = s1["spread"] * ed
                                    d2 = s2["spread"] * ed
                                    if d1 <= d2:
                                        ok = False
                                        break
                                if ok:
                                    entry_sec = sec
                                    break
                        if entry_sec is None:
                            continue

                        secs_before = 300 - entry_sec
                        bet_dir = -ed
                        win = (bar["final_dir"] == bet_dir)
                        result = {
                            "win": win, "entry_sec": entry_sec, "secs_before": secs_before,
                            "pnl": PROFIT_RATIO if win else -1.0, "date": bar["date"],
                        }
                        if is_train:
                            tr_res.append(result)
                        else:
                            te_res.append(result)

                    tr = calc_stats(tr_res, n_train)
                    te = calc_stats(te_res, n_test)
                    print_row(desc, tr, te)
        print()

    # =========================================================================
    # 测试5: 对比基线 — flip入场, 100%盈利
    # =========================================================================
    print(f"\n{'='*145}")
    print("测试5: 对比基线 — 反转已发生(flip)后入场, 同样100%盈利")
    print(f"{'='*145}\n")

    print_header()
    flip_configs = [
        (180, 200, 201, 295, "3:00-3:20稳 3:20后flip"),
        (180, 220, 221, 295, "3:00-3:40稳 3:40后flip"),
        (180, 240, 241, 295, "3:00-4:00稳 4:00后flip"),
        (180, 260, 261, 295, "3:00-4:20稳 4:20后flip"),
        (180, 270, 271, 296, "3:00-4:30稳 4:30后flip"),
        (180, 280, 281, 296, "3:00-4:40稳 4:40后flip"),
    ]

    for ss, se, rws, rwe, flabel in flip_configs:
        tr_res, te_res = [], []
        for bar in bars:
            if bar["final_dir"] == 0:
                continue
            snaps = bar["snaps"]
            is_train = bar["date"] in train_dates
            is_test = bar["date"] in test_dates
            if not is_train and not is_test:
                continue

            sd = get_stable_dir(snaps, ss, se, 0.70)
            if sd is None:
                continue
            ed, sr = sd

            entry_sec = None
            for sec in range(rws, rwe + 1):
                s = snaps.get(sec)
                s_prev = snaps.get(sec - 1)
                if s is None or s_prev is None:
                    continue
                if s_prev["dir"] == ed and s["dir"] == -ed:
                    entry_sec = sec
                    break
            if entry_sec is None:
                continue

            secs_before = 300 - entry_sec
            bet_dir = -ed
            win = (bar["final_dir"] == bet_dir)
            result = {
                "win": win, "entry_sec": entry_sec, "secs_before": secs_before,
                "pnl": PROFIT_RATIO if win else -1.0, "date": bar["date"],
            }
            if is_train:
                tr_res.append(result)
            else:
                te_res.append(result)

        tr = calc_stats(tr_res, n_train)
        te = calc_stats(te_res, n_test)
        print_row(flabel, tr, te)

    print("\n" + "=" * 145)
    print("完成!")
    print("=" * 145)


if __name__ == "__main__":
    main()

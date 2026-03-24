"""
Spread收缩入场策略测试
=====================
核心思路: 在稳定期建立方向后, 不等spread变号(真正反转),
而是在spread明显收缩时就入场 — 比如稳定期spread峰值+10,
当spread缩到+2时入场做空, 此时反转尚未发生.

sec约定: sec=0为K线开始, sec=300为K线结束(5分钟)
  0:00=sec0, 1:00=sec60, 2:00=sec120, 3:00=sec180,
  3:40=sec220, 4:00=sec240, 4:30=sec270, 5:00=sec300

盈利: 固定90%, 亏损: 100%
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

PROFIT_RATIO = 0.90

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
    """稳定期方向. sec从small到large (时间正序)"""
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


def get_peak_spread(snaps, start_sec, end_sec, established_dir):
    """获取[start_sec, end_sec]内spread在established_dir方向上的峰值"""
    peak = 0
    for sec in range(start_sec, end_sec + 1):
        s = snaps.get(sec)
        if s:
            directed = s["spread"] * established_dir  # 统一为正值
            if directed > peak:
                peak = directed
    return peak


def find_shrinkage_entry(snaps, established_dir, monitor_start, monitor_end,
                          peak_spread, shrink_threshold):
    """
    在监控窗口内找spread收缩到threshold的入场点.
    条件: spread仍与established_dir同号(未真正反转), 但已从峰值缩小.
    返回入场秒数或None.
    """
    for sec in range(monitor_start, monitor_end + 1):
        s = snaps.get(sec)
        if s is None:
            continue
        directed = s["spread"] * established_dir
        if directed <= 0:
            return None  # 已反转, 不符合"反转前入场"
        if directed <= peak_spread * shrink_threshold:
            return sec
    return None


def run_strategy(bars, train_dates, test_dates,
                 stable_start, stable_end, min_stable_pct,
                 monitor_start, shrink_threshold, min_peak_spread):
    train_results = []
    test_results = []

    for bar in bars:
        if bar["final_dir"] == 0:
            continue
        snaps = bar["snaps"]
        is_train = bar["date"] in train_dates
        is_test = bar["date"] in test_dates
        if not is_train and not is_test:
            continue

        sd = get_stable_dir(snaps, stable_start, stable_end, min_stable_pct)
        if sd is None:
            continue
        ed, sr = sd

        peak = get_peak_spread(snaps, stable_start, stable_end, ed)
        if peak < min_peak_spread:
            continue

        entry_sec = find_shrinkage_entry(
            snaps, ed, monitor_start, 295, peak, shrink_threshold
        )
        if entry_sec is None:
            continue

        secs_before = 300 - entry_sec
        bet_dir = -ed
        win = (bar["final_dir"] == bet_dir)

        result = {
            "win": win, "entry_sec": entry_sec,
            "secs_before": secs_before,
            "pnl": PROFIT_RATIO if win else -1.0,
            "peak_spread": peak, "date": bar["date"],
            "hour": bar["hour"],
        }
        if is_train:
            train_results.append(result)
        else:
            test_results.append(result)

    return train_results, test_results


def calc_stats(results, n_days):
    if not results:
        return {"trades": 0, "daily": 0, "wr": 0, "pnl": 0, "daily_ev": 0, "avg_secs": 0}
    wins = sum(1 for r in results if r["win"])
    total = len(results)
    wr = wins / total if total > 0 else 0
    pnl = sum(r["pnl"] for r in results)
    avg_secs = np.mean([r["secs_before"] for r in results])
    return {
        "trades": total, "daily": total / n_days if n_days > 0 else 0,
        "wr": wr, "pnl": pnl,
        "daily_ev": pnl / n_days if n_days > 0 else 0, "avg_secs": avg_secs,
    }


def print_header():
    print(f"{'描述':<58}│ {'训笔':>5} {'训日均':>6} {'训胜率':>6} │"
          f" {'测笔':>5} {'测日均':>6} {'测胜率':>6} │ {'距盘':>4} │ {'测日EV':>7}")
    print("─" * 125)


def print_row(desc, tr_s, te_s):
    star = ""
    if te_s["daily_ev"] > 5: star = " ★★"
    elif te_s["daily_ev"] > 2: star = " ★"
    print(f"  {desc:<56}│ {tr_s['trades']:>4} {tr_s['daily']:>5.1f}"
          f" {tr_s['wr']:>5.1%} │ {te_s['trades']:>4} {te_s['daily']:>5.1f}"
          f" {te_s['wr']:>5.1%} │ {te_s['avg_secs']:>3.0f}s │"
          f" {te_s['daily_ev']:>6.2f}{star}")


def main():
    print("=" * 125)
    print(f"Spread收缩入场策略 — 反转前入场 (盈利{PROFIT_RATIO:.0%}, 亏损100%)")
    print("=" * 125)
    print("核心: 稳定期确定方向+峰值 → spread从峰值收缩但仍同号(未反转) → 入场赌反转")
    print("与之前策略的区别: 之前等spread变号后才入场, 这里在变号前就入场")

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

    # =========================================================================
    # 测试1: 不同稳定期 × 不同收缩阈值
    # 稳定期: 确定方向+测peak | 监控期: 从稳定期结束开始找收缩
    # =========================================================================
    print(f"\n\n{'='*125}")
    print("测试1: 稳定期窗口 × 收缩阈值 (min_stable=70%, min_peak=1.0)")
    print("稳定期结束后立即开始监控收缩")
    print(f"{'='*125}\n")

    # (stable_start_sec, stable_end_sec, monitor_start_sec, label)
    stable_configs = [
        (1,   120, 121, "0:00-2:00稳 2:00监控"),
        (1,   150, 151, "0:00-2:30稳 2:30监控"),
        (1,   180, 181, "0:00-3:00稳 3:00监控"),
        (60,  180, 181, "1:00-3:00稳 3:00监控"),
        (120, 200, 201, "2:00-3:20稳 3:20监控"),
        (120, 220, 221, "2:00-3:40稳 3:40监控"),
        (180, 220, 221, "3:00-3:40稳 3:40监控"),
        (180, 240, 241, "3:00-4:00稳 4:00监控"),
    ]
    shrink_thresholds = [0.80, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0]

    print_header()
    for ss, se, ms, slabel in stable_configs:
        for thr in shrink_thresholds:
            desc = f"{slabel} 缩≤{thr:.0%}peak pk≥1"
            tr, te = run_strategy(bars, train_dates, test_dates,
                                  ss, se, 0.70, ms, thr, 1.0)
            tr_s = calc_stats(tr, n_train)
            te_s = calc_stats(te, n_test)
            if tr_s["trades"] + te_s["trades"] > 0:
                print_row(desc, tr_s, te_s)
        print()

    # =========================================================================
    # 测试2: min_stable=80%
    # =========================================================================
    print(f"\n{'='*125}")
    print("测试2: min_stable=80% (更严格稳定期)")
    print(f"{'='*125}\n")

    print_header()
    for ss, se, ms, slabel in stable_configs:
        for thr in [0.60, 0.40, 0.20, 0.10, 0.0]:
            desc = f"{slabel} 缩≤{thr:.0%}peak pk≥1 稳80%"
            tr, te = run_strategy(bars, train_dates, test_dates,
                                  ss, se, 0.80, ms, thr, 1.0)
            tr_s = calc_stats(tr, n_train)
            te_s = calc_stats(te, n_test)
            if tr_s["trades"] + te_s["trades"] > 0:
                print_row(desc, tr_s, te_s)
        print()

    # =========================================================================
    # 测试3: 更高peak要求
    # =========================================================================
    print(f"\n{'='*125}")
    print("测试3: min_peak = 2, 3, 5 (过滤spread峰值太小的弱信号)")
    print(f"{'='*125}\n")

    print_header()
    for min_pk in [2.0, 3.0, 5.0]:
        for ss, se, ms, slabel in [(1, 180, 181, "0:00-3:00稳"),
                                    (120, 220, 221, "2:00-3:40稳"),
                                    (180, 220, 221, "3:00-3:40稳")]:
            for thr in [0.50, 0.30, 0.20, 0.10, 0.0]:
                desc = f"{slabel} 缩≤{thr:.0%} pk≥{min_pk:.0f}"
                tr, te = run_strategy(bars, train_dates, test_dates,
                                      ss, se, 0.70, ms, thr, min_pk)
                tr_s = calc_stats(tr, n_train)
                te_s = calc_stats(te, n_test)
                if tr_s["trades"] + te_s["trades"] > 0:
                    print_row(desc, tr_s, te_s)
        print()

    # =========================================================================
    # 测试4: peak扩展到监控前 (peak可能在稳定期后继续增长)
    # =========================================================================
    print(f"\n{'='*125}")
    print("测试4: peak取到监控开始前的最大值 (不仅稳定期内)")
    print("逻辑: 稳定期确定方向, 但peak可能在稳定期后继续增长再回落")
    print(f"{'='*125}\n")

    print_header()
    configs_delayed = [
        # (stable_start, stable_end, peak_end, monitor_start, label)
        (1,   120, 180, 181, "稳0:00-2:00 peak至3:00 监3:00"),
        (1,   120, 210, 211, "稳0:00-2:00 peak至3:30 监3:30"),
        (1,   120, 240, 241, "稳0:00-2:00 peak至4:00 监4:00"),
        (1,   180, 220, 221, "稳0:00-3:00 peak至3:40 监3:40"),
        (1,   180, 240, 241, "稳0:00-3:00 peak至4:00 监4:00"),
        (120, 200, 220, 221, "稳2:00-3:20 peak至3:40 监3:40"),
        (120, 200, 240, 241, "稳2:00-3:20 peak至4:00 监4:00"),
        (180, 220, 240, 241, "稳3:00-3:40 peak至4:00 监4:00"),
    ]

    for ss, se, pe, ms, slabel in configs_delayed:
        for thr in [0.50, 0.30, 0.20, 0.10, 0.0]:
            desc = f"{slabel} 缩≤{thr:.0%}"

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

                # peak取到peak_end
                peak = get_peak_spread(snaps, ss, pe, ed)
                if peak < 1.0:
                    continue

                entry_sec = find_shrinkage_entry(snaps, ed, ms, 295, peak, thr)
                if entry_sec is None:
                    continue

                secs_before = 300 - entry_sec
                bet_dir = -ed
                win = (bar["final_dir"] == bet_dir)
                result = {
                    "win": win, "entry_sec": entry_sec, "secs_before": secs_before,
                    "pnl": PROFIT_RATIO if win else -1.0,
                    "peak_spread": peak, "date": bar["date"], "hour": bar["hour"],
                }
                if is_train:
                    tr_res.append(result)
                else:
                    te_res.append(result)

            tr_s = calc_stats(tr_res, n_train)
            te_s = calc_stats(te_res, n_test)
            if tr_s["trades"] + te_s["trades"] > 0:
                print_row(desc, tr_s, te_s)
        print()

    # =========================================================================
    # 测试5: 收缩速度 — 快速收缩更可能反转
    # =========================================================================
    print(f"\n{'='*125}")
    print("测试5: 收缩速度 — N秒内spread下降≥peak的X%")
    print(f"{'='*125}\n")

    print_header()
    for look_back in [5, 10, 20]:
        for min_drop_pct in [0.3, 0.5, 0.7]:
            desc = f"稳0:00-3:00(70%) 监3:00 {look_back}s内跌≥{min_drop_pct:.0%}peak pk≥1"
            tr_res, te_res = [], []
            for bar in bars:
                if bar["final_dir"] == 0:
                    continue
                snaps = bar["snaps"]
                is_train = bar["date"] in train_dates
                is_test = bar["date"] in test_dates
                if not is_train and not is_test:
                    continue

                sd = get_stable_dir(snaps, 1, 180, 0.70)
                if sd is None:
                    continue
                ed, sr = sd
                peak = get_peak_spread(snaps, 1, 180, ed)
                if peak < 1.0:
                    continue

                entry_sec = None
                for sec in range(181, 296):
                    s = snaps.get(sec)
                    s_prev = snaps.get(sec - look_back)
                    if s is None or s_prev is None:
                        continue
                    cur = s["spread"] * ed
                    prev = s_prev["spread"] * ed
                    if cur <= 0:
                        break  # 已反转
                    drop = prev - cur
                    if drop >= peak * min_drop_pct and cur > 0:
                        entry_sec = sec
                        break
                if entry_sec is None:
                    continue

                secs_before = 300 - entry_sec
                bet_dir = -ed
                win = (bar["final_dir"] == bet_dir)
                result = {
                    "win": win, "entry_sec": entry_sec, "secs_before": secs_before,
                    "pnl": PROFIT_RATIO if win else -1.0,
                    "peak_spread": peak, "date": bar["date"], "hour": bar["hour"],
                }
                if is_train:
                    tr_res.append(result)
                else:
                    te_res.append(result)

            tr_s = calc_stats(tr_res, n_train)
            te_s = calc_stats(te_res, n_test)
            if tr_s["trades"] + te_s["trades"] > 0:
                print_row(desc, tr_s, te_s)
        print()

    # =========================================================================
    # 测试6: 对比基线 — 反转后入场(flip)也用90%盈利比例
    # =========================================================================
    print(f"\n{'='*125}")
    print("测试6: 对比 — 反转已发生后入场(direction flip), 同样90%盈利比例")
    print("说明: 这是之前的策略, 但盈利比例统一为90%而非按距盘时间变动")
    print(f"{'='*125}\n")

    print_header()
    flip_configs = [
        (180, 200, 201, 295, "3:00-3:20稳 3:20后flip"),
        (180, 210, 211, 295, "3:00-3:30稳 3:30后flip"),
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

            # 找direction flip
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
                "pnl": PROFIT_RATIO if win else -1.0,
                "peak_spread": 0, "date": bar["date"], "hour": bar["hour"],
            }
            if is_train:
                tr_res.append(result)
            else:
                te_res.append(result)

        tr_s = calc_stats(tr_res, n_train)
        te_s = calc_stats(te_res, n_test)
        if tr_s["trades"] + te_s["trades"] > 0:
            print_row(flabel, tr_s, te_s)

    print("\n" + "=" * 125)
    print("完成!")
    print("=" * 125)


if __name__ == "__main__":
    main()

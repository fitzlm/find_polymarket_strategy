"""
晚期反转策略
===========
场景: 5min K线前3-4分钟方向已建立(稳定涨或跌),
      在最后30秒突然反转, 确认N秒不反转回去, 买反转方向.

研究: 这种晚期反转后, 最终5min收盘方向是否跟随反转后的新方向?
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


def build_bars(df_1s):
    """构建5min K线, 提取每秒快照"""
    df = df_1s.copy()
    df["bar_5m"] = df["time"].dt.floor("5min")

    bars = []
    for bar_time, grp in df.groupby("bar_5m"):
        if len(grp) < 250:
            continue

        bar_end = bar_time + pd.Timedelta(minutes=5)
        o = grp.iloc[0]["open"]
        c = grp.iloc[-1]["close"]
        final_dir = 1 if c > o else (-1 if c < o else 0)

        # 每秒快照 (整根K线)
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
                          reversal_window_start=270, reversal_window_end=295,
                          confirm_secs=5, min_stable_pct=0.7):
    """
    检测晚期反转:

    1. stable_start ~ stable_end 秒 (如3:00~4:30) 方向稳定
       (至少 min_stable_pct 比例的秒数方向一致)
    2. reversal_window_start ~ reversal_window_end 秒 (如4:30~4:55) 内发生方向反转
    3. 反转后 confirm_secs 秒内方向不变回去

    参数用的是从K线开始算的秒数 (0=开始, 300=结束)
    """
    snaps = bar["snaps"]

    # Step 1: 检查稳定期方向
    dir_counts = {1: 0, -1: 0, 0: 0}
    for sec in range(stable_start, stable_end + 1):
        s = snaps.get(sec)
        if s:
            dir_counts[s["dir"]] += 1

    total_samples = dir_counts[1] + dir_counts[-1] + dir_counts[0]
    if total_samples < (stable_end - stable_start) * 0.5:
        return None

    # 稳定期的主导方向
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

    # Step 2: 在反转窗口内找反转点
    # 反转 = 方向从 established_dir 变为 -established_dir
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

    # Step 3: 确认 — 反转后 confirm_secs 秒内方向保持为 new_dir
    for sec in range(reversal_sec + 1, min(reversal_sec + confirm_secs + 1, 300)):
        s = snaps.get(sec)
        if s is None:
            continue
        if s["dir"] != new_dir:
            return None  # 反转没确认, 跳回去了

    # 反转确认! 记录入场时的价差
    entry_sec = min(reversal_sec + confirm_secs, 299)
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
        "secs_before_close": 300 - entry_sec,
    }


def main():
    print("加载1s数据...")
    df_1s = fetch_1s()
    print(f"数据: {len(df_1s)}条, {df_1s['time'].min()} ~ {df_1s['time'].max()}")

    print("\n构建5min K线 (含完整秒级快照)...")
    bars = build_bars(df_1s)
    print(f"有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    train = [b for b in bars if b["date"] in train_dates]
    test = [b for b in bars if b["date"] in test_dates]

    print(f"训练集: {sorted(train_dates)[0]} ~ {sorted(train_dates)[-1]} ({len(train_dates)}天, {len(train)}根)")
    print(f"测试集: {sorted(test_dates)[0]} ~ {sorted(test_dates)[-1]} ({len(test_dates)}天, {len(test)}根)")

    # ===== 参数扫描 =====
    print(f"\n{'='*90}")
    print("晚期反转策略: 方向已建立 → 最后阶段突然反转 → 确认后买反转方向")
    print(f"{'='*90}")

    # 不同的稳定期、反转窗口、确认时间组合
    configs = [
        # (稳定期起, 稳定期止, 反转窗口起, 反转窗口止, 确认秒数, 最小稳定比例, 描述)
        # 经典: 前3-4min稳定, 最后30秒反转
        (180, 270, 270, 295, 3, 0.7, "3:00-4:30稳定, 4:30后反转, 确认3s"),
        (180, 270, 270, 295, 5, 0.7, "3:00-4:30稳定, 4:30后反转, 确认5s"),
        (180, 270, 270, 295, 8, 0.7, "3:00-4:30稳定, 4:30后反转, 确认8s"),
        (180, 270, 270, 295, 5, 0.8, "3:00-4:30稳定(80%), 4:30后反转, 确认5s"),
        (180, 270, 270, 295, 5, 0.9, "3:00-4:30稳定(90%), 4:30后反转, 确认5s"),

        # 更早建立方向: 前2-4min
        (120, 270, 270, 295, 5, 0.7, "2:00-4:30稳定, 4:30后反转, 确认5s"),
        (120, 270, 270, 295, 5, 0.8, "2:00-4:30稳定(80%), 4:30后反转, 确认5s"),

        # 反转更晚: 最后20秒
        (180, 280, 280, 296, 3, 0.7, "3:00-4:40稳定, 4:40后反转, 确认3s"),
        (180, 280, 280, 296, 5, 0.7, "3:00-4:40稳定, 4:40后反转, 确认5s"),

        # 反转在4:00-4:30之间 (更早反转)
        (120, 240, 240, 270, 5, 0.7, "2:00-4:00稳定, 4:00-4:30反转, 确认5s"),
        (120, 240, 240, 270, 8, 0.7, "2:00-4:00稳定, 4:00-4:30反转, 确认8s"),
        (120, 240, 240, 270, 10, 0.7, "2:00-4:00稳定, 4:00-4:30反转, 确认10s"),

        # 更严格: 稳定期更长
        (60, 270, 270, 295, 5, 0.7, "1:00-4:30稳定, 4:30后反转, 确认5s"),
        (60, 270, 270, 295, 5, 0.8, "1:00-4:30稳定(80%), 4:30后反转, 确认5s"),

        # 也试试反转后不确认
        (180, 270, 270, 295, 0, 0.7, "3:00-4:30稳定, 4:30后反转, 无确认"),
    ]

    print(f"\n{'描述':<45} │ {'训笔':>4} {'训胜率':>6} │ {'测笔':>4} {'测胜率':>6} │ {'每日':>4}")
    print("─" * 85)

    all_results = []

    for ss, se, rws, rwe, cs, msp, desc in configs:
        for label, data, is_test in [("train", train, False), ("test", test, True)]:
            w, l = 0, 0
            daily_trades = defaultdict(lambda: {"w": 0, "l": 0})
            details = []

            for bar in data:
                if bar["final_dir"] == 0:
                    continue
                rev = detect_late_reversal(bar, ss, se, rws, rwe, cs, msp)
                if rev is None:
                    continue

                win = (rev["new_dir"] == bar["final_dir"])
                if win:
                    w += 1
                    daily_trades[bar["date"]]["w"] += 1
                else:
                    l += 1
                    daily_trades[bar["date"]]["l"] += 1

                details.append({
                    "time": bar["time"], "win": win,
                    "spread": rev["spread_at_entry"],
                    "secs_left": rev["secs_before_close"],
                    "stable_ratio": rev["stable_ratio"],
                    "date": bar["date"],
                })

            if label == "train":
                tr_w, tr_l, tr_details = w, l, details
            else:
                te_w, te_l, te_details, te_daily = w, l, details, daily_trades

        tr_t = tr_w + tr_l
        te_t = te_w + te_l
        tr_wr = tr_w / tr_t if tr_t > 0 else 0
        te_wr = te_w / te_t if te_t > 0 else 0
        te_per_day = te_t / len(test_dates) if test_dates else 0
        mark = " ★" if te_wr > 0.70 and te_t >= 20 else ""

        print(f"  {desc:<43} │ {tr_t:>4} {tr_wr:>5.1%} │ {te_t:>4} {te_wr:>5.1%} │ {te_per_day:>4.1f}{mark}")

        all_results.append({
            "desc": desc, "tr_t": tr_t, "tr_wr": tr_wr,
            "te_t": te_t, "te_wr": te_wr, "te_per_day": te_per_day,
            "te_details": te_details, "te_daily": te_daily,
            "params": (ss, se, rws, rwe, cs, msp),
        })

    # ===== 最佳结果详细分析 =====
    good = [r for r in all_results if r["te_t"] >= 10 and r["te_wr"] > 0.55]
    good.sort(key=lambda x: x["te_wr"], reverse=True)

    if good:
        print(f"\n\n{'='*90}")
        print("最佳策略详细分析")
        print(f"{'='*90}")

        for r in good[:5]:
            print(f"\n>>> {r['desc']} <<<")
            print(f"    测试集: {r['te_t']}笔, 胜率 {r['te_wr']:.1%}, 日均 {r['te_per_day']:.1f}笔")

            # 按价差区间分组
            if r["te_details"]:
                print(f"\n    按入场价差分组:")
                for slo, shi in [(0, 3), (3, 6), (6, 10), (10, 20), (20, 999)]:
                    trades = [t for t in r["te_details"] if slo <= t["spread"] < shi]
                    if trades:
                        tw = sum(1 for t in trades if t["win"])
                        wr = tw / len(trades)
                        print(f"      价差${slo}-{shi}: {len(trades)}笔, 胜率 {wr:.1%}")

            # 每日明细
            if r["te_daily"]:
                print(f"\n    每日明细:")
                for d in sorted(r["te_daily"].keys()):
                    dd = r["te_daily"][d]
                    t = dd["w"] + dd["l"]
                    wr = dd["w"] / t if t > 0 else 0
                    bar_vis = "█" * dd["w"] + "░" * dd["l"]
                    print(f"      {d}: {t}笔, 胜率{wr:>5.0%}  {bar_vis}")

    # ===== 补充: 反转方向分组 =====
    print(f"\n\n{'='*90}")
    print("按反转方向(涨→跌 vs 跌→涨)分组 — 使用配置: 3:00-4:30稳定, 4:30后反转, 确认5s")
    print(f"{'='*90}")

    for dir_label, target_new_dir in [("跌→涨(反转看涨)", 1), ("涨→跌(反转看跌)", -1)]:
        w, l = 0, 0
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            rev = detect_late_reversal(bar, 180, 270, 270, 295, 5, 0.7)
            if rev is None:
                continue
            if rev["new_dir"] != target_new_dir:
                continue
            if rev["new_dir"] == bar["final_dir"]:
                w += 1
            else:
                l += 1
        t = w + l
        wr = w / t if t > 0 else 0
        print(f"  {dir_label}: {t}笔, 胜率 {wr:.1%}")

    # ===== 补充: 也看"不反转"的情况作为对照 =====
    print(f"\n\n{'='*90}")
    print("对照: 方向稳定(3:00-4:30), 最后30秒没反转 → 跟随原方向的胜率")
    print(f"{'='*90}")

    for msp in [0.7, 0.8, 0.9]:
        w, l = 0, 0
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            snaps = bar["snaps"]
            # 检查稳定期
            dir_counts = {1: 0, -1: 0, 0: 0}
            for sec in range(180, 271):
                s = snaps.get(sec)
                if s:
                    dir_counts[s["dir"]] += 1
            total_s = dir_counts[1] + dir_counts[-1]
            if total_s == 0:
                continue
            if dir_counts[1] > dir_counts[-1]:
                est_dir = 1
                sr = dir_counts[1] / total_s
            else:
                est_dir = -1
                sr = dir_counts[-1] / total_s
            if sr < msp:
                continue

            # 检查最后30秒有没有反转
            rev = detect_late_reversal(bar, 180, 270, 270, 295, 0, msp)
            if rev is not None:
                continue  # 有反转, 跳过

            if est_dir == bar["final_dir"]:
                w += 1
            else:
                l += 1
        t = w + l
        wr = w / t if t > 0 else 0
        print(f"  稳定度>{msp:.0%}: {t}笔, 跟随胜率 {wr:.1%}")

    # ===== 补充: 反转强度(价差变化幅度) =====
    print(f"\n\n{'='*90}")
    print("按反转前价差大小分组 (反转前方向建立得多深)")
    print(f"{'='*90}")

    for ss, se, rws, rwe, cs, msp, desc in [
        (180, 270, 270, 295, 5, 0.7, "基础配置"),
    ]:
        spread_groups = defaultdict(lambda: {"w": 0, "l": 0})
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            # 反转前一刻的价差
            rev = detect_late_reversal(bar, ss, se, rws, rwe, cs, msp)
            if rev is None:
                continue
            # 获取反转前的价差
            pre_rev_snap = bar["snaps"].get(rev["reversal_sec"] - 1) if "reversal_sec" in rev else None
            if pre_rev_snap is None:
                # 用detect内部返回的信息重新获取
                s_before = bar["snaps"].get(270)
                if s_before:
                    pre_spread = s_before["abs_spread"]
                else:
                    continue
            else:
                pre_spread = pre_rev_snap["abs_spread"]

            if pre_spread < 5:
                bucket = "<5"
            elif pre_spread < 10:
                bucket = "5-10"
            elif pre_spread < 20:
                bucket = "10-20"
            elif pre_spread < 40:
                bucket = "20-40"
            else:
                bucket = "≥40"

            win = (rev["new_dir"] == bar["final_dir"])
            if win:
                spread_groups[bucket]["w"] += 1
            else:
                spread_groups[bucket]["l"] += 1

        print(f"\n  反转前价差 → 反转后方向维持胜率:")
        for bucket in ["<5", "5-10", "10-20", "20-40", "≥40"]:
            if bucket in spread_groups:
                dd = spread_groups[bucket]
                t = dd["w"] + dd["l"]
                wr = dd["w"] / t if t > 0 else 0
                print(f"    反转前价差{bucket}: {t}笔, 胜率 {wr:.1%}")


# 需要修改detect_late_reversal返回reversal_sec
# 已经在返回值中有 secs_before_close, 可以反推
# 但直接加上更清晰

def detect_late_reversal_v2(bar, stable_start=180, stable_end=270,
                             reversal_window_start=270, reversal_window_end=295,
                             confirm_secs=5, min_stable_pct=0.7):
    """同detect_late_reversal, 额外返回reversal_sec"""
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

    for sec in range(reversal_sec + 1, min(reversal_sec + confirm_secs + 1, 300)):
        s = snaps.get(sec)
        if s is None:
            continue
        if s["dir"] != new_dir:
            return None

    entry_sec = min(reversal_sec + confirm_secs, 299)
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
        "secs_before_close": 300 - entry_sec,
    }


if __name__ == "__main__":
    main()

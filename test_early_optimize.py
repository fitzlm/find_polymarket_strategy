"""
提前入场策略深度优化
====================
在已有的基础上 (3:40反转无确认, 日EV +9.82) 尝试多种优化思路:

1. 多层叠加: 先试早窗口, 没信号试晚窗口, 每层盈利率不同
2. 质量过滤: 连续反转秒数、反转前价差深度、spread趋势
3. 每根K线多次入场: 第一次入场后方向翻回, 可再次入场
4. 时段效应: 按小时分析胜率差异
5. 方向不对称: 涨→跌 vs 跌→涨分别优化
6. spread收缩信号: 反转前spread是否在减小(预示反转)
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


def profit_ratio(secs_before_close):
    if secs_before_close <= 0: return 0.05
    elif secs_before_close <= 5: return 0.05 + 0.15 * (secs_before_close / 5)
    elif secs_before_close <= 15: return 0.20 + 0.30 * ((secs_before_close - 5) / 10)
    elif secs_before_close <= 30: return 0.50 + 0.50 * ((secs_before_close - 15) / 15)
    elif secs_before_close <= 60: return 1.00 + 0.20 * ((secs_before_close - 30) / 30)
    else: return 1.20


def get_stable_dir(snaps, stable_start, stable_end, min_stable_pct):
    """检查稳定期方向, 返回(established_dir, stable_ratio)或None"""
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


def find_reversal(snaps, established_dir, rev_start, rev_end):
    """在窗口内找第一个方向翻转点, 返回翻转秒数或None"""
    for sec in range(rev_start, rev_end + 1):
        s = snaps.get(sec)
        s_prev = snaps.get(sec - 1)
        if s is None or s_prev is None:
            continue
        if s_prev["dir"] == established_dir and s["dir"] == -established_dir:
            return sec
    return None


def count_consecutive(snaps, start_sec, direction, max_look=30):
    """从start_sec开始, 连续保持direction的秒数"""
    count = 0
    for sec in range(start_sec, min(start_sec + max_look, 300)):
        s = snaps.get(sec)
        if s and s["dir"] == direction:
            count += 1
        else:
            break
    return count


def spread_trend(snaps, start_sec, end_sec):
    """计算spread在[start_sec, end_sec]内的趋势(回归斜率), 正=扩大, 负=收缩"""
    points = []
    for sec in range(start_sec, end_sec + 1):
        s = snaps.get(sec)
        if s:
            points.append((sec, s["abs_spread"]))
    if len(points) < 5:
        return 0
    x = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points])
    slope = np.polyfit(x, y, 1)[0]
    return slope


def main():
    print("=" * 130)
    print("提前入场策略深度优化")
    print("=" * 130)

    print("\n加载数据...")
    df_1s = fetch_1s()
    bars = build_bars(df_1s)
    print(f"数据: {len(df_1s)}条, 有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    n_tr = len(train_dates)
    n_te = len(test_dates)
    train = [b for b in bars if b["date"] in train_dates]
    test = [b for b in bars if b["date"] in test_dates]
    print(f"训练: {sorted(train_dates)[0]}~{sorted(train_dates)[-1]} ({n_tr}天, {len(train)}根)")
    print(f"测试: {sorted(test_dates)[0]}~{sorted(test_dates)[-1]} ({n_te}天, {len(test)}根)")

    def eval_trades(trades, n_days):
        if not trades: return None
        n = len(trades)
        w = sum(1 for t in trades if t["win"])
        wr = w / n
        pnl = sum(t["profit_if_win"] if t["win"] else -1.0 for t in trades)
        return {"n": n, "wr": wr, "per_day": n / n_days, "ev_var": pnl / n, "daily_ev": pnl / n_days}

    def print_table_header():
        print(f"\n{'描述':<50} │ {'训笔':>4} {'训日均':>5} {'训胜率':>5} │ {'测笔':>4} {'测日均':>5} {'测胜率':>5} │ {'距盘':>4} {'盈率':>4} │ {'变日EV':>6}")
        print("─" * 120)

    def print_row(desc, tr, te, mark=""):
        print(f"  {desc:<48} │ {tr['n']:>4} {tr['per_day']:>5.1f} {tr['wr']:>4.1%} │ {te['n']:>4} {te['per_day']:>5.1f} {te['wr']:>4.1%} │ {te.get('avg_secs',0):>3.0f}s {te.get('avg_profit',0):>3.0%} │ {te['daily_ev']:>5.2f}{mark}")

    # ========================================================================
    # 优化1: 质量过滤 — 连续反转秒数
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("优化1: 质量过滤 — 只保留连续反转≥N秒的信号")
    print("之前发现: 连续≥5s的反转胜率82%, 连续0-2s的只有46%")
    print(f"{'='*130}")
    print_table_header()

    base_configs = [
        (180, 200, 200, 225, 0.7, "3:00-3:20稳 3:20反转"),
        (180, 210, 210, 235, 0.7, "3:00-3:30稳 3:30反转"),
        (180, 220, 220, 245, 0.7, "3:00-3:40稳 3:40反转"),
        (180, 230, 230, 255, 0.7, "3:00-3:50稳 3:50反转"),
        (180, 240, 240, 265, 0.7, "3:00-4:00稳 4:00反转"),
        (180, 250, 250, 275, 0.7, "3:00-4:10稳 4:10反转"),
        (180, 260, 260, 285, 0.7, "3:00-4:20稳 4:20反转"),
        (180, 270, 270, 295, 0.7, "3:00-4:30稳 4:30反转"),
        (180, 280, 280, 296, 0.7, "3:00-4:40稳 4:40反转"),
    ]

    for min_consec in [0, 2, 3, 5]:
        for ss, se, rws, rwe, msp, base_desc in base_configs:
            desc = f"{base_desc} 连续≥{min_consec}s"
            tr_trades, te_trades = [], []

            for label, data, tlist in [("tr", train, tr_trades), ("te", test, te_trades)]:
                for bar in data:
                    if bar["final_dir"] == 0: continue
                    snaps = bar["snaps"]
                    sd = get_stable_dir(snaps, ss, se, msp)
                    if sd is None: continue
                    ed, sr = sd
                    rev_sec = find_reversal(snaps, ed, rws, rwe)
                    if rev_sec is None: continue
                    # 质量过滤: 连续反转秒数
                    if min_consec > 0:
                        consec = count_consecutive(snaps, rev_sec, -ed)
                        if consec < min_consec: continue
                    secs_left = 300 - rev_sec
                    tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                  "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})

            tr = eval_trades(tr_trades, n_tr)
            te = eval_trades(te_trades, n_te)
            if tr is None or te is None or te["n"] < 10: continue
            te["avg_secs"] = np.mean([t["secs_before_close"] for t in te_trades])
            te["avg_profit"] = np.mean([t["profit_if_win"] for t in te_trades])
            tr["avg_secs"] = np.mean([t["secs_before_close"] for t in tr_trades])
            mark = " ★★" if te["daily_ev"] > 8 else (" ★" if te["daily_ev"] > 5 else "")
            print_row(desc, tr, te, mark)

    # ========================================================================
    # 优化2: spread收缩信号 — 反转前价差在缩小
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("优化2: spread收缩信号 — 只在反转前价差趋势为收缩时入场")
    print("逻辑: spread在反转前20秒内缩小(斜率<0) → 预示方向减弱, 反转更可靠")
    print(f"{'='*130}")
    print_table_header()

    for spread_filter in [None, "shrink", "expand"]:
        for ss, se, rws, rwe, msp, base_desc in base_configs:
            if spread_filter is None:
                desc = f"{base_desc} 无过滤"
            elif spread_filter == "shrink":
                desc = f"{base_desc} spread收缩"
            else:
                desc = f"{base_desc} spread扩张"

            tr_trades, te_trades = [], []
            for label, data, tlist in [("tr", train, tr_trades), ("te", test, te_trades)]:
                for bar in data:
                    if bar["final_dir"] == 0: continue
                    snaps = bar["snaps"]
                    sd = get_stable_dir(snaps, ss, se, msp)
                    if sd is None: continue
                    ed, sr = sd
                    rev_sec = find_reversal(snaps, ed, rws, rwe)
                    if rev_sec is None: continue

                    if spread_filter is not None:
                        # 计算反转前20秒的spread趋势
                        trend = spread_trend(snaps, max(rev_sec - 20, ss), rev_sec - 1)
                        if spread_filter == "shrink" and trend >= 0: continue
                        if spread_filter == "expand" and trend < 0: continue

                    secs_left = 300 - rev_sec
                    tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                  "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})

            tr = eval_trades(tr_trades, n_tr)
            te = eval_trades(te_trades, n_te)
            if tr is None or te is None or te["n"] < 10: continue
            te["avg_secs"] = np.mean([t["secs_before_close"] for t in te_trades])
            te["avg_profit"] = np.mean([t["profit_if_win"] for t in te_trades])
            tr["avg_secs"] = np.mean([t["secs_before_close"] for t in tr_trades])
            mark = " ★★" if te["daily_ev"] > 8 else (" ★" if te["daily_ev"] > 5 else "")
            print_row(desc, tr, te, mark)

    # ========================================================================
    # 优化3: 方向不对称 — 涨→跌 vs 跌→涨 分别入场
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("优化3: 方向不对称 — 涨→跌 和 跌→涨 可能有不同胜率")
    print(f"{'='*130}")
    print_table_header()

    for dir_filter in [None, "long_to_short", "short_to_long"]:
        for ss, se, rws, rwe, msp, base_desc in base_configs:
            if dir_filter is None:
                desc = f"{base_desc} 全部"
            elif dir_filter == "long_to_short":
                desc = f"{base_desc} 涨→跌"
            else:
                desc = f"{base_desc} 跌→涨"

            tr_trades, te_trades = [], []
            for label, data, tlist in [("tr", train, tr_trades), ("te", test, te_trades)]:
                for bar in data:
                    if bar["final_dir"] == 0: continue
                    snaps = bar["snaps"]
                    sd = get_stable_dir(snaps, ss, se, msp)
                    if sd is None: continue
                    ed, sr = sd
                    if dir_filter == "long_to_short" and ed != 1: continue
                    if dir_filter == "short_to_long" and ed != -1: continue
                    rev_sec = find_reversal(snaps, ed, rws, rwe)
                    if rev_sec is None: continue
                    secs_left = 300 - rev_sec
                    tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                  "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})

            tr = eval_trades(tr_trades, n_tr)
            te = eval_trades(te_trades, n_te)
            if tr is None or te is None or te["n"] < 5: continue
            te["avg_secs"] = np.mean([t["secs_before_close"] for t in te_trades])
            te["avg_profit"] = np.mean([t["profit_if_win"] for t in te_trades])
            tr["avg_secs"] = np.mean([t["secs_before_close"] for t in tr_trades])
            mark = " ★★" if te["daily_ev"] > 8 else (" ★" if te["daily_ev"] > 5 else "")
            print_row(desc, tr, te, mark)

    # ========================================================================
    # 优化4: 多层叠加策略 — 先试早窗口, 没信号试晚窗口
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("优化4: 多层叠加策略 — 每根K线按优先级尝试多个反转窗口")
    print("逻辑: 先试3:20, 没有→试3:40, 没有→试4:00, 没有→试4:20, 没有→试4:40")
    print("越早入场盈利率越高, 越晚入场胜率越高, 叠加可覆盖更多K线")
    print(f"{'='*130}")

    layer_plans = [
        ("2层: 3:40→4:20", [
            (180, 220, 220, 245, 0.7),  # 3:40
            (180, 260, 260, 285, 0.7),  # 4:20
        ]),
        ("2层: 3:40→4:40", [
            (180, 220, 220, 245, 0.7),  # 3:40
            (180, 280, 280, 296, 0.7),  # 4:40
        ]),
        ("3层: 3:20→3:40→4:00", [
            (180, 200, 200, 225, 0.7),  # 3:20
            (180, 220, 220, 245, 0.7),  # 3:40
            (180, 240, 240, 265, 0.7),  # 4:00
        ]),
        ("3层: 3:40→4:10→4:40", [
            (180, 220, 220, 245, 0.7),  # 3:40
            (180, 250, 250, 275, 0.7),  # 4:10
            (180, 280, 280, 296, 0.7),  # 4:40
        ]),
        ("4层: 3:20→3:40→4:00→4:20", [
            (180, 200, 200, 225, 0.7),  # 3:20
            (180, 220, 220, 245, 0.7),  # 3:40
            (180, 240, 240, 265, 0.7),  # 4:00
            (180, 260, 260, 285, 0.7),  # 4:20
        ]),
        ("5层: 3:20→3:40→4:00→4:20→4:40", [
            (180, 200, 200, 225, 0.7),  # 3:20
            (180, 220, 220, 245, 0.7),  # 3:40
            (180, 240, 240, 265, 0.7),  # 4:00
            (180, 260, 260, 285, 0.7),  # 4:20
            (180, 280, 280, 296, 0.7),  # 4:40
        ]),
        ("5层: 3:10→3:30→3:50→4:10→4:30", [
            (180, 190, 190, 215, 0.7),  # 3:10
            (180, 210, 210, 235, 0.7),  # 3:30
            (180, 230, 230, 255, 0.7),  # 3:50
            (180, 250, 250, 275, 0.7),  # 4:10
            (180, 270, 270, 295, 0.7),  # 4:30
        ]),
        ("3层+质量: 3:40(c≥3)→4:10(c≥2)→4:40", [
            (180, 220, 220, 245, 0.7, 3),  # 3:40, 连续≥3
            (180, 250, 250, 275, 0.7, 2),  # 4:10, 连续≥2
            (180, 280, 280, 296, 0.7, 0),  # 4:40, 无要求
        ]),
        ("3层+质量: 3:20(c≥5)→3:40(c≥3)→4:10", [
            (180, 200, 200, 225, 0.7, 5),  # 3:20, 连续≥5
            (180, 220, 220, 245, 0.7, 3),  # 3:40, 连续≥3
            (180, 250, 250, 275, 0.7, 0),  # 4:10, 无要求
        ]),
        ("4层+质量: 3:20(c≥5)→3:40(c≥3)→4:00(c≥2)→4:20", [
            (180, 200, 200, 225, 0.7, 5),
            (180, 220, 220, 245, 0.7, 3),
            (180, 240, 240, 265, 0.7, 2),
            (180, 260, 260, 285, 0.7, 0),
        ]),
        # 更长稳定期
        ("3层: 2:00-3:40→4:10→4:40 稳70%", [
            (120, 220, 220, 245, 0.7),
            (120, 250, 250, 275, 0.7),
            (120, 280, 280, 296, 0.7),
        ]),
        ("3层: 1:00-3:40→4:10→4:40 稳70%", [
            (60, 220, 220, 245, 0.7),
            (60, 250, 250, 275, 0.7),
            (60, 280, 280, 296, 0.7),
        ]),
    ]

    print_table_header()

    layer_results = []
    for plan_name, layers in layer_plans:
        tr_trades, te_trades = [], []

        for label, data, tlist in [("tr", train, tr_trades), ("te", test, te_trades)]:
            for bar in data:
                if bar["final_dir"] == 0: continue
                snaps = bar["snaps"]
                matched = False
                for layer in layers:
                    if len(layer) == 6:
                        ss, se, rws, rwe, msp, min_c = layer
                    else:
                        ss, se, rws, rwe, msp = layer
                        min_c = 0
                    sd = get_stable_dir(snaps, ss, se, msp)
                    if sd is None: continue
                    ed, sr = sd
                    rev_sec = find_reversal(snaps, ed, rws, rwe)
                    if rev_sec is None: continue
                    if min_c > 0:
                        consec = count_consecutive(snaps, rev_sec, -ed)
                        if consec < min_c: continue
                    secs_left = 300 - rev_sec
                    tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                  "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})
                    matched = True
                    break  # 匹配第一个层即停

        tr = eval_trades(tr_trades, n_tr)
        te = eval_trades(te_trades, n_te)
        if tr is None or te is None or te["n"] < 10: continue
        te["avg_secs"] = np.mean([t["secs_before_close"] for t in te_trades])
        te["avg_profit"] = np.mean([t["profit_if_win"] for t in te_trades])
        tr["avg_secs"] = np.mean([t["secs_before_close"] for t in tr_trades])
        mark = " ★★" if te["daily_ev"] > 8 else (" ★" if te["daily_ev"] > 5 else "")
        print_row(plan_name, tr, te, mark)
        layer_results.append({"name": plan_name, "tr": tr, "te": te, "te_trades": te_trades})

    # ========================================================================
    # 优化5: 每根K线多次入场
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("优化5: 每根K线多次入场 — 第一次入场后方向翻回, 可在后续窗口再入场")
    print("每次入场独立计算盈亏 (相当于下多单)")
    print(f"{'='*130}")
    print_table_header()

    multi_windows = [
        ("2窗: 3:40+4:20", [(220, 245), (260, 285)]),
        ("2窗: 3:40+4:40", [(220, 245), (280, 296)]),
        ("3窗: 3:20+3:50+4:20", [(200, 225), (230, 255), (260, 285)]),
        ("3窗: 3:40+4:10+4:40", [(220, 245), (250, 275), (280, 296)]),
        ("4窗: 3:20+3:40+4:00+4:20", [(200, 225), (220, 245), (240, 265), (260, 285)]),
        ("5窗: 3:20+3:40+4:00+4:20+4:40", [(200, 225), (220, 245), (240, 265), (260, 285), (280, 296)]),
    ]

    for plan_name, windows in multi_windows:
        tr_trades, te_trades = [], []

        for label, data, tlist in [("tr", train, tr_trades), ("te", test, te_trades)]:
            for bar in data:
                if bar["final_dir"] == 0: continue
                snaps = bar["snaps"]
                sd = get_stable_dir(snaps, 180, 200, 0.7)
                if sd is None: continue
                ed, sr = sd

                for rws, rwe in windows:
                    rev_sec = find_reversal(snaps, ed, rws, rwe)
                    if rev_sec is None: continue
                    secs_left = 300 - rev_sec
                    tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                  "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})

        tr = eval_trades(tr_trades, n_tr)
        te = eval_trades(te_trades, n_te)
        if tr is None or te is None: continue
        te["avg_secs"] = np.mean([t["secs_before_close"] for t in te_trades])
        te["avg_profit"] = np.mean([t["profit_if_win"] for t in te_trades])
        tr["avg_secs"] = np.mean([t["secs_before_close"] for t in tr_trades])
        mark = " ★★" if te["daily_ev"] > 10 else (" ★" if te["daily_ev"] > 5 else "")
        print_row(plan_name, tr, te, mark)

    # ========================================================================
    # 优化6: 时段效应
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("优化6: 时段效应 — 不同小时的反转胜率差异")
    print("使用策略: 3:00-3:40稳(70%) 3:40反转 无确认")
    print(f"{'='*130}")

    hour_data = defaultdict(lambda: {"tr_w": 0, "tr_l": 0, "te_w": 0, "te_l": 0, "te_pnl": 0})
    for label, data in [("tr", train), ("te", test)]:
        for bar in data:
            if bar["final_dir"] == 0: continue
            snaps = bar["snaps"]
            sd = get_stable_dir(snaps, 180, 220, 0.7)
            if sd is None: continue
            ed, sr = sd
            rev_sec = find_reversal(snaps, ed, 220, 245)
            if rev_sec is None: continue
            win = (-ed == bar["final_dir"])
            h = bar["hour"]
            secs_left = 300 - rev_sec
            pnl = profit_ratio(secs_left) if win else -1.0
            if label == "tr":
                hour_data[h]["tr_w" if win else "tr_l"] += 1
            else:
                hour_data[h]["te_w" if win else "te_l"] += 1
                hour_data[h]["te_pnl"] += pnl

    print(f"\n  {'小时':>4} │ {'训胜':>4} {'训负':>4} {'训胜率':>6} │ {'测胜':>4} {'测负':>4} {'测胜率':>6} │ {'测PnL':>7}")
    print("  " + "─" * 65)
    for h in sorted(hour_data.keys()):
        d = hour_data[h]
        tr_t = d["tr_w"] + d["tr_l"]
        te_t = d["te_w"] + d["te_l"]
        tr_wr = d["tr_w"] / tr_t if tr_t > 0 else 0
        te_wr = d["te_w"] / te_t if te_t > 0 else 0
        print(f"  {h:>4}h │ {d['tr_w']:>4} {d['tr_l']:>4} {tr_wr:>5.1%} │ {d['te_w']:>4} {d['te_l']:>4} {te_wr:>5.1%} │ {d['te_pnl']:>+6.2f}")

    # 排除低胜率时段
    print(f"\n  排除低胜率时段 (<55%训练集):")
    good_hours_tr = set(h for h, d in hour_data.items()
                        if (d["tr_w"] + d["tr_l"]) >= 5 and d["tr_w"] / (d["tr_w"] + d["tr_l"]) >= 0.55)
    print(f"  保留时段: {sorted(good_hours_tr)}")

    # 用好时段过滤
    print_table_header()
    for ss, se, rws, rwe, msp, base_desc in base_configs:
        for use_filter in [False, True]:
            desc = f"{base_desc} {'排除差时段' if use_filter else '全时段'}"
            tr_trades, te_trades = [], []
            for label, data, tlist in [("tr", train, tr_trades), ("te", test, te_trades)]:
                for bar in data:
                    if bar["final_dir"] == 0: continue
                    if use_filter and bar["hour"] not in good_hours_tr: continue
                    snaps = bar["snaps"]
                    sd = get_stable_dir(snaps, ss, se, msp)
                    if sd is None: continue
                    ed, sr = sd
                    rev_sec = find_reversal(snaps, ed, rws, rwe)
                    if rev_sec is None: continue
                    secs_left = 300 - rev_sec
                    tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                  "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})
            tr = eval_trades(tr_trades, n_tr)
            te = eval_trades(te_trades, n_te)
            if tr is None or te is None or te["n"] < 10: continue
            te["avg_secs"] = np.mean([t["secs_before_close"] for t in te_trades])
            te["avg_profit"] = np.mean([t["profit_if_win"] for t in te_trades])
            tr["avg_secs"] = np.mean([t["secs_before_close"] for t in tr_trades])
            mark = " ★★" if te["daily_ev"] > 8 else (" ★" if te["daily_ev"] > 5 else "")
            print_row(desc, tr, te, mark)

    # ========================================================================
    # 优化7: 综合最优 — 组合以上发现
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("优化7: 综合最优组合")
    print(f"{'='*130}")
    print_table_header()

    combined_plans = [
        # (名称, layers, min_consec_per_layer, hour_filter, dir_filter)
        ("基线: 3:40单层", [(180, 220, 220, 245, 0.7, 0)], False, None),
        ("3:40+连续≥3s", [(180, 220, 220, 245, 0.7, 3)], False, None),
        ("3:40+连续≥3s+好时段", [(180, 220, 220, 245, 0.7, 3)], True, None),
        ("3:40+连续≥5s", [(180, 220, 220, 245, 0.7, 5)], False, None),
        ("多层3:40(c≥3)→4:10→4:40", [(180,220,220,245,0.7,3),(180,250,250,275,0.7,0),(180,280,280,296,0.7,0)], False, None),
        ("多层3:40(c≥3)→4:10→4:40+好时段", [(180,220,220,245,0.7,3),(180,250,250,275,0.7,0),(180,280,280,296,0.7,0)], True, None),
        ("多层3:20(c≥5)→3:40(c≥3)→4:10", [(180,200,200,225,0.7,5),(180,220,220,245,0.7,3),(180,250,250,275,0.7,0)], False, None),
        ("多层3:20(c≥5)→3:40(c≥3)→4:10+好时段", [(180,200,200,225,0.7,5),(180,220,220,245,0.7,3),(180,250,250,275,0.7,0)], True, None),
        ("4层3:20(c≥5)→3:40(c≥3)→4:00(c≥2)→4:20", [(180,200,200,225,0.7,5),(180,220,220,245,0.7,3),(180,240,240,265,0.7,2),(180,260,260,285,0.7,0)], False, None),
        ("4层+好时段", [(180,200,200,225,0.7,5),(180,220,220,245,0.7,3),(180,240,240,265,0.7,2),(180,260,260,285,0.7,0)], True, None),
        ("多入场: 3:40+4:10+4:40", "multi", False, None),
        ("多入场: 3:40+4:10+4:40+好时段", "multi", True, None),
    ]

    for plan_name, layers, use_hour, dir_f in combined_plans:
        tr_trades, te_trades = [], []

        for label, data, tlist in [("tr", train, tr_trades), ("te", test, te_trades)]:
            for bar in data:
                if bar["final_dir"] == 0: continue
                if use_hour and bar["hour"] not in good_hours_tr: continue
                snaps = bar["snaps"]

                if layers == "multi":
                    # 多次入场模式
                    sd = get_stable_dir(snaps, 180, 220, 0.7)
                    if sd is None: continue
                    ed, sr = sd
                    for rws, rwe in [(220, 245), (250, 275), (280, 296)]:
                        rev_sec = find_reversal(snaps, ed, rws, rwe)
                        if rev_sec is None: continue
                        secs_left = 300 - rev_sec
                        tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                      "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})
                else:
                    # 多层优先级模式
                    for layer in layers:
                        ss, se, rws, rwe, msp, min_c = layer
                        sd = get_stable_dir(snaps, ss, se, msp)
                        if sd is None: continue
                        ed, sr = sd
                        if dir_f == "l2s" and ed != 1: continue
                        if dir_f == "s2l" and ed != -1: continue
                        rev_sec = find_reversal(snaps, ed, rws, rwe)
                        if rev_sec is None: continue
                        if min_c > 0:
                            consec = count_consecutive(snaps, rev_sec, -ed)
                            if consec < min_c: continue
                        secs_left = 300 - rev_sec
                        tlist.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                      "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})
                        break

        tr = eval_trades(tr_trades, n_tr)
        te = eval_trades(te_trades, n_te)
        if tr is None or te is None or te["n"] < 10: continue
        te["avg_secs"] = np.mean([t["secs_before_close"] for t in te_trades])
        te["avg_profit"] = np.mean([t["profit_if_win"] for t in te_trades])
        tr["avg_secs"] = np.mean([t["secs_before_close"] for t in tr_trades])
        mark = " ★★" if te["daily_ev"] > 10 else (" ★" if te["daily_ev"] > 6 else "")
        print_row(plan_name, tr, te, mark)

    # ========================================================================
    # Top 综合策略每日明细
    # ========================================================================
    print(f"\n\n{'='*130}")
    print("Top 策略每日盈利明细 (多入场: 3:40+4:10+4:40)")
    print(f"{'='*130}")

    for use_hour in [False, True]:
        te_trades = []
        desc = f"多入场 3:40+4:10+4:40 {'好时段' if use_hour else '全时段'}"
        for bar in test:
            if bar["final_dir"] == 0: continue
            if use_hour and bar["hour"] not in good_hours_tr: continue
            snaps = bar["snaps"]
            sd = get_stable_dir(snaps, 180, 220, 0.7)
            if sd is None: continue
            ed, sr = sd
            for rws, rwe in [(220, 245), (250, 275), (280, 296)]:
                rev_sec = find_reversal(snaps, ed, rws, rwe)
                if rev_sec is None: continue
                secs_left = 300 - rev_sec
                te_trades.append({"win": (-ed == bar["final_dir"]), "date": bar["date"],
                                  "secs_before_close": secs_left, "profit_if_win": profit_ratio(secs_left)})

        daily = defaultdict(lambda: {"w": 0, "l": 0, "pnl": 0, "n": 0})
        for t in te_trades:
            d = t["date"]
            daily[d]["n"] += 1
            pnl = t["profit_if_win"] if t["win"] else -1.0
            daily[d]["pnl"] += pnl
            if t["win"]: daily[d]["w"] += 1
            else: daily[d]["l"] += 1

        n = len(te_trades)
        w = sum(1 for t in te_trades if t["win"])
        total_pnl = sum(t["profit_if_win"] if t["win"] else -1.0 for t in te_trades)

        print(f"\n  >>> {desc} <<<")
        print(f"  测试集: {n_te}天, {n}笔, 日均{n/n_te:.1f}笔, 胜率{w/n:.1%}, 日EV {total_pnl/n_te:.2f}")
        print(f"\n  {'日期':<12} │ {'笔':>3} {'胜':>3} {'负':>3} {'胜率':>5} │ {'可变PnL':>7}")
        print(f"  {'─'*50}")
        pd_count = 0
        for d in sorted(daily.keys()):
            dd = daily[d]
            wr = dd["w"] / dd["n"] if dd["n"] > 0 else 0
            p = "+" if dd["pnl"] >= 0 else ""
            if dd["pnl"] >= 0: pd_count += 1
            bar_vis = "█" * dd["w"] + "░" * dd["l"]
            print(f"  {d}  │ {dd['n']:>3} {dd['w']:>3} {dd['l']:>3} {wr:>4.0%} │ {p}{dd['pnl']:>6.2f}  {bar_vis}")
        print(f"  {'─'*50}")
        print(f"  合计: {'+' if total_pnl>=0 else ''}{total_pnl:.2f}, 盈利天数: {pd_count}/{len(daily)}={pd_count/len(daily):.0%}")

    print(f"\n\n{'='*130}")
    print("完成!")
    print(f"{'='*130}")


if __name__ == "__main__":
    main()

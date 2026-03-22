"""
导出晚期反转策略的交易信号 (含1s K线数据)
每种策略随机采样最多100条, 供前端回测查看
"""

import psycopg2
import pandas as pd
import numpy as np
import json
import random
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")


def fetch_1s_full():
    """获取完整的1s OHLCV数据"""
    conn = psycopg2.connect(dbname="trading_bot", user="fitztalbot",
                            password="fitz-1992", host="localhost",
                            sslmode="disable")
    df = pd.read_sql("""
        SELECT time, open, high, low, close, volume
        FROM klines
        WHERE symbol='BTCUSDT' AND interval='1s'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    df["time"] = df["time"].dt.tz_convert("Asia/Shanghai")
    return df


def build_bars(df_1s):
    """构建5min K线, 提取每秒快照 (仅用close计算方向)"""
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
            "snaps": snaps,
            "date": bar_time.date(),
            "grp_index": grp.index,  # 保留原始索引用于提取kline数据
        })

    return bars


def detect_late_reversal(bar, stable_start=180, stable_end=270,
                          reversal_window_start=270, reversal_window_end=295,
                          confirm_secs=5, min_stable_pct=0.7):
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


def extract_klines(df_1s, bar, pad_before=60, pad_after=60):
    """提取某个5min bar的1s K线数据, 前后各加一些padding"""
    bar_start = bar["time"]
    bar_end = bar_start + pd.Timedelta(minutes=5)
    t_start = bar_start - pd.Timedelta(seconds=pad_before)
    t_end = bar_end + pd.Timedelta(seconds=pad_after)

    mask = (df_1s["time"] >= t_start) & (df_1s["time"] < t_end)
    subset = df_1s[mask]

    klines = []
    for _, row in subset.iterrows():
        klines.append({
            "time": int(row["time"].timestamp()),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        })

    return klines


def main():
    print("加载1s数据 (完整OHLCV)...")
    df_1s = fetch_1s_full()
    print(f"数据: {len(df_1s)}条")

    print("构建5min K线...")
    bars = build_bars(df_1s)
    print(f"有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    test = [b for b in bars if b["date"] in test_dates]
    print(f"测试集: {len(test)}根")

    # 5种策略配置 (来自结果表)
    strategies = [
        {
            "name": "确认8s",
            "desc": "3:00-4:30稳定, 4:30后反转, 确认8s",
            "params": (180, 270, 270, 295, 8, 0.7),
        },
        {
            "name": "4m40后反转_确认5s",
            "desc": "3:00-4:40稳定, 4:40后反转, 确认5s",
            "params": (180, 280, 280, 296, 5, 0.7),
        },
        {
            "name": "确认5s",
            "desc": "3:00-4:30稳定, 4:30后反转, 确认5s",
            "params": (180, 270, 270, 295, 5, 0.7),
        },
        {
            "name": "确认3s",
            "desc": "3:00-4:30稳定, 4:30后反转, 确认3s",
            "params": (180, 270, 270, 295, 3, 0.7),
        },
        {
            "name": "无确认",
            "desc": "3:00-4:30稳定, 4:30后反转, 无确认",
            "params": (180, 270, 270, 295, 0, 0.7),
        },
    ]

    for strat in strategies:
        print(f"\n处理策略: {strat['name']}...")
        ss, se, rws, rwe, cs, msp = strat["params"]

        trades = []
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            rev = detect_late_reversal(bar, ss, se, rws, rwe, cs, msp)
            if rev is None:
                continue

            win = rev["new_dir"] == bar["final_dir"]
            trades.append({
                "bar": bar,
                "rev": rev,
                "win": win,
            })

        print(f"  总交易: {len(trades)}笔, 胜率: {sum(t['win'] for t in trades)/len(trades):.1%}")

        # 随机采样100条
        if len(trades) > 100:
            sampled = random.sample(trades, 100)
        else:
            sampled = trades

        # 按胜负混合排序 (先按时间)
        sampled.sort(key=lambda t: t["bar"]["time"])

        # 提取kline数据并构建导出结构
        export_trades = []
        for i, t in enumerate(sampled):
            bar = t["bar"]
            rev = t["rev"]

            print(f"  提取kline {i+1}/{len(sampled)}...", end="\r")

            klines = extract_klines(df_1s, bar, pad_before=60, pad_after=60)

            bar_start_ts = int(bar["time"].timestamp())
            bar_end_ts = bar_start_ts + 300

            # 关键时刻的时间戳
            stable_start_ts = bar_start_ts + strat["params"][0]
            stable_end_ts = bar_start_ts + strat["params"][1]
            reversal_ts = bar_start_ts + rev["reversal_sec"]
            entry_ts = bar_start_ts + rev["entry_sec"]

            export_trades.append({
                "index": i,
                "bar_time": bar["time"].isoformat(),
                "bar_start_ts": bar_start_ts,
                "bar_end_ts": bar_end_ts,
                "open": float(bar["open"]),
                "close": float(bar["close"]),
                "direction": "long" if rev["new_dir"] == 1 else "short",
                "established_dir": "long" if rev["established_dir"] == 1 else "short",
                "result": "win" if t["win"] else "loss",
                "reversal_sec": rev["reversal_sec"],
                "entry_sec": rev["entry_sec"],
                "spread_at_entry": float(rev["spread_at_entry"]),
                "stable_ratio": float(rev["stable_ratio"]),
                "klines": klines,
                "markers": [
                    {"time": stable_start_ts, "type": "stable_start",
                     "label": "稳定期开始", "color": "#3b82f6"},
                    {"time": stable_end_ts, "type": "stable_end",
                     "label": "稳定期结束", "color": "#3b82f6"},
                    {"time": reversal_ts, "type": "reversal",
                     "label": "反转!", "color": "#f59e0b"},
                    {"time": entry_ts, "type": "entry",
                     "label": "入场", "color": "#10b981"},
                    {"time": bar_end_ts, "type": "close",
                     "label": "收盘", "color": "#8b5cf6"},
                ],
            })

        # 统计
        wins = sum(1 for t in export_trades if t["result"] == "win")
        losses = len(export_trades) - wins

        output = {
            "strategy": strat["name"],
            "description": strat["desc"],
            "params": {
                "stable_start": strat["params"][0],
                "stable_end": strat["params"][1],
                "reversal_window_start": strat["params"][2],
                "reversal_window_end": strat["params"][3],
                "confirm_secs": strat["params"][4],
                "min_stable_pct": strat["params"][5],
            },
            "summary": {
                "total": len(export_trades),
                "wins": wins,
                "losses": losses,
                "win_rate": wins / len(export_trades) if export_trades else 0,
            },
            "trades": export_trades,
        }

        filename = f"trades_{strat['name']}.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=None)

        file_size = len(json.dumps(output)) / 1024 / 1024
        print(f"  导出: {filename} ({len(export_trades)}笔, {file_size:.1f}MB)")

    print("\n完成!")


if __name__ == "__main__":
    main()

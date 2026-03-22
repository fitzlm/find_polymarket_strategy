"""
1s数据策略测试
==============
策略: 在5min K线最后30秒，如果当前价与open的价差较小，
      则下注当前5min K线的方向会反转。

赔率:
  - 价差 < 6:  盈利40%, 亏损100% (需胜率 > 71.4%)
  - 价差 6~10: 盈利30%, 亏损100% (需胜率 > 76.9%)

训练/测试: 前半段 / 后半段
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict

def fetch_1s():
    conn = psycopg2.connect(dbname="trading_bot", user="fitztalbot",
                            password="fitz-1992", host="localhost",
                            sslmode="disable")
    df = pd.read_sql("""
        SELECT time, open, high, low, close, volume
        FROM klines WHERE symbol='BTCUSDT' AND interval='1s'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    df["time"] = df["time"].dt.tz_convert("Asia/Shanghai")
    return df


def build_5m_candles(df_1s):
    """从1s数据构建5min K线, 并保留每根K线最后30秒的详细数据"""
    df = df_1s.copy()
    # 对齐到5min边界
    df["bar_5m"] = df["time"].dt.floor("5min")

    candles = []
    for bar_time, group in df.groupby("bar_5m"):
        if len(group) < 60:  # 至少1分钟数据才算有效
            continue

        bar_end = bar_time + pd.Timedelta(minutes=5)
        o = group.iloc[0]["open"]
        h = group["high"].max()
        l = group["low"].min()
        c = group.iloc[-1]["close"]

        # 最后30秒的数据
        last_30s_start = bar_end - pd.Timedelta(seconds=30)
        last_30s = group[group["time"] >= last_30s_start]

        # 最后30秒内每秒的价格快照
        snapshots = []
        for sec_offset in [30, 25, 20, 15, 10, 5]:
            t = bar_end - pd.Timedelta(seconds=sec_offset)
            before_t = group[group["time"] <= t]
            if len(before_t) > 0:
                snapshots.append({
                    "sec_before_end": sec_offset,
                    "price": before_t.iloc[-1]["close"],
                    "spread_from_open": before_t.iloc[-1]["close"] - o,
                })

        candles.append({
            "time": bar_time,
            "open": o, "high": h, "low": l, "close": c,
            "direction": 1 if c > o else (-1 if c < o else 0),
            "spread": abs(c - o),
            "snapshots": snapshots,
            "last_30s_count": len(last_30s),
        })

    return candles


def simulate_strategy(candles, entry_seconds=30, spread_thresholds=None):
    """
    模拟策略:
    在5min K线结束前entry_seconds秒, 查看当时价格与open的价差(spread).
    如果spread在某个阈值内, 则下注当前方向会反转.

    用最终收盘价判定: 如果最终方向确实反转了→赢, 否则→输

    注意: 用户说"根据价格的5min上涨或下跌方向来买" + "实现价格反转"
    意思是: 在最后30秒看到价格相对open是涨的, 就买涨方向不变(不反转)

    但再读一遍: "在最后30秒5 min kline的实现价格反转" - 这是说预测反转?
    还是说下注方向 = 当前方向(赌不反转)?

    我两种都测试。
    """
    if spread_thresholds is None:
        spread_thresholds = [(0, 6, 0.40), (6, 10, 0.30)]  # (min, max, profit_pct)

    results_follow = []  # 策略A: 跟随当前方向(赌不反转)
    results_reverse = []  # 策略B: 反转(赌反转)

    for candle in candles:
        final_dir = candle["direction"]
        if final_dir == 0:
            continue

        # 找到entry_seconds秒前的价格快照
        snap = None
        for s in candle["snapshots"]:
            if s["sec_before_end"] == entry_seconds:
                snap = s
                break

        if snap is None:
            continue

        spread = abs(snap["spread_from_open"])
        current_dir = 1 if snap["spread_from_open"] > 0 else (-1 if snap["spread_from_open"] < 0 else 0)

        if current_dir == 0:
            continue

        # 判断属于哪个赔率档位
        profit_pct = None
        for smin, smax, pct in spread_thresholds:
            if smin <= spread < smax:
                profit_pct = pct
                break

        if profit_pct is None:
            continue  # 不在任何阈值范围内, 不下注

        # 策略A: 跟随 (赌最终方向 = 当前方向)
        if final_dir == current_dir:
            results_follow.append({"win": True, "pnl": profit_pct, "spread": spread,
                                   "profit_pct": profit_pct, "time": candle["time"]})
        else:
            results_follow.append({"win": False, "pnl": -1.0, "spread": spread,
                                   "profit_pct": profit_pct, "time": candle["time"]})

        # 策略B: 反转 (赌最终方向 != 当前方向)
        if final_dir != current_dir:
            results_reverse.append({"win": True, "pnl": profit_pct, "spread": spread,
                                    "profit_pct": profit_pct, "time": candle["time"]})
        else:
            results_reverse.append({"win": False, "pnl": -1.0, "spread": spread,
                                    "profit_pct": profit_pct, "time": candle["time"]})

    return results_follow, results_reverse


def analyze(results, label):
    if not results:
        print(f"  {label}: 无交易")
        return

    wins = sum(1 for r in results if r["win"])
    total = len(results)
    wr = wins / total
    total_pnl = sum(r["pnl"] for r in results)

    # 按赔率档位分组
    by_tier = defaultdict(list)
    for r in results:
        by_tier[r["profit_pct"]].append(r)

    print(f"\n  {label}")
    print(f"  {'─'*55}")
    print(f"  总交易: {total}, 胜: {wins}, 负: {total-wins}")
    print(f"  胜率: {wr:.1%}")
    print(f"  总盈亏: ${total_pnl:+.2f} (每注$1)")

    # 盈亏平衡胜率
    if by_tier:
        for pct, trades in sorted(by_tier.items()):
            w = sum(1 for t in trades if t["win"])
            n = len(trades)
            breakeven = 1.0 / (1.0 + pct)
            actual_wr = w / n if n > 0 else 0
            pnl = sum(t["pnl"] for t in trades)
            print(f"    盈利{pct:.0%}档: {n}笔, 胜率{actual_wr:.1%} "
                  f"(需>{breakeven:.1%}), PnL=${pnl:+.2f}")


def main():
    print("加载1s数据...")
    df_1s = fetch_1s()
    print(f"1s数据: {len(df_1s)}条, {df_1s['time'].min()} ~ {df_1s['time'].max()}")

    print("\n构建5min K线...")
    candles = build_5m_candles(df_1s)
    print(f"有效5min K线: {len(candles)}根")

    if len(candles) == 0:
        print("没有足够数据")
        return

    # 先看基础统计
    spreads = [c["spread"] for c in candles]
    dirs = [c["direction"] for c in candles]
    print(f"\n5min K线统计:")
    print(f"  价差: 均值=${np.mean(spreads):.1f}, 中位=${np.median(spreads):.1f}, "
          f"最大=${max(spreads):.1f}")
    print(f"  涨/跌/平: {sum(1 for d in dirs if d>0)}/{sum(1 for d in dirs if d<0)}"
          f"/{sum(1 for d in dirs if d==0)}")

    # 价差分布
    print(f"\n  价差分布:")
    for lo, hi in [(0,3),(3,6),(6,10),(10,20),(20,50),(50,999)]:
        cnt = sum(1 for s in spreads if lo <= s < hi)
        print(f"    ${lo}-${hi}: {cnt}根 ({cnt/len(candles):.1%})")

    # 反转率分析: 在最后30秒, 不同价差下方向翻转的概率
    print(f"\n反转率分析 (最后30秒时的方向 vs 最终方向):")
    print(f"  {'入场时刻':>10} {'价差范围':>10} {'总数':>5} {'不反转':>6} {'反转':>5} {'不反转率':>8} {'反转率':>7}")
    print(f"  {'─'*60}")

    for sec in [30, 25, 20, 15, 10, 5]:
        for smin, smax in [(0,6), (6,10), (10,20)]:
            same = 0
            flip = 0
            for candle in candles:
                final_dir = candle["direction"]
                if final_dir == 0: continue
                snap = None
                for s in candle["snapshots"]:
                    if s["sec_before_end"] == sec:
                        snap = s
                        break
                if snap is None: continue
                spread = abs(snap["spread_from_open"])
                cur_dir = 1 if snap["spread_from_open"] > 0 else (-1 if snap["spread_from_open"] < 0 else 0)
                if cur_dir == 0: continue
                if smin <= spread < smax:
                    if cur_dir == final_dir:
                        same += 1
                    else:
                        flip += 1
            total = same + flip
            if total > 0:
                print(f"  {sec:>8}s前 ${smin:>3}-${smax:<3}  {total:>5} {same:>6} {flip:>5} "
                      f"{same/total:>7.1%} {flip/total:>7.1%}")

    # 训练/测试拆分
    mid = len(candles) // 2
    train = candles[:mid]
    test = candles[mid:]

    print(f"\n{'='*70}")
    print(f"训练集: {len(train)}根 ({train[0]['time']} ~ {train[-1]['time']})")
    print(f"测试集: {len(test)}根 ({test[0]['time']} ~ {test[-1]['time']})")
    print(f"{'='*70}")

    thresholds = [(0, 6, 0.40), (6, 10, 0.30)]

    for label, data in [("训练集", train), ("测试集", test)]:
        print(f"\n{'─'*60}")
        print(f"  {label}")
        print(f"{'─'*60}")

        for sec in [30, 20, 10, 5]:
            f, r = simulate_strategy(data, entry_seconds=sec, spread_thresholds=thresholds)
            print(f"\n  === 入场时点: 收盘前{sec}秒 ===")
            analyze(f, f"策略A: 跟随当前方向 (赌不反转)")
            analyze(r, f"策略B: 赌反转")

    # 额外测试: 不同价差阈值
    print(f"\n\n{'='*70}")
    print(f"价差阈值敏感性 (测试集, 收盘前30秒)")
    print(f"{'='*70}")

    for smax in [3, 5, 6, 8, 10, 15, 20]:
        thx = [(0, smax, 0.40)]
        f, r = simulate_strategy(test, entry_seconds=30, spread_thresholds=thx)
        if f:
            wr_f = sum(1 for x in f if x["win"]) / len(f)
            pnl_f = sum(x["pnl"] for x in f)
            wr_r = sum(1 for x in r if x["win"]) / len(r)
            pnl_r = sum(x["pnl"] for x in r)
            print(f"  价差<${smax:<3}: {len(f):>3}笔 | "
                  f"跟随WR={wr_f:.1%} PnL=${pnl_f:>+6.2f} | "
                  f"反转WR={wr_r:.1%} PnL=${pnl_r:>+6.2f}")


if __name__ == "__main__":
    main()

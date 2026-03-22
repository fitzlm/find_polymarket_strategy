"""
V4 创新策略探索
================
全新思路, 不再依赖常规技术指标组合:

1. 吸筹/派发: 高量小实体 = 大户吸收 → 即将反转
2. 速度衰竭: 涨速/跌速递减 → 动力耗尽
3. TBR趋势背离: 价格创新高但TBR在下降
4. 波动压缩突破: 连续窄幅后的方向性突破
5. 整数关口效应: 接近整百/整千价位的行为
6. 时间模式: 特定小时+星期的季节性
7. 连续K线形态: 特定序列模式
8. 跨品种TBR背离: BTC TBR涨但ETH TBR跌
9. 量价吸收率: 单位成交量推动的价格幅度
10. 高级别K线内部位置: 当前价在1h K线的上半还是下半
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

TRAIN_END = "2025-11-21"

def get_conn():
    return psycopg2.connect(dbname="trading_bot", user="fitztalbot",
                            password="fitz-1992", host="localhost")

def fetch_5m(sym):
    conn = get_conn()
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume,
               taker_buy_base_volume, num_trades
        FROM klines WHERE symbol='{sym}' AND interval='5m'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df

def fetch_htf(sym, itv):
    conn = get_conn()
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume, taker_buy_base_volume
        FROM klines WHERE symbol='{sym}' AND interval='{itv}'
        AND time >= '2025-01-01' ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df

def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(s, p=14):
    d = s.diff(); g = d.where(d>0,0.0); l = (-d).where(d<0,0.0)
    return 100 - 100/(1 + g.ewm(com=p-1,min_periods=p).mean() / l.ewm(com=p-1,min_periods=p).mean())


def prepare(df, other_df=None):
    df = df.copy()
    df["dir"] = np.sign(df["close"] - df["open"])
    df["chg"] = (df["close"] - df["open"]) / df["open"]
    df["body"] = abs(df["close"] - df["open"])
    df["range"] = df["high"] - df["low"]
    df["body_ratio"] = df["body"] / df["range"].replace(0, np.nan)
    df["mid"] = (df["high"] + df["low"]) / 2

    # TBR
    df["tbr"] = df["taker_buy_base_volume"] / df["volume"].replace(0, np.nan)
    df["tbr_ma5"] = df["tbr"].rolling(5).mean()
    df["tbr_ma20"] = df["tbr"].rolling(20).mean()
    df["tbr_trend"] = df["tbr_ma5"] - df["tbr_ma20"]  # TBR的趋势

    df["vol_ma10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma10"].replace(0, np.nan)

    df["trades_ma10"] = df["num_trades"].rolling(10).mean()
    df["trades_ratio"] = df["num_trades"] / df["trades_ma10"].replace(0, np.nan)

    for n in [3, 5, 7]:
        df[f"up_{n}"] = df["dir"].rolling(n).apply(lambda x: (x > 0).sum())

    df["rsi"] = rsi(df["close"], 14)
    df["ema5"] = ema(df["close"], 5)
    df["ema20"] = ema(df["close"], 20)

    # ---- 创新指标 ----

    # 1. 吸筹/派发指标: 高量但小实体 = 吸收
    df["absorption"] = df["vol_ratio"] / df["body_ratio"].replace(0, np.nan).clip(lower=0.01)
    df["absorption_ma"] = df["absorption"].rolling(10).mean()

    # 2. 价格推动效率: 单位成交量推动多少价格
    df["efficiency"] = df["body"] / df["volume"].replace(0, np.nan)
    df["eff_ma10"] = df["efficiency"].rolling(10).mean()
    df["eff_ratio"] = df["efficiency"] / df["eff_ma10"].replace(0, np.nan)

    # 3. 速度: 过去N根的累积涨幅
    df["speed_3"] = df["chg"].rolling(3).sum()
    df["speed_5"] = df["chg"].rolling(5).sum()
    # 加速度: 速度的变化
    df["accel"] = df["speed_3"] - df["speed_3"].shift(3)

    # 4. 波动压缩: 过去N根的range均值
    df["range_ma5"] = df["range"].rolling(5).mean()
    df["range_ma20"] = df["range"].rolling(20).mean()
    df["squeeze"] = df["range_ma5"] / df["range_ma20"].replace(0, np.nan)

    # 5. 整数关口距离
    df["round_100"] = df["close"] % 100  # 距最近整百
    df["near_round"] = df["round_100"].apply(lambda x: min(x, 100 - x))

    # 6. TBR背离: 价格创新高但TBR在下降
    df["price_hi_5"] = df["close"].rolling(5).max()
    df["tbr_at_hi"] = np.where(df["close"] >= df["price_hi_5"] * 0.999,
                                df["tbr"], np.nan)
    df["price_lo_5"] = df["close"].rolling(5).min()
    df["tbr_at_lo"] = np.where(df["close"] <= df["price_lo_5"] * 1.001,
                                df["tbr"], np.nan)

    # 7. 连续K线形态编码
    # 编码最近3根K线的方向: 如 [1,1,-1] = "涨涨跌"
    df["pat_3"] = (df["dir"].shift(2).astype(str) + "," +
                   df["dir"].shift(1).astype(str) + "," +
                   df["dir"].astype(str))

    # 8. 时间特征
    df["hour"] = df["time"].dt.hour
    df["dow"] = df["time"].dt.dayofweek
    df["minute"] = df["time"].dt.minute

    # 前K线
    df["prev_dir"] = df["dir"].shift(1)
    df["prev_body_ratio"] = df["body_ratio"].shift(1)
    df["prev_vol_ratio"] = df["vol_ratio"].shift(1)
    df["prev_tbr"] = df["tbr"].shift(1)
    df["prev_absorption"] = df["absorption"].shift(1)

    # 跨品种
    if other_df is not None:
        o = other_df.copy()
        o["x_dir"] = np.sign(o["close"] - o["open"])
        o["x_tbr"] = o["taker_buy_base_volume"] / o["volume"].replace(0, np.nan)
        o["x_chg"] = (o["close"] - o["open"]) / o["open"]
        o["x_tbr_ma5"] = o["x_tbr"].rolling(5).mean()
        o = o[["time", "x_dir", "x_tbr", "x_chg", "x_tbr_ma5"]]
        df = pd.merge_asof(df.sort_values("time"), o.sort_values("time"),
                           on="time", direction="backward")
        df["x_prev_dir"] = df["x_dir"].shift(1)
        # 跨品种TBR背离
        df["tbr_cross_div"] = df["tbr_ma5"] - df["x_tbr_ma5"]

    df["date"] = df["time"].dt.date
    return df


def merge_htf(df, dfh, sfx):
    dh = dfh.copy()
    dh[f"h_dir_{sfx}"] = np.sign(dh["close"] - dh["open"])
    dh[f"h_ema5_{sfx}"] = ema(dh["close"], 5)
    dh[f"h_ema20_{sfx}"] = ema(dh["close"], 20)
    dh[f"h_trend_{sfx}"] = np.sign(dh[f"h_ema5_{sfx}"] - dh[f"h_ema20_{sfx}"])
    dh[f"h_tbr_{sfx}"] = dh["taker_buy_base_volume"] / dh["volume"].replace(0, np.nan)
    dh[f"h_range_{sfx}"] = dh["high"] - dh["low"]
    dh[f"h_hi_{sfx}"] = dh["high"]
    dh[f"h_lo_{sfx}"] = dh["low"]
    cols = ["time"] + [c for c in dh.columns if c.startswith("h_")]
    return pd.merge_asof(df.sort_values("time"), dh[cols].sort_values("time"),
                         on="time", direction="backward")


# ==================== 信号 ====================

def make_signals(df):
    n = len(df)
    sigs = {}

    # --- 基线 ---
    sigs["基线_反转5_s2c1"] = np.where(df["up_5"] > 2.5, -1, 1)

    # V3最佳: E2三重反转放宽
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5, tbr, r = row["up_5"], row["tbr"], row["rsi"]
        if pd.isna(u5) or pd.isna(tbr) or pd.isna(r): continue
        if u5 >= 3 and tbr > 0.52 and r > 55: s[i] = -1
        elif u5 <= 2 and tbr < 0.48 and r < 45: s[i] = 1
    sigs["V3最佳_E2三重反转"] = s

    # === 1. 吸筹/派发 ===
    # 高成交量+小实体+涨势中 → 大户在派发 → 即将跌
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        absr = row["absorption"]
        absr_ma = row["absorption_ma"]
        u5 = row["up_5"]
        if pd.isna(absr) or pd.isna(absr_ma) or pd.isna(u5): continue
        if absr > absr_ma * 1.5:  # 异常吸收
            if u5 > 3: s[i] = -1   # 涨势中异常吸收→派发→跌
            elif u5 < 2: s[i] = 1  # 跌势中异常吸收→吸筹→涨
    sigs["1a_吸筹派发"] = s

    # 1b: 更宽松
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        absr, absr_ma, u5 = row["absorption"], row["absorption_ma"], row["up_5"]
        if pd.isna(absr) or pd.isna(absr_ma) or pd.isna(u5): continue
        if absr > absr_ma * 1.2:
            if u5 > 2.5: s[i] = -1
            elif u5 < 2.5: s[i] = 1
    sigs["1b_吸筹派发_宽"] = s

    # 1c: 吸筹 + TBR确认
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        absr, absr_ma, u5, tbr = row["absorption"], row["absorption_ma"], row["up_5"], row["tbr"]
        if pd.isna(absr) or pd.isna(absr_ma) or pd.isna(u5) or pd.isna(tbr): continue
        if absr > absr_ma * 1.3:
            if u5 > 3 and tbr > 0.52: s[i] = -1
            elif u5 < 2 and tbr < 0.48: s[i] = 1
    sigs["1c_吸筹+TBR"] = s

    # === 2. 速度衰竭 ===
    # 还在涨但加速度变负 → 要反转了
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        sp5, acc = row["speed_5"], row["accel"]
        if pd.isna(sp5) or pd.isna(acc): continue
        if sp5 > 0 and acc < -0.001:  # 涨势减速
            s[i] = -1
        elif sp5 < 0 and acc > 0.001:  # 跌势减速
            s[i] = 1
    sigs["2a_速度衰竭"] = s

    # 2b: 速度衰竭 + RSI
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        sp5, acc, r = row["speed_5"], row["accel"], row["rsi"]
        if pd.isna(sp5) or pd.isna(acc) or pd.isna(r): continue
        if sp5 > 0 and acc < -0.001 and r > 55:
            s[i] = -1
        elif sp5 < 0 and acc > 0.001 and r < 45:
            s[i] = 1
    sigs["2b_速度衰竭+RSI"] = s

    # 2c: 速度衰竭 + TBR
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        sp5, acc, tbr = row["speed_5"], row["accel"], row["tbr"]
        if pd.isna(sp5) or pd.isna(acc) or pd.isna(tbr): continue
        if sp5 > 0 and acc < -0.001 and tbr > 0.52:
            s[i] = -1
        elif sp5 < 0 and acc > 0.001 and tbr < 0.48:
            s[i] = 1
    sigs["2c_速度衰竭+TBR"] = s

    # === 3. TBR趋势背离 ===
    # 价格在涨但TBR趋势在跌 → 买方力量减弱
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5, tbr_t = row["up_5"], row["tbr_trend"]
        if pd.isna(u5) or pd.isna(tbr_t): continue
        if u5 > 3 and tbr_t < -0.01:  # 涨但TBR趋势下
            s[i] = -1
        elif u5 < 2 and tbr_t > 0.01:  # 跌但TBR趋势上
            s[i] = 1
    sigs["3a_TBR趋势背离"] = s

    # 3b: 更敏感
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5, tbr_t = row["up_5"], row["tbr_trend"]
        if pd.isna(u5) or pd.isna(tbr_t): continue
        if u5 > 2.5 and tbr_t < -0.005:
            s[i] = -1
        elif u5 < 2.5 and tbr_t > 0.005:
            s[i] = 1
    sigs["3b_TBR背离_敏感"] = s

    # === 4. 波动压缩突破 ===
    # 窄幅震荡后出现方向→跟随
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        sq, pdir, pbr = row["squeeze"], row["prev_dir"], row["prev_body_ratio"]
        if pd.isna(sq) or pd.isna(pdir) or pd.isna(pbr): continue
        if sq < 0.6 and pbr > 0.6 and pdir != 0:  # 压缩后大实体
            s[i] = pdir  # 跟随突破方向
    sigs["4a_压缩突破_跟随"] = s

    # 4b: 压缩突破反转
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        sq, pdir, pbr = row["squeeze"], row["prev_dir"], row["prev_body_ratio"]
        if pd.isna(sq) or pd.isna(pdir) or pd.isna(pbr): continue
        if sq < 0.6 and pbr > 0.6 and pdir != 0:
            s[i] = -pdir  # 反转(假突破)
    sigs["4b_压缩突破_反转"] = s

    # === 5. 价格推动效率下降 ===
    # 需要更多的量才能推动价格 → 动力衰竭
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        er, u5 = row["eff_ratio"], row["up_5"]
        if pd.isna(er) or pd.isna(u5): continue
        if er < 0.5 and u5 > 3:  # 效率低+涨势 → 衰竭
            s[i] = -1
        elif er < 0.5 and u5 < 2:
            s[i] = 1
    sigs["5a_效率衰竭"] = s

    # 5b: 效率衰竭 + TBR
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        er, u5, tbr = row["eff_ratio"], row["up_5"], row["tbr"]
        if pd.isna(er) or pd.isna(u5) or pd.isna(tbr): continue
        if er < 0.6 and u5 > 3 and tbr > 0.52:
            s[i] = -1
        elif er < 0.6 and u5 < 2 and tbr < 0.48:
            s[i] = 1
    sigs["5b_效率衰竭+TBR"] = s

    # === 6. 高级别K线位置 ===
    for sfx in ["1h", "4h"]:
        hi_col = f"h_hi_{sfx}"
        lo_col = f"h_lo_{sfx}"
        if hi_col not in df.columns: continue
        s = np.zeros(n)
        for i in range(n):
            row = df.iloc[i]
            hi, lo, cl = row.get(hi_col, np.nan), row.get(lo_col, np.nan), row["close"]
            u5 = row["up_5"]
            if pd.isna(hi) or pd.isna(lo) or pd.isna(u5) or hi == lo: continue
            pos = (cl - lo) / (hi - lo)  # 0=底部, 1=顶部
            if pos > 0.8 and u5 > 3:  # 在高级别顶部+涨多了
                s[i] = -1
            elif pos < 0.2 and u5 < 2:  # 在底部+跌多了
                s[i] = 1
        sigs[f"6a_HTF位置反转_{sfx}"] = s

    # === 7. 跨品种TBR背离 ===
    if "tbr_cross_div" in df.columns:
        # 本品种TBR > 另一品种TBR → 本品种买方更强 → 但可能过热
        s = np.zeros(n)
        for i in range(n):
            row = df.iloc[i]
            div, u5 = row["tbr_cross_div"], row["up_5"]
            if pd.isna(div) or pd.isna(u5): continue
            if div > 0.02 and u5 > 3:  # 本品种买方过热
                s[i] = -1
            elif div < -0.02 and u5 < 2:  # 本品种卖方过度
                s[i] = 1
        sigs["7a_跨品种TBR背离"] = s

    # === 8. 复合创新: 衰竭信号集合 ===
    # 多个衰竭信号同时出现
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5 = row["up_5"]
        if pd.isna(u5): continue

        bear_count = 0
        bull_count = 0

        # 速度衰竭
        sp5, acc = row["speed_5"], row["accel"]
        if pd.notna(sp5) and pd.notna(acc):
            if sp5 > 0 and acc < -0.0005: bear_count += 1
            if sp5 < 0 and acc > 0.0005: bull_count += 1

        # TBR背离
        tbr_t = row["tbr_trend"]
        if pd.notna(tbr_t):
            if u5 > 2.5 and tbr_t < -0.005: bear_count += 1
            if u5 < 2.5 and tbr_t > 0.005: bull_count += 1

        # 效率下降
        er = row["eff_ratio"]
        if pd.notna(er) and er < 0.7:
            if u5 > 2.5: bear_count += 1
            if u5 < 2.5: bull_count += 1

        # 吸收异常
        absr, absr_ma = row["absorption"], row["absorption_ma"]
        if pd.notna(absr) and pd.notna(absr_ma) and absr > absr_ma * 1.2:
            if u5 > 2.5: bear_count += 1
            if u5 < 2.5: bull_count += 1

        # TBR绝对值
        tbr = row["tbr"]
        if pd.notna(tbr):
            if tbr > 0.53 and u5 > 2.5: bear_count += 1
            if tbr < 0.47 and u5 < 2.5: bull_count += 1

        # RSI
        r = row["rsi"]
        if pd.notna(r):
            if r > 58 and u5 > 2.5: bear_count += 1
            if r < 42 and u5 < 2.5: bull_count += 1

        if bear_count >= 3: s[i] = -1
        elif bull_count >= 3: s[i] = 1
    sigs["8a_衰竭集合>=3"] = s

    # 8b: >=4
    s2 = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5 = row["up_5"]
        if pd.isna(u5): continue
        bc = bc2 = 0
        sp5, acc = row["speed_5"], row["accel"]
        if pd.notna(sp5) and pd.notna(acc):
            if sp5 > 0 and acc < -0.0005: bc += 1
            if sp5 < 0 and acc > 0.0005: bc2 += 1
        tbr_t = row["tbr_trend"]
        if pd.notna(tbr_t):
            if u5 > 2.5 and tbr_t < -0.005: bc += 1
            if u5 < 2.5 and tbr_t > 0.005: bc2 += 1
        er = row["eff_ratio"]
        if pd.notna(er) and er < 0.7:
            if u5 > 2.5: bc += 1
            if u5 < 2.5: bc2 += 1
        absr, absr_ma = row["absorption"], row["absorption_ma"]
        if pd.notna(absr) and pd.notna(absr_ma) and absr > absr_ma * 1.2:
            if u5 > 2.5: bc += 1
            if u5 < 2.5: bc2 += 1
        tbr = row["tbr"]
        if pd.notna(tbr):
            if tbr > 0.53 and u5 > 2.5: bc += 1
            if tbr < 0.47 and u5 < 2.5: bc2 += 1
        r = row["rsi"]
        if pd.notna(r):
            if r > 58 and u5 > 2.5: bc += 1
            if r < 42 and u5 < 2.5: bc2 += 1
        if bc >= 4: s2[i] = -1
        elif bc2 >= 4: s2[i] = 1
    sigs["8b_衰竭集合>=4"] = s2

    # === 9. 衰竭 + 高级别顺势 ===
    for sfx in ["1h", "4h"]:
        tcol = f"h_trend_{sfx}"
        if tcol not in df.columns: continue
        s = np.zeros(n)
        for i in range(n):
            row = df.iloc[i]
            u5, ht = row["up_5"], row.get(tcol, 0)
            if pd.isna(u5) or pd.isna(ht): continue
            bc = bc2 = 0
            sp5, acc = row["speed_5"], row["accel"]
            if pd.notna(sp5) and pd.notna(acc):
                if sp5 > 0 and acc < -0.0005: bc += 1
                if sp5 < 0 and acc > 0.0005: bc2 += 1
            tbr_t = row["tbr_trend"]
            if pd.notna(tbr_t):
                if u5 > 2.5 and tbr_t < -0.005: bc += 1
                if u5 < 2.5 and tbr_t > 0.005: bc2 += 1
            tbr = row["tbr"]
            if pd.notna(tbr):
                if tbr > 0.52 and u5 > 2.5: bc += 1
                if tbr < 0.48 and u5 < 2.5: bc2 += 1
            r = row["rsi"]
            if pd.notna(r):
                if r > 55 and u5 > 2.5: bc += 1
                if r < 45 and u5 < 2.5: bc2 += 1

            if bc >= 2 and ht <= 0:  # 衰竭+大势看跌
                s[i] = -1
            elif bc2 >= 2 and ht >= 0:
                s[i] = 1
        sigs[f"9a_衰竭+顺势_{sfx}"] = s

    # === 10. 前一根吸收K线后反转 ===
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        pa, pvr, u5 = row["prev_absorption"], row["prev_vol_ratio"], row["up_5"]
        pdir = row["prev_dir"]
        if pd.isna(pa) or pd.isna(pvr) or pd.isna(u5) or pd.isna(pdir): continue
        # 前一根大量小实体
        if pvr > 1.3 and pa > 5:
            s[i] = -pdir if pdir != 0 else 0
    sigs["10a_吸收K线反转"] = s

    # 10b: + 方向过滤
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        pa, pvr, u5, pdir = row["prev_absorption"], row["prev_vol_ratio"], row["up_5"], row["prev_dir"]
        if pd.isna(pa) or pd.isna(pvr) or pd.isna(u5) or pd.isna(pdir): continue
        if pvr > 1.3 and pa > 5:
            if u5 > 3 and pdir > 0: s[i] = -1  # 涨势顶部吸收→跌
            elif u5 < 2 and pdir < 0: s[i] = 1
    sigs["10b_吸收K线+趋势"] = s

    return sigs


# ==================== 回测 ====================

def backtest(df, signals, ml=2, cd=1):
    cl = 0; cool = 0; w = 0; l = 0
    cum = 0.0; pk = 0.0; mdd = 0.0
    daily = defaultdict(lambda: {"w":0,"l":0,"b":0,"p":0.0})
    for i in range(1, len(df)):
        sig = signals[i-1]
        if cool > 0: cool -= 1; continue
        if sig == 0: continue
        act = df.iloc[i]["dir"]
        if act == 0: continue
        d = df.iloc[i]["date"]
        daily[d]["b"] += 1
        if sig == act:
            cum += 1; w += 1; cl = 0
            daily[d]["w"] += 1; daily[d]["p"] += 1
        else:
            cum -= 1; l += 1; cl += 1
            daily[d]["l"] += 1; daily[d]["p"] -= 1
        if cum > pk: pk = cum
        dd = pk - cum
        if dd > mdd: mdd = dd
        if cl >= ml: cool = cd; cl = 0
    tot = w + l
    dates = sorted(daily.keys())
    dp = [daily[d]["p"] for d in dates]
    db = [daily[d]["b"] for d in dates]
    return {
        "bets": tot, "w": w, "l": l,
        "wr": w/tot if tot > 0 else 0,
        "pnl": cum, "mdd": mdd,
        "days": len(dates),
        "avg_db": np.mean(db) if db else 0,
        "avg_dp": np.mean(dp) if dp else 0,
        "pd_pct": sum(1 for p in dp if p > 0)/len(dp) if dp else 0,
        "sharpe": np.mean(dp)/np.std(dp) if dp and np.std(dp) > 0 else 0,
        "daily": dict(daily),
    }


def run(sym, other_sym):
    print(f"\n{'#'*80}")
    print(f"# {sym}")
    print(f"{'#'*80}")

    df = prepare(fetch_5m(sym), fetch_5m(other_sym))
    df = merge_htf(df, fetch_htf(sym, "1h"), "1h")
    df = merge_htf(df, fetch_htf(sym, "4h"), "4h")
    df = df.iloc[60:].reset_index(drop=True)

    tr = df[df["time"] < TRAIN_END].reset_index(drop=True)
    te = df[df["time"] >= TRAIN_END].reset_index(drop=True)
    print(f"训练: {tr['date'].min()}~{tr['date'].max()} ({len(tr)})")
    print(f"测试: {te['date'].min()}~{te['date'].max()} ({len(te)})")

    sig_tr = make_signals(tr)
    sig_te = make_signals(te)

    res = []
    for name in sig_tr:
        rt = backtest(tr, sig_tr[name])
        re = backtest(te, sig_te[name])
        res.append({
            "name": name,
            "tr_wr": rt["wr"], "tr_pnl": rt["pnl"], "tr_db": rt["avg_db"],
            "te_wr": re["wr"], "te_pnl": re["pnl"], "te_mdd": re["mdd"],
            "te_db": re["avg_db"], "te_dp": re["avg_dp"],
            "te_pd": re["pd_pct"], "te_sharpe": re["sharpe"],
            "te_bets": re["bets"],
        })

    for r in res:
        r["score"] = r["te_dp"] * r["te_sharpe"] if r["te_dp"] > 0 else r["te_dp"]
    res.sort(key=lambda x: x["score"], reverse=True)

    print(f"\n{'策略':<26} │ {'训WR':>5} {'训PnL':>7} │ "
          f"{'测WR':>5} {'测PnL':>7} {'回撤':>4} │ "
          f"{'日注':>5} {'日均$':>6} {'盈日':>4} {'Sharpe':>6}")
    print("─" * 100)

    for r in res:
        if r["te_bets"] < 50: continue
        mk = ""
        if r["te_dp"] > 0 and r["te_sharpe"] > 0.3 and r["te_wr"] > 0.53:
            mk = " ★★"
        elif r["te_dp"] > 0 and r["te_sharpe"] > 0.15:
            mk = " ★"
        elif r["te_dp"] > 0:
            mk = " +"
        print(f"{r['name']:<26} │ {r['tr_wr']:>4.1%} {r['tr_pnl']:>+7.0f} │ "
              f"{r['te_wr']:>4.1%} {r['te_pnl']:>+7.0f} {r['te_mdd']:>4.0f} │ "
              f"{r['te_db']:>5.1f} {r['te_dp']:>+6.2f} {r['te_pd']:>3.0%} "
              f"{r['te_sharpe']:>6.3f}{mk}")

    # 月度分解 top5
    top = [r for r in res if r["te_bets"] >= 50 and r["te_dp"] > 0][:5]
    if top:
        print(f"\n{'='*70}")
        print("Top策略月度分解")
        print(f"{'='*70}")
        te["month"] = te["time"].dt.to_period("M")
        months = sorted(te["month"].unique())
        for r in top:
            nm = r["name"]
            sig = sig_te[nm]
            print(f"\n--- {nm} (WR={r['te_wr']:.1%} 日均注={r['te_db']:.0f} 日均$={r['te_dp']:+.2f} Sharpe={r['te_sharpe']:.3f}) ---")
            print(f"  {'月':>8} {'注':>5} {'WR':>6} {'PnL':>6} {'日均':>6}")
            for m in months:
                mask = (te["month"]==m).values
                dm = te[mask].reset_index(drop=True)
                sm = sig[mask]
                if len(dm) < 20: continue
                rm = backtest(dm, sm)
                bar = "█"*max(0,int(rm["pnl"]/15)) if rm["pnl"]>0 else "▒"*max(0,int(-rm["pnl"]/15))
                print(f"  {str(m):>8} {rm['bets']:>5} {rm['wr']:>5.1%} "
                      f"{rm['pnl']:>+6.0f} {rm['avg_dp']:>+6.2f}  {bar}")


def main():
    run("BTCUSDT", "ETHUSDT")
    run("ETHUSDT", "BTCUSDT")

if __name__ == "__main__":
    main()

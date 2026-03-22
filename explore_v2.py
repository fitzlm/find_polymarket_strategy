"""
策略探索V2 — 目标：更高日均盈利 + 更低风险
=============================================
训练: 2025-03-21 ~ 2025-11-21 (8个月)
测试: 2025-11-21 ~ 2026-03-21 (4个月)

新思路:
1. 精选入场: 多条件叠加，少做但做对
2. 跨品种领先/滞后 (BTC先动→ETH跟随?)
3. 微观结构: 成交笔数异常、量价背离
4. 自适应: 根据近期表现动态调整
5. 不同停手/冷却参数优化
6. 组合策略: 多策略信号叠加投票
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

TRAIN_END = "2025-11-21"


def get_conn():
    return psycopg2.connect(
        dbname="trading_bot", user="fitztalbot",
        password="fitz-1992", host="localhost",
    )

def fetch_5m(symbol):
    conn = get_conn()
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume,
               taker_buy_base_volume, num_trades
        FROM klines WHERE symbol='{symbol}' AND interval='5m'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df

def fetch_htf(symbol, interval):
    conn = get_conn()
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume, taker_buy_base_volume
        FROM klines WHERE symbol='{symbol}' AND interval='{interval}'
        AND time >= '2025-01-01' ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df

def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()

def rsi(s, p=14):
    d = s.diff()
    g = d.where(d > 0, 0.0)
    l = (-d).where(d < 0, 0.0)
    ag = g.ewm(com=p-1, min_periods=p).mean()
    al = l.ewm(com=p-1, min_periods=p).mean()
    return 100 - (100 / (1 + ag / al))


def prepare(df, other_df=None):
    df = df.copy()
    df["dir"] = np.sign(df["close"] - df["open"])
    df["chg"] = (df["close"] - df["open"]) / df["open"]
    df["body"] = abs(df["close"] - df["open"])
    df["range"] = df["high"] - df["low"]
    df["body_ratio"] = df["body"] / df["range"].replace(0, np.nan)
    df["upper_wick"] = df["high"] - df[["open","close"]].max(axis=1)
    df["lower_wick"] = df[["open","close"]].min(axis=1) - df["low"]

    # TBR
    df["tbr"] = df["taker_buy_base_volume"] / df["volume"].replace(0, np.nan)
    df["tbr_ma5"] = df["tbr"].rolling(5).mean()
    df["tbr_ma20"] = df["tbr"].rolling(20).mean()

    # 成交笔数
    df["trades_ma10"] = df["num_trades"].rolling(10).mean()
    df["trades_ratio"] = df["num_trades"] / df["trades_ma10"].replace(0, np.nan)

    # 量
    df["vol_ma10"] = df["volume"].rolling(10).mean()
    df["vol_ma30"] = df["volume"].rolling(30).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma10"].replace(0, np.nan)

    # 动量/涨跌统计
    for n in [3, 5, 7, 12]:
        df[f"up_{n}"] = df["dir"].rolling(n).apply(lambda x: (x > 0).sum())

    # EMA
    df["ema5"] = ema(df["close"], 5)
    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)

    # RSI
    df["rsi"] = rsi(df["close"], 14)

    # 波动率
    df["vol_20"] = df["chg"].rolling(20).std()
    df["vol_q"] = df["vol_20"].rolling(500, min_periods=100).rank(pct=True)

    # 连续涨跌
    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.iloc[i]["dir"] == df.iloc[i-1]["dir"] and df.iloc[i]["dir"] != 0:
            streak[i] = streak[i-1] + df.iloc[i]["dir"]
        else:
            streak[i] = df.iloc[i]["dir"]
    df["streak"] = streak

    # 前K线特征
    df["prev_dir"] = df["dir"].shift(1)
    df["prev_body_ratio"] = df["body_ratio"].shift(1)
    df["prev_tbr"] = df["tbr"].shift(1)
    df["prev_chg"] = df["chg"].shift(1)
    df["prev_vol_ratio"] = df["vol_ratio"].shift(1)

    # 近期胜率 (如果我们用反转, 过去20根反转成功率)
    rev_correct = (df["dir"] != df["dir"].shift(1)).astype(float)
    df["rev_rate_20"] = rev_correct.rolling(20).mean()
    df["rev_rate_50"] = rev_correct.rolling(50).mean()

    # 量价背离: 价格新高但量萎缩
    df["price_hi_5"] = df["close"].rolling(5).max()
    df["vol_at_hi"] = np.where(df["close"] == df["price_hi_5"], df["vol_ratio"], np.nan)
    df["price_lo_5"] = df["close"].rolling(5).min()

    # 跨品种
    if other_df is not None:
        other_df = other_df.copy()
        other_df["dir"] = np.sign(other_df["close"] - other_df["open"])
        oth = other_df[["time", "close", "dir", "taker_buy_base_volume", "volume"]].copy()
        oth.columns = ["time", "x_close", "x_dir", "x_tbv", "x_vol"]
        oth["x_tbr"] = oth["x_tbv"] / oth["x_vol"].replace(0, np.nan)
        oth["x_chg"] = oth["x_close"].pct_change()
        df = pd.merge_asof(df.sort_values("time"), oth.sort_values("time"),
                           on="time", direction="backward")
        # 前一根另一品种的方向
        df["x_prev_dir"] = df["x_dir"].shift(1)
        df["x_prev_chg"] = df["x_chg"].shift(1)

    df["hour"] = df["time"].dt.hour
    df["date"] = df["time"].dt.date
    return df


def merge_htf(df, df_h, sfx):
    dh = df_h.copy()
    dh[f"h_dir_{sfx}"] = np.sign(dh["close"] - dh["open"])
    dh[f"h_ema5_{sfx}"] = ema(dh["close"], 5)
    dh[f"h_ema20_{sfx}"] = ema(dh["close"], 20)
    dh[f"h_trend_{sfx}"] = np.sign(dh[f"h_ema5_{sfx}"] - dh[f"h_ema20_{sfx}"])
    dh[f"h_tbr_{sfx}"] = dh["taker_buy_base_volume"] / dh["volume"].replace(0, np.nan)
    dh[f"h_rsi_{sfx}"] = rsi(dh["close"], 14)
    cols = ["time"] + [c for c in dh.columns if c.startswith("h_")]
    return pd.merge_asof(df.sort_values("time"), dh[cols].sort_values("time"),
                         on="time", direction="backward")


# ===================== 信号 =====================

def make_signals(df):
    n = len(df)
    sigs = {}

    # === 基线: 上轮最佳 ===
    sigs["基线_反转5"] = np.where(df["up_5"] > 2.5, -1, 1)

    # === 1. 反转 + 精选过滤 ===

    # 1a: 反转 + TBR确认 (多数涨但主动买比例已回落→买跌)
    s = np.zeros(n)
    for i in range(n):
        u5, tbr, tbr_ma = df.iloc[i]["up_5"], df.iloc[i]["tbr"], df.iloc[i]["tbr_ma20"]
        if pd.isna(u5) or pd.isna(tbr) or pd.isna(tbr_ma): continue
        if u5 > 3 and tbr < tbr_ma:  # 涨多了 + 买方力量减弱
            s[i] = -1
        elif u5 < 2 and tbr > tbr_ma:  # 跌多了 + 买方力量回升
            s[i] = 1
    sigs["1a_反转+TBR衰减"] = s

    # 1b: 反转 + 高成交笔数 (恐慌/贪婪时反转)
    s = np.zeros(n)
    for i in range(n):
        u5, tr = df.iloc[i]["up_5"], df.iloc[i]["trades_ratio"]
        if pd.isna(u5) or pd.isna(tr): continue
        if u5 > 3 and tr > 1.3:
            s[i] = -1
        elif u5 < 2 and tr > 1.3:
            s[i] = 1
    sigs["1b_反转+高笔数"] = s

    # 1c: 反转 + 长上/下影线确认
    s = np.zeros(n)
    for i in range(n):
        u5 = df.iloc[i]["up_5"]
        rng = df.iloc[i]["range"]
        uw = df.iloc[i]["upper_wick"]
        lw = df.iloc[i]["lower_wick"]
        if pd.isna(u5) or pd.isna(rng) or rng == 0: continue
        if u5 > 3 and uw / rng > 0.4:  # 涨多+长上影→卖压→买跌
            s[i] = -1
        elif u5 < 2 and lw / rng > 0.4:  # 跌多+长下影→支撑→买涨
            s[i] = 1
    sigs["1c_反转+影线确认"] = s

    # 1d: 强反转: 反转5 + TBR极端
    s = np.zeros(n)
    for i in range(n):
        u5, tbr = df.iloc[i]["up_5"], df.iloc[i]["tbr"]
        if pd.isna(u5) or pd.isna(tbr): continue
        if u5 >= 4 and tbr > 0.55:  # 涨很多 + 买盘还在追 → 过热→跌
            s[i] = -1
        elif u5 <= 1 and tbr < 0.45:  # 跌很多 + 卖盘还在砸 → 过度→涨
            s[i] = 1
    sigs["1d_强反转_极端TBR"] = s

    # 1e: 反转 + 量缩 (涨了很多但量在萎缩→动力衰竭)
    s = np.zeros(n)
    for i in range(n):
        u7, vr = df.iloc[i]["up_7"], df.iloc[i]["vol_ratio"]
        if pd.isna(u7) or pd.isna(vr): continue
        if u7 > 4 and vr < 0.8:
            s[i] = -1
        elif u7 < 3 and vr < 0.8:
            s[i] = 1
    sigs["1e_反转+量缩"] = s

    # === 2. 跨品种 ===
    if "x_prev_dir" in df.columns:
        # 2a: 另一品种先跌→本品种跟跌 (领先滞后)
        sigs["2a_跨品种跟随"] = df["x_prev_dir"].fillna(0).values

        # 2b: 另一品种先跌→本品种反弹 (配对反转)
        sigs["2b_跨品种反转"] = -df["x_prev_dir"].fillna(0).values

        # 2c: 跨品种+反转5结合
        s = np.zeros(n)
        for i in range(n):
            u5 = df.iloc[i]["up_5"]
            xd = df.iloc[i].get("x_prev_dir", 0)
            if pd.isna(u5) or pd.isna(xd): continue
            rev = -1 if u5 > 2.5 else 1
            if rev == xd:  # 反转方向与跨品种一致
                s[i] = rev
        sigs["2c_跨品种+反转一致"] = s

    # === 3. 微结构 ===
    # 3a: 大实体K线后反转
    s = np.zeros(n)
    for i in range(n):
        pbr = df.iloc[i]["prev_body_ratio"]
        pdir = df.iloc[i]["prev_dir"]
        pvr = df.iloc[i]["prev_vol_ratio"]
        if pd.isna(pbr) or pd.isna(pdir) or pd.isna(pvr): continue
        if pbr > 0.7 and pvr > 1.2 and pdir != 0:
            s[i] = -pdir  # 反转
    sigs["3a_大实体后反转"] = s

    # 3b: 大实体K线后跟随
    s = np.zeros(n)
    for i in range(n):
        pbr = df.iloc[i]["prev_body_ratio"]
        pdir = df.iloc[i]["prev_dir"]
        pvr = df.iloc[i]["prev_vol_ratio"]
        if pd.isna(pbr) or pd.isna(pdir) or pd.isna(pvr): continue
        if pbr > 0.7 and pvr > 1.2 and pdir != 0:
            s[i] = pdir  # 跟随
    sigs["3b_大实体后跟随"] = s

    # 3c: 十字星后跟随前趋势方向
    s = np.zeros(n)
    for i in range(n):
        pbr = df.iloc[i]["prev_body_ratio"]
        u5 = df.iloc[i]["up_5"]
        if pd.isna(pbr) or pd.isna(u5): continue
        if pbr < 0.2:  # 十字星
            s[i] = 1 if u5 > 2.5 else -1
    sigs["3c_十字星后顺势"] = s

    # 3d: 十字星后反转
    s = np.zeros(n)
    for i in range(n):
        pbr = df.iloc[i]["prev_body_ratio"]
        u5 = df.iloc[i]["up_5"]
        if pd.isna(pbr) or pd.isna(u5): continue
        if pbr < 0.2:
            s[i] = -1 if u5 > 2.5 else 1
    sigs["3d_十字星后反转"] = s

    # === 4. 自适应: 近期反转成功率高→用反转, 否则不做 ===
    s = np.zeros(n)
    for i in range(n):
        rr = df.iloc[i]["rev_rate_50"]
        u5 = df.iloc[i]["up_5"]
        if pd.isna(rr) or pd.isna(u5): continue
        if rr > 0.55:  # 近期反转成功率高
            s[i] = -1 if u5 > 2.5 else 1
    sigs["4a_自适应反转"] = s

    # 4b: 自适应 + TBR
    s = np.zeros(n)
    for i in range(n):
        rr = df.iloc[i]["rev_rate_50"]
        u5, tbr = df.iloc[i]["up_5"], df.iloc[i]["tbr"]
        if pd.isna(rr) or pd.isna(u5) or pd.isna(tbr): continue
        if rr > 0.55:
            rev = -1 if u5 > 2.5 else 1
            tbr_confirm = (rev == -1 and tbr > 0.52) or (rev == 1 and tbr < 0.48)
            if tbr_confirm:
                s[i] = rev
    sigs["4b_自适应+TBR反确认"] = s

    # === 5. RSI极端 + 反转 ===
    s = np.zeros(n)
    for i in range(n):
        r = df.iloc[i]["rsi"]
        if pd.isna(r): continue
        if r > 70:
            s[i] = -1
        elif r < 30:
            s[i] = 1
    sigs["5a_RSI极端反转"] = s

    # 5b: RSI + TBR
    s = np.zeros(n)
    for i in range(n):
        r, tbr = df.iloc[i]["rsi"], df.iloc[i]["tbr"]
        if pd.isna(r) or pd.isna(tbr): continue
        if r > 65 and tbr > 0.53:  # 超买+主动买多→过热
            s[i] = -1
        elif r < 35 and tbr < 0.47:  # 超卖+主动卖多→恐慌
            s[i] = 1
    sigs["5b_RSI+TBR反转"] = s

    # === 6. 高级别趋势反向 + 5m反转 ===
    for sfx in ["1h", "4h"]:
        col = f"h_trend_{sfx}"
        if col not in df.columns: continue
        s = np.zeros(n)
        for i in range(n):
            ht = df.iloc[i].get(col, 0)
            u5 = df.iloc[i]["up_5"]
            if pd.isna(ht) or pd.isna(u5): continue
            rev = -1 if u5 > 2.5 else 1
            # 5m反转方向与高级别趋势一致 (回调后顺大势)
            if rev == ht:
                s[i] = rev
        sigs[f"6a_回调顺势_{sfx}"] = s

        # 6b: 高级别趋势 + TBR确认
        s = np.zeros(n)
        for i in range(n):
            ht = df.iloc[i].get(col, 0)
            u5, tbr = df.iloc[i]["up_5"], df.iloc[i]["tbr"]
            if pd.isna(ht) or pd.isna(u5) or pd.isna(tbr): continue
            rev = -1 if u5 > 2.5 else 1
            if rev == ht:
                tbr_ok = (rev == 1 and tbr < 0.48) or (rev == -1 and tbr > 0.52)
                if tbr_ok:
                    s[i] = rev
        sigs[f"6b_回调顺势+TBR_{sfx}"] = s

    # === 7. 多因子严格过滤 ===
    # 7a: 反转5 + TBR + 高笔数 + 影线 (至少3个条件满足)
    s = np.zeros(n)
    for i in range(n):
        u5, tbr, tr = df.iloc[i]["up_5"], df.iloc[i]["tbr"], df.iloc[i]["trades_ratio"]
        rng, uw, lw = df.iloc[i]["range"], df.iloc[i]["upper_wick"], df.iloc[i]["lower_wick"]
        tbr_ma = df.iloc[i]["tbr_ma20"]
        if pd.isna(u5) or pd.isna(tbr) or pd.isna(tr) or pd.isna(rng) or rng == 0 or pd.isna(tbr_ma):
            continue
        # 看跌条件
        bear_score = 0
        if u5 > 3: bear_score += 1
        if tbr < tbr_ma: bear_score += 1
        if tr > 1.2: bear_score += 1
        if uw / rng > 0.3: bear_score += 1
        if bear_score >= 3:
            s[i] = -1
            continue
        # 看涨条件
        bull_score = 0
        if u5 < 2: bull_score += 1
        if tbr > tbr_ma: bull_score += 1
        if tr > 1.2: bull_score += 1
        if lw / rng > 0.3: bull_score += 1
        if bull_score >= 3:
            s[i] = 1
    sigs["7a_多因子精选"] = s

    # 7b: 更严格 (至少4个)
    s2 = np.zeros(n)
    for i in range(n):
        u5, tbr, tr = df.iloc[i]["up_5"], df.iloc[i]["tbr"], df.iloc[i]["trades_ratio"]
        rng, uw, lw = df.iloc[i]["range"], df.iloc[i]["upper_wick"], df.iloc[i]["lower_wick"]
        tbr_ma = df.iloc[i]["tbr_ma20"]
        vr = df.iloc[i]["vol_ratio"]
        if pd.isna(u5) or pd.isna(tbr) or pd.isna(tr) or pd.isna(rng) or rng == 0 or pd.isna(tbr_ma) or pd.isna(vr):
            continue
        bear = 0
        if u5 > 3: bear += 1
        if tbr < tbr_ma: bear += 1
        if tr > 1.2: bear += 1
        if uw / rng > 0.3: bear += 1
        if vr > 1.0: bear += 1
        if bear >= 4:
            s2[i] = -1
            continue
        bull = 0
        if u5 < 2: bull += 1
        if tbr > tbr_ma: bull += 1
        if tr > 1.2: bull += 1
        if lw / rng > 0.3: bull += 1
        if vr > 1.0: bull += 1
        if bull >= 4:
            s2[i] = 1
    sigs["7b_多因子严格"] = s2

    # === 8. 波动率分级 ===
    # 8a: 低波动用反转, 高波动也用反转但更极端
    s = np.zeros(n)
    for i in range(n):
        vq, u5 = df.iloc[i]["vol_q"], df.iloc[i]["up_5"]
        if pd.isna(vq) or pd.isna(u5): continue
        if vq < 0.3:  # 低波动
            if u5 > 3: s[i] = -1
            elif u5 < 2: s[i] = 1
        elif vq > 0.7:  # 高波动
            if u5 > 4: s[i] = -1
            elif u5 < 1: s[i] = 1
    sigs["8a_波动率分级反转"] = s

    return sigs


# ===================== 回测 =====================

def backtest(df, signals, max_loss=1, cooldown=1):
    cl = 0; cool = 0; w = 0; l = 0
    cum = 0.0; pk = 0.0; mdd = 0.0
    daily = defaultdict(lambda: {"w": 0, "l": 0, "b": 0, "p": 0.0})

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
        if cl >= max_loss:
            cool = cooldown; cl = 0

    tot = w + l
    dates = sorted(daily.keys())
    dp = [daily[d]["p"] for d in dates]
    db = [daily[d]["b"] for d in dates]
    pd_pct = sum(1 for p in dp if p > 0) / len(dp) if dp else 0
    return {
        "bets": tot, "w": w, "l": l,
        "wr": w/tot if tot > 0 else 0,
        "pnl": cum, "mdd": mdd,
        "days": len(dates),
        "avg_db": np.mean(db) if db else 0,
        "avg_dp": np.mean(dp) if dp else 0,
        "pd_pct": pd_pct,
        "sharpe": np.mean(dp)/np.std(dp) if dp and np.std(dp) > 0 else 0,
        "daily": dict(daily),
    }


# ===================== 主程序 =====================

def run(symbol, other_symbol):
    print(f"\n{'#'*80}")
    print(f"# {symbol} (跨品种参考: {other_symbol})")
    print(f"{'#'*80}")

    df_5m = fetch_5m(symbol)
    df_other = fetch_5m(other_symbol)
    df_1h = fetch_htf(symbol, "1h")
    df_4h = fetch_htf(symbol, "4h")

    df = prepare(df_5m, df_other)
    df = merge_htf(df, df_1h, "1h")
    df = merge_htf(df, df_4h, "4h")
    df = df.iloc[60:].reset_index(drop=True)

    tr = df[df["time"] < TRAIN_END].reset_index(drop=True)
    te = df[df["time"] >= TRAIN_END].reset_index(drop=True)
    print(f"训练: {tr['date'].min()} ~ {tr['date'].max()} ({len(tr)}条)")
    print(f"测试: {te['date'].min()} ~ {te['date'].max()} ({len(te)}条)")

    sigs_tr = make_signals(tr)
    sigs_te = make_signals(te)

    # 测试不同停手参数
    configs = [(1, 1), (1, 2), (2, 1)]

    results = []
    for name in sigs_tr:
        for ml, cd in configs:
            rtr = backtest(tr, sigs_tr[name], ml, cd)
            rte = backtest(te, sigs_te[name], ml, cd)
            results.append({
                "name": name, "ml": ml, "cd": cd,
                "tr_wr": rtr["wr"], "tr_pnl": rtr["pnl"],
                "te_wr": rte["wr"], "te_pnl": rte["pnl"], "te_mdd": rte["mdd"],
                "te_db": rte["avg_db"], "te_dp": rte["avg_dp"],
                "te_pd": rte["pd_pct"], "te_sharpe": rte["sharpe"],
                "te_bets": rte["bets"],
            })

    # 按综合评分排序: sharpe * 日均盈利 (风险调整后收益)
    for r in results:
        r["score"] = r["te_sharpe"] * max(r["te_dp"], 0)

    results.sort(key=lambda x: x["score"], reverse=True)

    print(f"\n{'策略':<24} {'停冷':>4} │ {'训练WR':>6} {'训练PnL':>7} │ "
          f"{'测试WR':>6} {'测试PnL':>7} {'回撤':>5} │ "
          f"{'日均注':>5} {'日均$':>6} {'盈日%':>5} {'Sharpe':>6}")
    print("─" * 110)

    seen = set()
    for r in results:
        # 每个策略只显示最佳参数
        if r["name"] in seen:
            continue
        seen.add(r["name"])

        mark = ""
        if r["te_dp"] > 0 and r["te_wr"] > 0.51 and r["te_sharpe"] > 0.1:
            mark = " ★★" if r["te_sharpe"] > 0.15 else " ★"
        elif r["te_dp"] > 0:
            mark = " +"

        print(f"{r['name']:<24} {r['ml']},{r['cd']:>1} │ "
              f"{r['tr_wr']:>5.1%} {r['tr_pnl']:>+7.0f} │ "
              f"{r['te_wr']:>5.1%} {r['te_pnl']:>+7.0f} {r['te_mdd']:>5.0f} │ "
              f"{r['te_db']:>5.1f} {r['te_dp']:>+6.2f} {r['te_pd']:>4.0%} "
              f"{r['te_sharpe']:>6.3f}{mark}")

    # 盈利策略月度分解
    profitable = [r for r in results if r["te_dp"] > 1.0 and r["te_wr"] > 0.51 and r["name"] not in set()]
    # 重新收集盈利策略(取唯一)
    seen2 = set()
    top_strats = []
    for r in results:
        if r["name"] in seen2: continue
        seen2.add(r["name"])
        if r["te_dp"] > 0 and r["te_wr"] > 0.51:
            top_strats.append(r)

    if top_strats:
        print(f"\n{'='*70}")
        print(f"盈利策略月度分解")
        print(f"{'='*70}")
        te["month"] = te["time"].dt.to_period("M")
        months = sorted(te["month"].unique())

        for r in top_strats[:8]:
            name, ml, cd = r["name"], r["ml"], r["cd"]
            sig = sigs_te[name]
            print(f"\n--- {name} (停{ml}冷{cd}) ---")
            print(f"  {'月':>8} {'注':>5} {'WR':>6} {'PnL':>6} {'日均':>6}  图")
            print(f"  {'-'*50}")
            for m in months:
                mask = (te["month"] == m).values
                dm = te[mask].reset_index(drop=True)
                sm = sig[mask]
                if len(dm) < 20: continue
                rm = backtest(dm, sm, ml, cd)
                bar = "█" * max(0, int(rm["pnl"]/20)) if rm["pnl"] > 0 else "▒" * max(0, int(-rm["pnl"]/20))
                print(f"  {str(m):>8} {rm['bets']:>5} {rm['wr']:>5.1%} "
                      f"{rm['pnl']:>+6.0f} {rm['avg_dp']:>+6.2f}  {bar}")


def main():
    run("BTCUSDT", "ETHUSDT")
    run("ETHUSDT", "BTCUSDT")


if __name__ == "__main__":
    main()

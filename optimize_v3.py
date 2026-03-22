"""
V3优化 — 目标: 同时提高胜率和日均盈利
=========================================
思路:
1. 组合信号: 多个强策略投票, 提高置信度
2. 时段优化: 找出每个策略最佳交易时段
3. 放宽高胜率策略的过滤条件以增加交易量
4. 信号强度分级: 强信号多做, 弱信号少做
5. 跨品种协同: BTC+ETH信号一致时入场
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
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]

    df["tbr"] = df["taker_buy_base_volume"] / df["volume"].replace(0, np.nan)
    df["tbr_ma5"] = df["tbr"].rolling(5).mean()
    df["tbr_ma10"] = df["tbr"].rolling(10).mean()
    df["tbr_ma20"] = df["tbr"].rolling(20).mean()
    df["tbr_std"] = df["tbr"].rolling(20).std()

    df["trades_ma10"] = df["num_trades"].rolling(10).mean()
    df["trades_ratio"] = df["num_trades"] / df["trades_ma10"].replace(0, np.nan)

    df["vol_ma10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma10"].replace(0, np.nan)

    for n in [3, 5, 7, 12]:
        df[f"up_{n}"] = df["dir"].rolling(n).apply(lambda x: (x > 0).sum())

    df["ema5"] = ema(df["close"], 5)
    df["ema10"] = ema(df["close"], 10)
    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["rsi"] = rsi(df["close"], 14)
    df["rsi_6"] = rsi(df["close"], 6)

    df["vol_20"] = df["chg"].rolling(20).std()

    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.iloc[i]["dir"] == df.iloc[i-1]["dir"] and df.iloc[i]["dir"] != 0:
            streak[i] = streak[i-1] + df.iloc[i]["dir"]
        else:
            streak[i] = df.iloc[i]["dir"]
    df["streak"] = streak

    df["prev_dir"] = df["dir"].shift(1)
    df["prev_tbr"] = df["tbr"].shift(1)
    df["prev_chg"] = df["chg"].shift(1)
    df["prev_vol_ratio"] = df["vol_ratio"].shift(1)

    # 跨品种
    if other_df is not None:
        o = other_df.copy()
        o["x_dir"] = np.sign(o["close"] - o["open"])
        o["x_tbr"] = o["taker_buy_base_volume"] / o["volume"].replace(0, np.nan)
        o["x_chg"] = (o["close"] - o["open"]) / o["open"]
        o = o[["time", "x_dir", "x_tbr", "x_chg"]].copy()
        df = pd.merge_asof(df.sort_values("time"), o.sort_values("time"),
                           on="time", direction="backward")
        df["x_prev_dir"] = df["x_dir"].shift(1)

    df["hour"] = df["time"].dt.hour
    df["date"] = df["time"].dt.date
    return df


def merge_htf(df, dfh, sfx):
    dh = dfh.copy()
    dh[f"h_dir_{sfx}"] = np.sign(dh["close"] - dh["open"])
    dh[f"h_ema5_{sfx}"] = ema(dh["close"], 5)
    dh[f"h_ema20_{sfx}"] = ema(dh["close"], 20)
    dh[f"h_trend_{sfx}"] = np.sign(dh[f"h_ema5_{sfx}"] - dh[f"h_ema20_{sfx}"])
    dh[f"h_tbr_{sfx}"] = dh["taker_buy_base_volume"] / dh["volume"].replace(0, np.nan)
    dh[f"h_rsi_{sfx}"] = rsi(dh["close"], 14)
    cols = ["time"] + [c for c in dh.columns if c.startswith("h_")]
    return pd.merge_asof(df.sort_values("time"), dh[cols].sort_values("time"),
                         on="time", direction="backward")


# ==================== 子信号评分函数 ====================

def score_reversal(row):
    """反转信号强度 (-3~+3)"""
    u5 = row["up_5"]
    if pd.isna(u5): return 0
    if u5 >= 4: return -2   # 强看跌
    if u5 >= 3: return -1   # 弱看跌
    if u5 <= 1: return 2    # 强看涨
    if u5 <= 2: return 1    # 弱看涨
    return 0

def score_tbr(row):
    """TBR信号 (-2~+2): 主动买多→看跌(过热), 卖多→看涨(恐慌)"""
    tbr, ma = row["tbr"], row["tbr_ma20"]
    if pd.isna(tbr) or pd.isna(ma): return 0
    diff = tbr - ma
    if tbr > 0.58: return -2
    if tbr > 0.54: return -1
    if tbr < 0.42: return 2
    if tbr < 0.46: return 1
    # 相对均值偏离
    if diff > 0.03: return -1
    if diff < -0.03: return 1
    return 0

def score_rsi(row):
    """RSI信号 (-2~+2)"""
    r = row["rsi"]
    if pd.isna(r): return 0
    if r > 75: return -2
    if r > 65: return -1
    if r < 25: return 2
    if r < 35: return 1
    return 0

def score_htf_trend(row, sfx):
    """高级别趋势 (-1~+1)"""
    col = f"h_trend_{sfx}"
    if col not in row.index: return 0
    t = row[col]
    if pd.isna(t): return 0
    return int(t)

def score_htf_rsi(row, sfx):
    """高级别RSI方向 (-1~+1)"""
    col = f"h_rsi_{sfx}"
    if col not in row.index: return 0
    r = row[col]
    if pd.isna(r): return 0
    if r > 55: return 1
    if r < 45: return -1
    return 0

def score_cross_asset(row):
    """跨品种反转 (-1~+1)"""
    xd = row.get("x_prev_dir", 0)
    if pd.isna(xd): return 0
    return -int(xd)  # 反转

def score_wick(row):
    """影线信号 (-1~+1)"""
    rng = row["range"]
    if pd.isna(rng) or rng == 0: return 0
    uw = row["upper_wick"] / rng
    lw = row["lower_wick"] / rng
    if uw > 0.5: return -1  # 长上影看跌
    if lw > 0.5: return 1   # 长下影看涨
    return 0

def score_trades(row):
    """成交笔数异常 (-1~+1)"""
    tr = row["trades_ratio"]
    u5 = row["up_5"]
    if pd.isna(tr) or pd.isna(u5): return 0
    if tr > 1.3:
        return -1 if u5 > 3 else (1 if u5 < 2 else 0)
    return 0

def score_volume(row):
    """量价关系"""
    vr = row["vol_ratio"]
    u5 = row["up_5"]
    if pd.isna(vr) or pd.isna(u5): return 0
    if vr < 0.7:  # 缩量 → 反转信号
        return -1 if u5 > 3 else (1 if u5 < 2 else 0)
    return 0


# ==================== 组合信号策略 ====================

def make_signals(df):
    n = len(df)
    sigs = {}

    # --- 上轮最佳作为基线 ---
    sigs["V2_基线_反转5"] = np.where(df["up_5"] > 2.5, -1, 1)

    # === A. 评分系统: 多因子打分 ===

    # 计算每行的综合评分
    scores = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        s = 0
        s += score_reversal(row) * 2      # 权重2 (核心信号)
        s += score_tbr(row) * 1.5          # 权重1.5
        s += score_rsi(row) * 1            # 权重1
        s += score_htf_trend(row, "1h") * 1.5  # 权重1.5
        s += score_wick(row) * 0.5
        s += score_trades(row) * 0.5
        s += score_volume(row) * 0.5
        s += score_cross_asset(row) * 0.5
        scores[i] = s

    # A1: 任意正负信号
    sigs["A1_评分_任意"] = np.where(scores > 0, 1, np.where(scores < 0, -1, 0))

    # A2~A6: 不同阈值
    for thresh in [1, 2, 3, 4, 5, 6, 7, 8]:
        s = np.zeros(n)
        s[scores >= thresh] = 1
        s[scores <= -thresh] = -1
        sigs[f"A_评分>={thresh}"] = s

    # === B. 带高级别趋势的评分 ===
    # 只在评分方向与1h趋势一致时入场
    for thresh in [1, 2, 3, 4, 5]:
        s = np.zeros(n)
        for i in range(n):
            ht = df.iloc[i].get("h_trend_1h", 0)
            if pd.isna(ht): continue
            if scores[i] >= thresh and ht < 0:   # 看跌信号+1h下跌趋势
                continue  # 跳过 (不做与大趋势相反的)
            if scores[i] <= -thresh and ht > 0:
                continue
            if scores[i] >= thresh:
                s[i] = 1
            elif scores[i] <= -thresh:
                s[i] = -1
        sigs[f"B_评分>={thresh}_顺1h"] = s

    # === C. 回调入场优化 ===
    # 5m出现反转信号(回调), 但方向与高级别趋势一致→入场
    # 加不同程度的额外确认

    # C1: 回调顺势 + RSI确认
    for sfx in ["1h", "4h"]:
        col = f"h_trend_{sfx}"
        if col not in df.columns: continue
        s = np.zeros(n)
        for i in range(n):
            row = df.iloc[i]
            ht = row.get(col, 0)
            u5, r = row["up_5"], row["rsi"]
            if pd.isna(ht) or pd.isna(u5) or pd.isna(r): continue
            rev = -1 if u5 > 2.5 else 1
            if rev != ht: continue
            # RSI不极端 (避免趋势已尽头)
            if rev == 1 and 30 < r < 60:
                s[i] = 1
            elif rev == -1 and 40 < r < 70:
                s[i] = -1
        sigs[f"C1_回调+RSI过滤_{sfx}"] = s

    # C2: 回调顺势 + TBR + RSI 三重确认
    for sfx in ["1h", "4h"]:
        col = f"h_trend_{sfx}"
        if col not in df.columns: continue
        s = np.zeros(n)
        for i in range(n):
            row = df.iloc[i]
            ht = row.get(col, 0)
            u5, r, tbr, tbr_ma = row["up_5"], row["rsi"], row["tbr"], row["tbr_ma20"]
            if pd.isna(ht) or pd.isna(u5) or pd.isna(r) or pd.isna(tbr) or pd.isna(tbr_ma):
                continue
            rev = -1 if u5 > 2.5 else 1
            if rev != ht: continue
            rsi_ok = (rev == 1 and r < 55) or (rev == -1 and r > 45)
            tbr_ok = (rev == -1 and tbr > tbr_ma) or (rev == 1 and tbr < tbr_ma)
            if rsi_ok and tbr_ok:
                s[i] = rev
        sigs[f"C2_回调三重确认_{sfx}"] = s

    # === D. RSI+TBR优化 (V2中最高WR策略) ===

    # D1: 放宽RSI阈值增加交易量
    for rsi_hi, rsi_lo, tbr_hi, tbr_lo in [
        (65, 35, 0.53, 0.47),
        (60, 40, 0.52, 0.48),
        (62, 38, 0.53, 0.47),
        (65, 35, 0.52, 0.48),
        (60, 40, 0.53, 0.47),
        (58, 42, 0.52, 0.48),
    ]:
        s = np.zeros(n)
        for i in range(n):
            r, tbr = df.iloc[i]["rsi"], df.iloc[i]["tbr"]
            if pd.isna(r) or pd.isna(tbr): continue
            if r > rsi_hi and tbr > tbr_hi:
                s[i] = -1
            elif r < rsi_lo and tbr < tbr_lo:
                s[i] = 1
        key = f"D_RSI({rsi_hi}/{rsi_lo})+TBR({tbr_hi}/{tbr_lo})"
        sigs[key] = s

    # D2: RSI + TBR + 1h趋势一致
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        r, tbr, ht = row["rsi"], row["tbr"], row.get("h_trend_1h", 0)
        if pd.isna(r) or pd.isna(tbr) or pd.isna(ht): continue
        if r > 60 and tbr > 0.52 and ht < 0:
            s[i] = -1
        elif r < 40 and tbr < 0.48 and ht > 0:
            s[i] = 1
    sigs["D_RSI+TBR+1h趋势"] = s

    # === E. 强反转升级 ===

    # E1: 极端up_count + TBR极端 + RSI确认
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5, tbr, r = row["up_5"], row["tbr"], row["rsi"]
        if pd.isna(u5) or pd.isna(tbr) or pd.isna(r): continue
        if u5 >= 4 and tbr > 0.54 and r > 60:
            s[i] = -1
        elif u5 <= 1 and tbr < 0.46 and r < 40:
            s[i] = 1
    sigs["E1_极端三重反转"] = s

    # E2: 放宽一些
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5, tbr, r = row["up_5"], row["tbr"], row["rsi"]
        if pd.isna(u5) or pd.isna(tbr) or pd.isna(r): continue
        if u5 >= 3 and tbr > 0.52 and r > 55:
            s[i] = -1
        elif u5 <= 2 and tbr < 0.48 and r < 45:
            s[i] = 1
    sigs["E2_三重反转_放宽"] = s

    # E3: E2 + 1h趋势确认
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        u5, tbr, r = row["up_5"], row["tbr"], row["rsi"]
        ht = row.get("h_trend_1h", 0)
        if pd.isna(u5) or pd.isna(tbr) or pd.isna(r) or pd.isna(ht): continue
        if u5 >= 3 and tbr > 0.52 and r > 55:
            if ht <= 0:  # 大势也看跌或中性
                s[i] = -1
        elif u5 <= 2 and tbr < 0.48 and r < 45:
            if ht >= 0:
                s[i] = 1
    sigs["E3_三重反转+1h"] = s

    # === F. 跨品种增强 ===
    if "x_prev_dir" in df.columns:
        # F1: 反转5 + 跨品种反转一致 + TBR
        s = np.zeros(n)
        for i in range(n):
            row = df.iloc[i]
            u5, xd, tbr = row["up_5"], row.get("x_prev_dir", 0), row["tbr"]
            if pd.isna(u5) or pd.isna(xd) or pd.isna(tbr): continue
            rev = -1 if u5 > 2.5 else 1
            xrev = -int(xd) if xd != 0 else 0
            if rev == xrev:
                tbr_ok = (rev == -1 and tbr > 0.50) or (rev == 1 and tbr < 0.50)
                if tbr_ok:
                    s[i] = rev
        sigs["F1_反转+跨品种+TBR"] = s

        # F2: 评分>=3 + 跨品种一致
        s = np.zeros(n)
        for i in range(n):
            xd = df.iloc[i].get("x_prev_dir", 0)
            if pd.isna(xd): continue
            xrev = -int(xd)
            if scores[i] >= 3 and xrev > 0:
                s[i] = 1
            elif scores[i] <= -3 and xrev < 0:
                s[i] = -1
        sigs["F2_评分3+跨品种"] = s

    # === G. RSI_6 (更敏感) ===
    s = np.zeros(n)
    for i in range(n):
        r6, tbr = df.iloc[i]["rsi_6"], df.iloc[i]["tbr"]
        if pd.isna(r6) or pd.isna(tbr): continue
        if r6 > 75 and tbr > 0.52:
            s[i] = -1
        elif r6 < 25 and tbr < 0.48:
            s[i] = 1
    sigs["G1_RSI6+TBR"] = s

    # G2: RSI6 + 1h趋势
    s = np.zeros(n)
    for i in range(n):
        row = df.iloc[i]
        r6, tbr = row["rsi_6"], row["tbr"]
        ht = row.get("h_trend_1h", 0)
        if pd.isna(r6) or pd.isna(tbr) or pd.isna(ht): continue
        if r6 > 70 and tbr > 0.52 and ht <= 0:
            s[i] = -1
        elif r6 < 30 and tbr < 0.48 and ht >= 0:
            s[i] = 1
    sigs["G2_RSI6+TBR+1h"] = s

    return sigs


# ==================== 回测 ====================

def backtest(df, signals, max_loss=2, cooldown=1):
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
    return {
        "bets": tot, "w": w, "l": l,
        "wr": w/tot if tot > 0 else 0,
        "pnl": cum, "mdd": mdd,
        "days": len(dates),
        "avg_db": np.mean(db) if db else 0,
        "avg_dp": np.mean(dp) if dp else 0,
        "pd_pct": sum(1 for p in dp if p > 0) / len(dp) if dp else 0,
        "sharpe": np.mean(dp)/np.std(dp) if dp and np.std(dp) > 0 else 0,
        "daily": dict(daily),
    }


# ==================== 主流程 ====================

def run(symbol, other_symbol):
    print(f"\n{'#'*80}")
    print(f"# {symbol}")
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

    results = []
    for name in sigs_tr:
        rtr = backtest(tr, sigs_tr[name])
        rte = backtest(te, sigs_te[name])
        results.append({
            "name": name,
            "tr_wr": rtr["wr"], "tr_pnl": rtr["pnl"], "tr_db": rtr["avg_db"],
            "te_wr": rte["wr"], "te_pnl": rte["pnl"], "te_mdd": rte["mdd"],
            "te_db": rte["avg_db"], "te_dp": rte["avg_dp"],
            "te_pd": rte["pd_pct"], "te_sharpe": rte["sharpe"],
            "te_bets": rte["bets"],
        })

    # 按 日均盈利 * sharpe 排序 (兼顾收益和稳定性)
    for r in results:
        r["score"] = r["te_dp"] * r["te_sharpe"] if r["te_dp"] > 0 else r["te_dp"]
    results.sort(key=lambda x: x["score"], reverse=True)

    print(f"\n{'策略':<34} │ {'训WR':>5} {'训PnL':>6} │ "
          f"{'测WR':>5} {'测PnL':>6} {'回撤':>4} │ "
          f"{'日注':>4} {'日均$':>6} {'盈日':>4} {'Sharpe':>6}")
    print("─" * 105)

    for r in results:
        if r["te_bets"] < 50: continue  # 太少不看
        mark = ""
        if r["te_dp"] > 0 and r["te_sharpe"] > 0.15 and r["te_wr"] > 0.52:
            mark = " ★★"
        elif r["te_dp"] > 0 and r["te_sharpe"] > 0.1:
            mark = " ★"
        elif r["te_dp"] > 0:
            mark = " +"

        print(f"{r['name']:<34} │ {r['tr_wr']:>4.1%} {r['tr_pnl']:>+6.0f} │ "
              f"{r['te_wr']:>4.1%} {r['te_pnl']:>+6.0f} {r['te_mdd']:>4.0f} │ "
              f"{r['te_db']:>4.0f} {r['te_dp']:>+6.2f} {r['te_pd']:>3.0%} "
              f"{r['te_sharpe']:>6.3f}{mark}")

    # 月度分解 (top 6)
    top = [r for r in results if r["te_bets"] >= 50][:6]
    if top:
        print(f"\n{'='*70}")
        print(f"Top策略月度分解")
        print(f"{'='*70}")
        te["month"] = te["time"].dt.to_period("M")
        months = sorted(te["month"].unique())

        for r in top:
            name = r["name"]
            sig = sigs_te[name]
            print(f"\n--- {name} (WR={r['te_wr']:.1%}, 日均${r['te_dp']:+.2f}, Sharpe={r['te_sharpe']:.3f}) ---")
            print(f"  {'月':>8} {'注':>5} {'WR':>6} {'PnL':>6} {'日均':>6}")
            for m in months:
                mask = (te["month"] == m).values
                dm = te[mask].reset_index(drop=True)
                sm = sig[mask]
                if len(dm) < 20: continue
                rm = backtest(dm, sm)
                bar = "█" * max(0, int(rm["pnl"]/15)) if rm["pnl"] > 0 else "▒" * max(0, int(-rm["pnl"]/15))
                print(f"  {str(m):>8} {rm['bets']:>5} {rm['wr']:>5.1%} "
                      f"{rm['pnl']:>+6.0f} {rm['avg_dp']:>+6.2f}  {bar}")


def main():
    run("BTCUSDT", "ETHUSDT")
    run("ETHUSDT", "BTCUSDT")

if __name__ == "__main__":
    main()

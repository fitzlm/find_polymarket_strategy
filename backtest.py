"""
Polymarket BTC 5min 涨跌回测
==============================
规则：
- 每根5min K线结束后判定涨(close>open)或跌(close<open)
- 赔率 1:2（赢赚1，输亏1）
- 资金管理：赢了继续下注，连输2次后停手，等下一个入场信号再重启

测试多种预测信号：
1. 动量策略（顺势）：过去N根K线多数上涨 → 买涨
2. 反转策略（逆势）：过去N根K线多数上涨 → 买跌
3. EMA趋势：短EMA > 长EMA → 买涨
4. RSI策略：RSI > 50 → 买涨
5. 成交量加权动量
6. 随机基准（50%概率）
"""

import psycopg2
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


# ===================== 数据获取 =====================

def fetch_5m_klines() -> pd.DataFrame:
    """从数据库获取 BTCUSDT 5min K线数据"""
    conn = psycopg2.connect(
        dbname="trading_bot",
        user="fitztalbot",
        password="fitz-1992",
        host="localhost",
    )
    query = """
        SELECT time, open, high, low, close, volume, num_trades
        FROM klines
        WHERE symbol = 'BTCUSDT' AND interval = '5m'
        ORDER BY time ASC
    """
    df = pd.read_sql(query, conn, parse_dates=["time"])
    conn.close()
    print(f"获取 {len(df)} 条 5min K线数据")
    print(f"时间范围: {df['time'].min()} ~ {df['time'].max()}")
    return df


# ===================== 技术指标计算 =====================

def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """计算所有需要的技术指标"""
    df = df.copy()

    # 涨跌标记: 1=涨, -1=跌, 0=平
    df["direction"] = np.sign(df["close"] - df["open"])

    # 涨跌幅
    df["change_pct"] = (df["close"] - df["open"]) / df["open"]

    # 过去N根K线的涨跌统计
    for n in [3, 5, 7, 10]:
        df[f"up_count_{n}"] = df["direction"].rolling(n).apply(lambda x: (x > 0).sum())
        df[f"momentum_{n}"] = df["close"].pct_change(n)

    # EMA
    df["ema_5"] = calc_ema(df["close"], 5)
    df["ema_10"] = calc_ema(df["close"], 10)
    df["ema_20"] = calc_ema(df["close"], 20)

    # RSI
    df["rsi_14"] = calc_rsi(df["close"], 14)

    # 成交量均值
    df["vol_ma_10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_10"]

    # 布林带
    df["bb_mid"] = df["close"].rolling(20).mean()
    df["bb_std"] = df["close"].rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2 * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - 2 * df["bb_std"]
    df["bb_pct"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

    return df


# ===================== 信号策略 =====================

def signal_momentum(df: pd.DataFrame, n: int = 5) -> pd.Series:
    """动量策略：过去N根多数涨 → 买涨"""
    return np.where(df[f"up_count_{n}"] > n / 2, 1, -1)


def signal_reversal(df: pd.DataFrame, n: int = 5) -> pd.Series:
    """反转策略：过去N根多数涨 → 买跌"""
    return np.where(df[f"up_count_{n}"] > n / 2, -1, 1)


def signal_ema_cross(df: pd.DataFrame) -> pd.Series:
    """EMA交叉：EMA5 > EMA20 → 买涨"""
    return np.where(df["ema_5"] > df["ema_20"], 1, -1)


def signal_rsi(df: pd.DataFrame) -> pd.Series:
    """RSI策略：RSI > 50 → 买涨"""
    return np.where(df["rsi_14"] > 50, 1, -1)


def signal_rsi_reversal(df: pd.DataFrame) -> pd.Series:
    """RSI反转：RSI > 70 → 买跌, RSI < 30 → 买涨, 其余不下注(用0表示)"""
    sig = np.zeros(len(df))
    sig[df["rsi_14"] > 70] = -1
    sig[df["rsi_14"] < 30] = 1
    return sig


def signal_bb_reversal(df: pd.DataFrame) -> pd.Series:
    """布林带反转：价格触上轨 → 买跌, 触下轨 → 买涨"""
    sig = np.zeros(len(df))
    sig[df["bb_pct"] > 0.95] = -1  # 靠近上轨，买跌
    sig[df["bb_pct"] < 0.05] = 1   # 靠近下轨，买涨
    return sig


def signal_vol_momentum(df: pd.DataFrame, n: int = 5) -> pd.Series:
    """成交量加权动量：高成交量时跟随趋势"""
    base = np.where(df[f"up_count_{n}"] > n / 2, 1, -1)
    # 成交量低于平均时不下注
    sig = np.where(df["vol_ratio"] > 1.0, base, 0)
    return sig


def signal_random(df: pd.DataFrame) -> pd.Series:
    """随机基准"""
    np.random.seed(42)
    return np.random.choice([1, -1], size=len(df))


# ===================== 回测引擎 =====================

@dataclass
class TradeResult:
    time: pd.Timestamp
    prediction: int   # 1=买涨, -1=买跌
    actual: int       # 1=涨, -1=跌
    win: bool
    pnl: float        # +1 or -1
    cumulative_pnl: float
    consecutive_losses: int
    bet_amount: float


def backtest(df: pd.DataFrame, signals: np.ndarray, strategy_name: str,
             initial_capital: float = 100.0, bet_size: float = 1.0,
             max_consecutive_losses: int = 2, cooldown: int = 1) -> dict:
    """
    回测核心引擎

    参数:
        df: 带指标的K线数据
        signals: 每根K线的预测信号 (1=买涨, -1=买跌, 0=不下注)
        strategy_name: 策略名称
        initial_capital: 初始资金
        bet_size: 每注金额
        max_consecutive_losses: 连续输几次停手
        cooldown: 停手后等待几根K线再入场
    """
    capital = initial_capital
    consecutive_losses = 0
    cooldown_remaining = 0
    trades: List[TradeResult] = []
    total_bets = 0
    wins = 0
    losses = 0
    max_drawdown = 0
    peak_capital = initial_capital

    for i in range(1, len(df)):
        signal = signals[i - 1]  # 用前一根K线的信号预测当前K线

        # 冷却期中
        if cooldown_remaining > 0:
            cooldown_remaining -= 1
            continue

        # 信号为0不下注
        if signal == 0:
            continue

        # 判断实际涨跌
        actual = 1 if df.iloc[i]["close"] > df.iloc[i]["open"] else -1
        if df.iloc[i]["close"] == df.iloc[i]["open"]:
            continue  # 平盘跳过

        # 下注
        total_bets += 1
        win = (signal == actual)

        if win:
            pnl = bet_size  # 赢1
            capital += pnl
            wins += 1
            consecutive_losses = 0
        else:
            pnl = -bet_size  # 输1
            capital += pnl
            losses += 1
            consecutive_losses += 1

        # 更新峰值和最大回撤
        if capital > peak_capital:
            peak_capital = capital
        dd = peak_capital - capital
        if dd > max_drawdown:
            max_drawdown = dd

        trades.append(TradeResult(
            time=df.iloc[i]["time"],
            prediction=signal,
            actual=actual,
            win=win,
            pnl=pnl,
            cumulative_pnl=capital - initial_capital,
            consecutive_losses=consecutive_losses,
            bet_amount=bet_size,
        ))

        # 连续亏损达到阈值 → 停手进入冷却
        if consecutive_losses >= max_consecutive_losses:
            cooldown_remaining = cooldown
            consecutive_losses = 0  # 重置，冷却后重新开始计数

        # 破产检查
        if capital <= 0:
            break

    win_rate = wins / total_bets if total_bets > 0 else 0
    total_pnl = capital - initial_capital
    # 期望值 = win_rate * 1 + (1 - win_rate) * (-1) = 2 * win_rate - 1
    expected_value = 2 * win_rate - 1 if total_bets > 0 else 0

    return {
        "strategy": strategy_name,
        "total_bets": total_bets,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "expected_value_per_bet": expected_value,
        "total_pnl": total_pnl,
        "final_capital": capital,
        "max_drawdown": max_drawdown,
        "roi": total_pnl / initial_capital,
        "trades": trades,
    }


# ===================== 报告输出 =====================

def print_report(results: List[dict]):
    """打印策略对比报告"""
    print("\n" + "=" * 100)
    print(f"{'策略':<25} {'下注数':>8} {'胜':>6} {'负':>6} {'胜率':>8} "
          f"{'期望值/注':>10} {'总盈亏':>10} {'最大回撤':>10} {'ROI':>8}")
    print("=" * 100)

    # 按总盈亏排序
    for r in sorted(results, key=lambda x: x["total_pnl"], reverse=True):
        print(f"{r['strategy']:<25} {r['total_bets']:>8} {r['wins']:>6} {r['losses']:>6} "
              f"{r['win_rate']:>7.1%} {r['expected_value_per_bet']:>10.4f} "
              f"{r['total_pnl']:>10.1f} {r['max_drawdown']:>10.1f} "
              f"{r['roi']:>7.1%}")

    print("=" * 100)
    print("\n说明:")
    print("  - 期望值/注 > 0 才有盈利可能 (需胜率 > 50%)")
    print("  - 赔率 1:2 (赢+1, 输-1)")
    print("  - 连输2次停手，冷却1根K线后重新入场")


def print_streak_analysis(trades: List[TradeResult], name: str):
    """分析连胜/连败分布"""
    if not trades:
        return
    streaks_win = []
    streaks_loss = []
    current_streak = 0
    current_type = None

    for t in trades:
        if t.win:
            if current_type == "win":
                current_streak += 1
            else:
                if current_type == "loss":
                    streaks_loss.append(current_streak)
                current_streak = 1
                current_type = "win"
        else:
            if current_type == "loss":
                current_streak += 1
            else:
                if current_type == "win":
                    streaks_win.append(current_streak)
                current_streak = 1
                current_type = "loss"

    # 结束最后一段
    if current_type == "win":
        streaks_win.append(current_streak)
    elif current_type == "loss":
        streaks_loss.append(current_streak)

    print(f"\n--- {name} 连胜/连败分布 ---")
    if streaks_win:
        print(f"  连胜: 最长={max(streaks_win)}, 平均={np.mean(streaks_win):.1f}, "
              f"次数={len(streaks_win)}")
    if streaks_loss:
        print(f"  连败: 最长={max(streaks_loss)}, 平均={np.mean(streaks_loss):.1f}, "
              f"次数={len(streaks_loss)}")


# ===================== 主程序 =====================

def main():
    # 1. 获取数据
    df = fetch_5m_klines()
    df = prepare_indicators(df)

    # 去除NaN行（指标计算需要预热期）
    warmup = 20
    df_valid = df.iloc[warmup:].reset_index(drop=True)
    signals_slice = slice(warmup, None)

    print(f"\n有效回测K线数: {len(df_valid)}")

    # 2. 定义策略和信号
    strategies = [
        ("随机基准", signal_random(df)[signals_slice]),
        ("动量_3", signal_momentum(df, 3)[signals_slice]),
        ("动量_5", signal_momentum(df, 5)[signals_slice]),
        ("动量_7", signal_momentum(df, 7)[signals_slice]),
        ("动量_10", signal_momentum(df, 10)[signals_slice]),
        ("反转_3", signal_reversal(df, 3)[signals_slice]),
        ("反转_5", signal_reversal(df, 5)[signals_slice]),
        ("反转_7", signal_reversal(df, 7)[signals_slice]),
        ("反转_10", signal_reversal(df, 10)[signals_slice]),
        ("EMA交叉_5_20", signal_ema_cross(df)[signals_slice]),
        ("RSI_14", signal_rsi(df)[signals_slice]),
        ("RSI反转_30_70", signal_rsi_reversal(df)[signals_slice]),
        ("布林带反转", signal_bb_reversal(df)[signals_slice]),
        ("成交量动量_5", signal_vol_momentum(df, 5)[signals_slice]),
    ]

    # 3. 回测每种策略
    results = []
    for name, signals in strategies:
        r = backtest(df_valid, signals, name)
        results.append(r)

    # 4. 打印对比报告
    print_report(results)

    # 5. 对表现最好的策略分析连胜/连败
    best = sorted(results, key=lambda x: x["total_pnl"], reverse=True)
    for r in best[:3]:
        print_streak_analysis(r["trades"], r["strategy"])

    # 6. 额外测试：不同冷却期和连败阈值
    print("\n\n" + "=" * 100)
    print("参数敏感性测试（使用表现最好的信号策略）")
    print("=" * 100)

    best_name = best[0]["strategy"]
    best_signals = dict(strategies)[best_name]

    print(f"\n基准策略: {best_name}")
    print(f"\n{'连败停手':>10} {'冷却K线':>10} {'下注数':>8} {'胜率':>8} "
          f"{'总盈亏':>10} {'最大回撤':>10}")
    print("-" * 70)

    for max_loss in [1, 2, 3, 5, 999]:
        for cooldown in [0, 1, 3, 5, 10]:
            r = backtest(df_valid, best_signals, f"L{max_loss}_C{cooldown}",
                         max_consecutive_losses=max_loss, cooldown=cooldown)
            print(f"{max_loss:>10} {cooldown:>10} {r['total_bets']:>8} "
                  f"{r['win_rate']:>7.1%} {r['total_pnl']:>10.1f} "
                  f"{r['max_drawdown']:>10.1f}")


if __name__ == "__main__":
    main()

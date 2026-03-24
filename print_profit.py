# 1. 包含完整原始信息的字典列表
strategies_data = [
    {
        "rank": 1,
        "config": "1:00-4:30稳定(90%), 4:40后反转",
        "train_trades": 160,
        "train_win_rate": 0.850,
        "test_trades": 116,
        "test_win_rate": 0.810,
        "daily_trades": 14.5,
        "diff": 0.040
    },
    {
        "rank": 2,
        "config": "1:00-4:40稳定(90%), 4:40后反转",
        "train_trades": 159,
        "train_win_rate": 0.843,
        "test_trades": 115,
        "test_win_rate": 0.809,
        "daily_trades": 14.4,
        "diff": 0.034
    },
    {
        "rank": 3,
        "config": "1:00-4:40稳定(80%), 4:40后反转",
        "train_trades": 191,
        "train_win_rate": 0.864,
        "test_trades": 144,
        "test_win_rate": 0.806,
        "daily_trades": 18.0,
        "diff": 0.058
    },
    {
        "rank": 4,
        "config": "2:30-4:30稳定(80%), 4:40后反转",
        "train_trades": 237,
        "train_win_rate": 0.857,
        "test_trades": 171,
        "test_win_rate": 0.801,
        "daily_trades": 21.4,
        "diff": 0.055
    },
    {
        "rank": 5,
        "config": "3:00-4:40稳定(80%), 4:40后反转",
        "train_trades": 253,
        "train_win_rate": 0.862,
        "test_trades": 181,
        "test_win_rate": 0.801,
        "daily_trades": 22.6,
        "diff": 0.061
    },
    {
        "rank": 6,
        "config": "3:00-4:30稳定(70%), 4:40后反转",
        "train_trades": 271,
        "train_win_rate": 0.863,
        "test_trades": 196,
        "test_win_rate": 0.801,
        "daily_trades": 24.5,
        "diff": 0.062
    },
    {
        "rank": 7,
        "config": "3:00-4:30稳定(80%), 4:40后反转",
        "train_trades": 251,
        "train_win_rate": 0.861,
        "test_trades": 180,
        "test_win_rate": 0.800,
        "daily_trades": 22.5,
        "diff": 0.061
    }
]

def evaluate_strategies(data):
    results = []

    for strategy in data:
        win_rate = strategy["test_win_rate"]
        loss_rate = 1 - win_rate
        daily_trades = strategy["daily_trades"]

        # 计算单笔期望 (盈利赚 50%, 亏损赔 100%)
        expected_value_per_trade = (win_rate * 0.5) - (loss_rate * 1.0)

        # 计算每日总平均盈利比例
        daily_expected_profit = expected_value_per_trade * daily_trades

        # 将原始数据与计算结果合并
        results.append({
            **strategy,  # 展开包含所有原始字段
            "ev_per_trade": expected_value_per_trade,
            "daily_profit": daily_expected_profit
        })

    return results

# 2. 执行计算
evaluation_results = evaluate_strategies(strategies_data)

# 3. 打印结果 (保持原表结构，外加两列核心指标)
print("无确认策略：测试集胜率 ≥ 80% 的全部组合 (包含计算出的盈亏期望)")
print("=" * 135)
header = f"{'排名':<4} | {'策略配置':<31} | {'训练笔数':<6} | {'训练胜率':<6} | {'测试笔数':<6} | {'测试胜率':<6} | {'日均笔数':<6} | {'训测差':<5} | {'单笔期望':<8} | {'每日期望总盈利'}"
print(header)
print("-" * 135)

for res in evaluation_results:
    # 格式化百分比显示
    train_win_pct = f"{res['train_win_rate']*100:.1f}%"
    test_win_pct = f"{res['test_win_rate']*100:.1f}%"
    diff_pct = f"{res['diff']*100:.1f}%"

    # 格式化期望数据
    ev_pct = f"{res['ev_per_trade']*100:.2f}%"
    daily_prof = f"{res['daily_profit']:.2f} 单位"

    # 打印行
    row = (
        f"{res['rank']:<6} | "
        f"{res['config']:<35} | "
        f"{res['train_trades']:<10} | "
        f"{train_win_pct:<10} | "
        f"{res['test_trades']:<10} | "
        f"{test_win_pct:<10} | "
        f"{res['daily_trades']:<10.1f} | "
        f"{diff_pct:<9} | "
        f"{ev_pct:<12} | "
        f"{daily_prof}"
    )
    print(row)

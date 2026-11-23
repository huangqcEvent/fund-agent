"""业绩指标计算的单元测试。"""

from fund_agent.domains.analytics.metrics import calculate_performance


def test_calculate_performance():
    """固定净值序列应得到确定的收益率与最大回撤。"""
    rows = [
        {"trade_date": "2026-01-01", "nav": 1.00},
        {"trade_date": "2026-02-01", "nav": 1.10},
        {"trade_date": "2026-03-01", "nav": 1.05},
        {"trade_date": "2026-04-01", "nav": 1.20},
    ]
    result = calculate_performance(rows)
    assert result["period_return_pct"] == 20.0
    assert result["max_drawdown_pct"] == -4.5455
    assert result["days"] == 90


def test_calculate_performance_needs_two_rows():
    """少于两个净值点时无法计算区间收益。"""
    result = calculate_performance([{"trade_date": "2026-01-01", "nav": 1.0}])
    assert result["error"] == "insufficient_nav_data"

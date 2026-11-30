"""配置规则的单元测试。"""

import pytest

from fund_agent.domains.advisory.allocation import build_allocation


def _funds():
    return [
        {"fund_code": "006789", "short_name": "示例基金D", "fund_type": "货币型", "risk_level": "R1"},
        {"fund_code": "003456", "short_name": "示例基金C", "fund_type": "债券型", "risk_level": "R2"},
        {"fund_code": "001234", "short_name": "示例基金A", "fund_type": "混合型", "risk_level": "R3"},
        {"fund_code": "005678", "short_name": "示例基金B", "fund_type": "股票型", "risk_level": "R4"},
    ]


def test_r3_allocation_sums_to_100():
    """R3 只应配置 R2 债券和 R3 混合基金。"""
    items = build_allocation(3, 12, _funds(), amount=50000)
    weights = {item.fund_code: item.weight_pct for item in items}
    assert weights == {"003456": 40.0, "001234": 60.0}
    assert sum(weights.values()) == 100.0
    assert {item.fund_code: item.amount for item in items} == {
        "003456": 20000.0,
        "001234": 30000.0,
    }


def test_short_horizon_reduces_risk():
    """短期应从股票基金转移到债券基金。"""
    items = build_allocation(4, 6, _funds())
    weights = {item.fund_code: item.weight_pct for item in items}
    assert weights == {"003456": 30.0, "001234": 30.0, "005678": 40.0}
    assert sum(weights.values()) == 100.0


def test_long_horizon_increases_equity():
    """长期应增加股票基金比例。"""
    items = build_allocation(4, 48, _funds())
    weights = {item.fund_code: item.weight_pct for item in items}
    assert weights == {"003456": 15.0, "001234": 30.0, "005678": 55.0}
    assert sum(weights.values()) == 100.0


def test_invalid_risk_rejected():
    """非法风险等级应直接报错。"""
    with pytest.raises(ValueError, match="unsupported_risk"):
        build_allocation(0, 12, _funds())

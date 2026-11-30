"""确定性的基金配置比例规则。

模型不直接决定比例；比例由这里的代码计算，方便测试和解释。
"""

from fund_agent.domains.advisory.models import AllocationItem

# 基础权重只使用风险等级不高于用户风险承受能力的基金。
BASE_WEIGHTS = {
    1: {"006789": 100.0},
    2: {"006789": 30.0, "003456": 70.0},
    3: {"003456": 40.0, "001234": 60.0},
    4: {"003456": 20.0, "001234": 30.0, "005678": 50.0},
    5: {"003456": 10.0, "001234": 20.0, "005678": 70.0},
}


def build_allocation(
    risk_tolerance: int,
    horizon_months: int,
    eligible_funds: list[dict],
    amount: float | None = None,
) -> list[AllocationItem]:
    """按风险等级和期限生成配置比例。"""
    if risk_tolerance not in BASE_WEIGHTS:
        raise ValueError("unsupported_risk")
    if horizon_months < 1:
        raise ValueError("invalid_horizon")

    fund_map = {fund["fund_code"]: fund for fund in eligible_funds}
    weights = {
        code: weight
        for code, weight in BASE_WEIGHTS[risk_tolerance].items()
        if code in fund_map
    }
    if not weights:
        raise ValueError("no_eligible_funds")

    # 短期降低风险：把最高风险基金的 10 个百分点转到债券基金。
    if horizon_months < 12:
        source = "005678" if "005678" in weights else ("001234" if "001234" in weights else None)
        if source and "003456" in weights and weights[source] >= 10:
            weights[source] -= 10
            weights["003456"] += 10
    # 长期提高权益暴露：从债券基金转 5 个百分点到股票/混合基金。
    elif horizon_months >= 36 and "003456" in weights and weights["003456"] >= 5:
        target = "005678" if "005678" in weights else ("001234" if "001234" in weights else None)
        if target:
            weights["003456"] -= 5
            weights[target] += 5

    total = sum(weights.values())
    normalized = {
        code: round(weight / total * 100, 1) for code, weight in weights.items()
    }
    # 四舍五入后可能差 0.1，把差额补到第一只基金，保证总和为 100。
    difference = round(100 - sum(normalized.values()), 1)
    first_code = next(iter(normalized))
    normalized[first_code] = round(normalized[first_code] + difference, 1)

    result = []
    for code, weight in normalized.items():
        fund = fund_map[code]
        result.append(
            AllocationItem(
                fund_code=code,
                short_name=fund["short_name"],
                fund_type=fund["fund_type"],
                risk_level=fund["risk_level"],
                weight_pct=weight,
                amount=round(amount * weight / 100, 2) if amount is not None else None,
            )
        )
    return result

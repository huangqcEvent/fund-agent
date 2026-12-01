"""多产品对比服务测试。"""

from fund_agent.domains.sales.compare import CompareQuery, CompareService
from fund_agent.domains.sales.repository import SalesProductRepository


def test_compare_two_products():
    service = CompareService(
        SalesProductRepository("data/market"),
        lambda *args, **kwargs: [],
        lambda messages: CompareQuery(
            product_names=["方德稳健增利一号", "方德科技成长二号"]
        ),
    )
    result = service.handle_compare({"messages": []})
    answer = result["branch_result"]
    assert "方德稳健增利一号" in answer
    assert "方德科技成长二号" in answer
    assert "8.2" in answer
    assert "18.5" in answer
    assert result["answer_instruction"] == "direct"


class UatMissingMetricRepository:
    def find_by_name(self, name):
        return {"fund_code": name, "display_name": name}

    def get_product_elements(self, code):
        return {
            "risk_level": "未披露",
            "min_investment": None,
        }

    def get_performance(self, code):
        return {
            "one_year_return_pct": None,
            "max_drawdown_pct": None,
        }


def test_compare_handles_missing_uat_metrics():
    """对比 UAT 空指标时应显示数据暂缺，而不是抛 500。"""
    service = CompareService(
        UatMissingMetricRepository(),
        lambda *args, **kwargs: [],
        lambda messages: CompareQuery(product_names=["SQR531", "DD3121"]),
    )

    result = service.handle_compare({"messages": []})

    assert result["branch_result"].count("数据暂缺") >= 6
    assert result["answer_instruction"] == "direct"

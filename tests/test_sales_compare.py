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

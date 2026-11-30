"""产品推荐服务测试。"""

from fund_agent.domains.sales.recommend import RecommendService
from fund_agent.domains.sales.repository import SalesProductRepository


def test_medium_risk_recommendation():
    service = RecommendService(
        SalesProductRepository("data/market"),
        lambda *args, **kwargs: [],
    )
    result = service.handle_recommend(
        {
            "current_client_profile": {
                "investment_amount": 1000000,
                "risk_preference": "中等风险",
                "investment_horizon_months": 12,
            }
        }
    )
    answer = result["branch_result"]
    assert "初步候选" in answer
    assert "方德科技成长二号" not in answer
    assert "方德稳健增利一号" in answer
    assert result["answer_instruction"] == "direct"

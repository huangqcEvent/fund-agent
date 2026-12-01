"""产品推荐服务测试。"""

from fund_agent.domains.sales.recommend import (
    RecommendService,
    risk_limit_from_preference,
)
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


def test_direct_r5_preference_sets_risk_limit():
    """用户直接回复 R5 时应解析为风险上限 5，而不是默认 R3。"""
    assert risk_limit_from_preference("R5") == 5


class UatMissingRiskRepository:
    def list_products(self, max_drawdown=None):
        return [
            {
                "fund_code": "SQR531",
                "display_name": "易同精选十二期1号",
                "risk_level": "未披露",
                "one_year_return_pct": None,
                "max_drawdown_pct": None,
                "min_investment": None,
            }
        ]


def test_recommendation_returns_message_when_uat_data_is_incomplete():
    """UAT 风险或业绩缺失时，推荐服务应返回说明而不是抛异常。"""
    service = RecommendService(
        UatMissingRiskRepository(),
        lambda *args, **kwargs: [],
    )

    result = service.handle_recommend(
        {
            "current_client_profile": {
                "investment_amount": 1000000,
                "risk_preference": "R5",
                "investment_horizon_months": 36,
            }
        }
    )

    assert "缺少可核验" in result["branch_result"]
    assert result["answer_instruction"] == "direct"

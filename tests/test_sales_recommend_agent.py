"""FunctionCalling 推荐 Agent 测试。"""

from langchain_core.messages import AIMessage

from fund_agent.domains.sales.recommend_agent import (
    RecommendationAgent,
    RecommendationItem,
    RecommendationResult,
)


class FakeProductRepo:
    def get_product_elements(self, code):
        return {
            "fund_code": code,
            "display_name": "方德稳健增利一号",
            "risk_level": "R3",
        }

    def get_performance(self, code):
        return {
            "one_year_return_pct": 8.2,
            "max_drawdown_pct": -3.5,
        }

    def list_products(self, max_drawdown=None):
        return [
            {
                "fund_code": "001234",
                "display_name": "方德稳健增利一号",
                "risk_level": "R3",
                "one_year_return_pct": 8.2,
                "max_drawdown_pct": -3.5,
            }
        ]


class FakeStructuredModel:
    def invoke(self, messages):
        return RecommendationResult(
            recommendation_mode="preliminary",
            missing_info=["最大回撤承受能力"],
            recommendations=[
                RecommendationItem(
                    fund_code="001234",
                    reason="风险等级与客户匹配",
                    recommendation_level="初步候选",
                )
            ],
            overall_analysis="适合作为稳健配置的初步候选。",
        )


class FakeAgentLLM:
    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product_list",
                        "args": {"company": "方德资产"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="已完成分析")

    def with_structured_output(self, schema, method=None):
        return FakeStructuredModel()


class FakeTool:
    name = "get_product_list"

    def invoke(self, args):
        return {
            "count": 1,
            "items": [{"fund_code": "001234", "risk_level": "R3"}],
        }


class FakeFallback:
    def handle_recommend(self, state):
        return {"branch_result": "fallback", "answer_instruction": "direct"}


def test_recommendation_agent_uses_tools_and_validates():
    agent = RecommendationAgent(
        FakeAgentLLM(),
        [FakeTool()],
        FakeProductRepo(),
        lambda *args, **kwargs: [],
        FakeFallback(),
    )
    result = agent.handle_recommend(
        {
            "messages": [],
            "current_client_profile": {
                "investment_amount": 1000000,
                "risk_preference": "中等风险",
                "investment_horizon_months": 12,
            },
        }
    )
    assert result["tool_events"][0]["tool"] == "get_product_list"
    assert "初步候选" in result["branch_result"]
    assert "001234" in result["branch_result"]


def test_recommendation_agent_handles_undisclosed_uat_risk():
    """主推荐链路遇到未披露风险时应直接说明数据不足。"""

    class UatRiskRepo(FakeProductRepo):
        def get_product_elements(self, code):
            return {
                "fund_code": code,
                "display_name": "易同精选十二期1号",
                "risk_level": "未披露",
            }

        def get_performance(self, code):
            return {
                "one_year_return_pct": None,
                "max_drawdown_pct": None,
            }

        def list_products(self, max_drawdown=None):
            return [
                {
                    "fund_code": "001234",
                    "display_name": "易同精选十二期1号",
                    "risk_level": "未披露",
                    "one_year_return_pct": None,
                    "max_drawdown_pct": None,
                }
            ]

    class FailingFallback:
        def handle_recommend(self, state):
            raise AssertionError("fallback should not be needed")

    agent = RecommendationAgent(
        FakeAgentLLM(),
        [FakeTool()],
        UatRiskRepo(),
        lambda *args, **kwargs: [],
        FailingFallback(),
    )

    result = agent.handle_recommend(
        {
            "messages": [],
            "current_client_profile": {
                "investment_amount": 1000000,
                "risk_preference": "R5",
                "investment_horizon_months": 36,
            },
        }
    )

    assert "缺少可核验" in result["branch_result"]
    assert result["answer_instruction"] == "direct"

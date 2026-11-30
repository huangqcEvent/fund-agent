"""推荐场景澄清恢复的单元测试。"""

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from fund_agent.domains.sales.graph import build_sales_graph
from fund_agent.domains.sales.models import ClientProfile, IntentResult


class FakeClassifier:
    def __call__(self, messages):
        return IntentResult(intent="recommend", confidence=0.9, reason="推荐")


class FakeProfileParser:
    def __init__(self):
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        if self.calls == 1:
            return ClientProfile()
        return ClientProfile(
            investment_amount=1000000,
            risk_preference="中等风险",
            investment_horizon_months=12,
        )


def test_recommend_clarification_and_restore():
    """第一轮追问，第二轮从 checkpoint 恢复推荐任务。"""
    graph = build_sales_graph(
        FakeClassifier(), FakeProfileParser(), MemorySaver()
    )
    config = {"configurable": {"thread_id": "clarify-thread"}}

    first = graph.invoke(
        {"messages": [HumanMessage(content="帮我推荐几款产品")]},
        config,
    )
    assert first["clarification_pending"] is True
    assert "计划投资金额" in first["messages"][-1].content

    second = graph.invoke(
        {"messages": [HumanMessage(content="100万，中等风险，1年")]},
        config,
    )
    assert second["clarification_pending"] is False
    assert second["current_intent"] == "recommend"
    assert "客户画像已完整" in second["branch_result"]

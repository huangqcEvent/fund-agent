"""LangGraph 配置流程的单元测试。"""

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from fund_agent.domains.advisory.graph import build_advisory_graph
from fund_agent.domains.advisory.models import RiskProfile


class FakeRepo:
    """只返回 R2/R3 基金，模拟候选池。"""

    def list_funds(self, max_risk=None):
        return [
            {"fund_code": "003456", "short_name": "示例基金C", "fund_type": "债券型", "risk_level": "R2"},
            {"fund_code": "001234", "short_name": "示例基金A", "fund_type": "混合型", "risk_level": "R3"},
        ]


class FakeParser:
    """第一轮返回空信息，第二轮返回完整信息。"""

    def __init__(self):
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        if self.calls == 1:
            return RiskProfile()
        return RiskProfile(risk_tolerance=3, horizon_months=12, amount=50000)


def fake_explainer(payload):
    return "建议配置见上表。"


def test_graph_collects_profile_over_two_turns():
    """第一轮追问，第二轮在 checkpoint 上继续并生成配置。"""
    graph = build_advisory_graph(
        FakeParser(), fake_explainer, FakeRepo(), MemorySaver()
    )
    config = {"configurable": {"thread_id": "test-thread"}}

    first = graph.invoke(
        {"messages": [HumanMessage(content="我想做基金配置")]},
        config,
    )
    assert "风险承受能力" in first["messages"][-1].content
    assert not first.get("final_answer")

    second = graph.invoke(
        {"messages": [HumanMessage(content="R3，1年，5万")]},
        config,
    )
    assert "不构成投资建议" in second["final_answer"]
    assert sum(item["weight_pct"] for item in second["allocation"]) == 100
    assert {item["fund_code"] for item in second["allocation"]} == {"003456", "001234"}

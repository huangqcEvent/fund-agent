"""销售助手状态图的单元测试。"""

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from fund_agent.domains.sales.graph import build_sales_graph
from fund_agent.domains.sales.models import ClientProfile, IntentResult


class FakeClassifier:
    def __init__(self, intent):
        self.intent = intent

    def __call__(self, messages):
        return IntentResult(intent=self.intent, confidence=0.9, reason="test")


class FakeProfileParser:
    def __init__(self, profiles):
        self.profiles = iter(profiles)

    def __call__(self, messages):
        return next(self.profiles)


@pytest.mark.parametrize(
    "intent",
    ["single_query", "compare", "recommend", "sales_talk", "clarify", "other"],
)
def test_six_intents_route(intent):
    """六类意图都应进入对应分支并生成最终回答。"""
    parser = FakeProfileParser(
        [
            ClientProfile(
                investment_amount=1000000,
                risk_preference="中等",
                investment_horizon_months=12,
            )
        ]
    )
    graph = build_sales_graph(
        FakeClassifier(intent), parser, MemorySaver()
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="测试问题")]},
        {"configurable": {"thread_id": f"t-{intent}"}},
    )
    assert result["current_intent"] == intent
    assert result["final_answer"]


def test_single_handler_can_return_direct_answer():
    """4B 接入真实单产品查询后，composer 应直接使用业务结果。"""
    graph = build_sales_graph(
        FakeClassifier("single_query"),
        FakeProfileParser([ClientProfile()]),
        MemorySaver(),
        single_handler=lambda state: {
            "branch_result": "实时产品查询结果",
            "answer_instruction": "direct",
            "sources": [{"title": "001234"}],
            "tool_events": [],
        },
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="产品查询")]},
        {"configurable": {"thread_id": "single-handler"}},
    )
    assert result["final_answer"] == "实时产品查询结果"


def test_compare_and_sales_handlers_return_direct_answers():
    """对比和销售话术 handler 应覆盖占位结果。"""
    for intent, handler in [
        (
            "compare",
            lambda state: {
                "branch_result": "实时对比结果",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            },
        ),
        (
            "sales_talk",
            lambda state: {
                "branch_result": "实时话术结果",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            },
        ),
    ]:
        graph = build_sales_graph(
            FakeClassifier(intent),
            FakeProfileParser([ClientProfile()]),
            MemorySaver(),
            compare_handler=handler if intent == "compare" else None,
            sales_handler=handler if intent == "sales_talk" else None,
        )
        result = graph.invoke(
            {"messages": [HumanMessage(content="测试")]},
            {"configurable": {"thread_id": f"handler-{intent}"}},
        )
        assert result["final_answer"] == handler({})["branch_result"]


def test_recommend_handler_returns_direct_answer():
    """推荐 handler 应在客户画像完整后接管结果。"""
    graph = build_sales_graph(
        FakeClassifier("recommend"),
        FakeProfileParser(
            [
                ClientProfile(
                    investment_amount=1000000,
                    risk_preference="中等",
                    investment_horizon_months=12,
                )
            ]
        ),
        MemorySaver(),
        recommend_handler=lambda state: {
            "branch_result": "实时推荐结果",
            "answer_instruction": "direct",
            "sources": [],
            "tool_events": [],
        },
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="推荐")]},
        {"configurable": {"thread_id": "handler-recommend"}},
    )
    assert result["final_answer"] == "实时推荐结果"

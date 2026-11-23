"""工具调用 Agent 循环的单元测试。"""

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from fund_agent.domains.analytics.agent import run_tool_agent


@tool("get_fund_profile")
def fake_profile(fund_code: str) -> dict:
    """查询基金基本信息。"""
    return {"fund_code": fund_code, "fund_name": "示例基金A"}


class FakeToolCallingLLM:
    """按顺序返回预设响应，模拟真实模型的两轮输出。"""

    def __init__(self, responses):
        self._responses = iter(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self._responses)


def test_run_tool_agent_executes_tool():
    """第一轮模型要求调工具，第二轮模型给出最终答案。"""
    first = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_fund_profile",
                "args": {"fund_code": "001234"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )
    second = AIMessage(content="示例基金A是一只混合型基金。")
    llm = FakeToolCallingLLM([first, second])

    result = run_tool_agent(llm, [fake_profile], "示例基金A是什么类型？")

    assert result.answer == "示例基金A是一只混合型基金。"
    assert result.tool_events[0]["tool"] == "get_fund_profile"
    assert result.tool_events[0]["result"]["fund_name"] == "示例基金A"

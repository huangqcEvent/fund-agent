"""显式的工具调用 Agent 循环。

这一版故意不依赖高层 Agent 封装，方便看清 function calling 的完整过程：
模型返回 tool_calls -> 应用执行工具 -> ToolMessage 回填 -> 模型再回答。
"""

import json
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

SYSTEM_PROMPT = (
    "你是一名基金数据分析助手。回答涉及数字的问题时，必须先调用工具获取或计算数据，"
    "不得自行编造收益率、净值或持仓。回答要简洁，并说明数据区间和报告期。"
)


@dataclass
class AgentResult:
    """Agent 的最终结果与执行轨迹。"""

    answer: str
    tool_events: list[dict] = field(default_factory=list)


def _execute_tool(tool_obj, args: dict) -> dict:
    """执行一个工具，并把异常转成结构化错误。"""
    try:
        result = tool_obj.invoke(args)
    except Exception as exc:
        return {"error": "tool_execution_failed", "message": str(exc)}
    return result


def run_tool_agent(llm, tools, question: str, max_steps: int = 6) -> AgentResult:
    """执行「模型 -> 工具 -> 模型」循环，直到模型给出最终回答。"""
    tool_map = {tool.name: tool for tool in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]
    events: list[dict] = []

    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # 没有 tool_calls 就说明模型已经给出最终回答。
        if not getattr(response, "tool_calls", None):
            return AgentResult(answer=str(response.content), tool_events=events)

        for call in response.tool_calls:
            name = call["name"]
            args = call.get("args", {})
            tool_obj = tool_map.get(name)
            if tool_obj is None:
                result = {"error": "unknown_tool", "tool": name}
            else:
                result = _execute_tool(tool_obj, args)

            events.append({"tool": name, "args": args, "result": result})
            # 工具结果必须以 ToolMessage 回填，并带上对应的 tool_call_id。
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=call["id"],
                )
            )

    return AgentResult(
        answer="达到最大工具调用次数，未能完成回答。",
        tool_events=events,
    )

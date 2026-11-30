"""LangGraph 配置建议工作流。

这张图把「风险测评 -> 基金筛选 -> 配置 -> 解释」拆成节点，
并用条件边处理「信息不足先追问」的分支。
"""

import json
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from fund_agent.domains.advisory.allocation import build_allocation
from fund_agent.domains.advisory.models import RiskProfile

DISCLAIMER = "本结果仅为教学演示，不构成投资建议。"


class AdvisoryState(TypedDict):
    """图在节点之间传递的共享状态。"""

    messages: Annotated[list[AnyMessage], add_messages]
    risk_tolerance: int | None
    horizon_months: int | None
    amount: float | None
    goal: str | None
    missing_fields: list[str]
    eligible_funds: list[dict]
    allocation: list[dict]
    final_answer: str


def build_advisory_graph(
    profile_parser: Callable[[list[AnyMessage]], RiskProfile],
    explainer: Callable[[dict], str],
    repo,
    checkpointer,
):
    """构造并编译配置建议状态图。"""

    def parse_profile(state: AdvisoryState) -> dict:
        """从完整对话历史提取风险信息。"""
        try:
            profile = profile_parser(state.get("messages", []))
        except Exception:
            return {
                "missing_fields": ["risk_tolerance", "horizon_months"],
                "messages": [
                    AIMessage(
                        content="暂时无法识别风险信息，请按「R3、12 个月、5 万元」这样的格式提供。"
                    )
                ],
            }

        updates = {}
        for field in ("risk_tolerance", "horizon_months", "amount", "goal"):
            value = getattr(profile, field)
            if value is not None:
                updates[field] = value

        # 把本次提取结果和 checkpoint 中的旧状态合并，支持多轮补充。
        merged = {**state, **updates}
        missing = [
            field
            for field in ("risk_tolerance", "horizon_months")
            if merged.get(field) is None
        ]
        return {**updates, "missing_fields": missing}

    def route_after_parse(state: AdvisoryState) -> str:
        return "clarify" if state.get("missing_fields") else "select"

    def ask_clarification(state: AdvisoryState) -> dict:
        labels = {
            "risk_tolerance": "风险承受能力（R1-R5）",
            "horizon_months": "投资期限（多少个月）",
        }
        missing = state.get("missing_fields") or ["risk_tolerance", "horizon_months"]
        question = "请补充：" + "、".join(labels[field] for field in missing) + "。"
        return {"messages": [AIMessage(content=question)]}

    def select_funds(state: AdvisoryState) -> dict:
        try:
            funds = repo.list_funds(max_risk=int(state["risk_tolerance"]))
        except Exception:
            funds = []
        return {"eligible_funds": funds}

    def route_after_select(state: AdvisoryState) -> str:
        return "build" if state.get("eligible_funds") else "error"

    def report_no_funds(state: AdvisoryState) -> dict:
        message = "当前风险等级下没有可配置的 mock 基金。"
        return {
            "final_answer": message,
            "messages": [AIMessage(content=message)],
        }

    def build_allocation_node(state: AdvisoryState) -> dict:
        items = build_allocation(
            int(state["risk_tolerance"]),
            int(state["horizon_months"]),
            state.get("eligible_funds", []),
            state.get("amount"),
        )
        return {"allocation": [item.model_dump() for item in items]}

    def explain(state: AdvisoryState) -> dict:
        payload = {
            "risk_tolerance": state["risk_tolerance"],
            "horizon_months": state["horizon_months"],
            "amount": state.get("amount"),
            "goal": state.get("goal"),
            "eligible_funds": state.get("eligible_funds", []),
            "allocation": state.get("allocation", []),
            "disclaimer": DISCLAIMER,
        }
        answer = explainer(payload)
        if DISCLAIMER not in answer:
            answer = answer.rstrip() + "\n\n" + DISCLAIMER
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    builder = StateGraph(AdvisoryState)
    builder.add_node("parse_profile", parse_profile)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("select_funds", select_funds)
    builder.add_node("report_no_funds", report_no_funds)
    builder.add_node("build_allocation", build_allocation_node)
    builder.add_node("explain", explain)

    builder.add_edge(START, "parse_profile")
    builder.add_conditional_edges(
        "parse_profile",
        route_after_parse,
        {"clarify": "ask_clarification", "select": "select_funds"},
    )
    builder.add_edge("ask_clarification", END)
    builder.add_conditional_edges(
        "select_funds",
        route_after_select,
        {"build": "build_allocation", "error": "report_no_funds"},
    )
    builder.add_edge("report_no_funds", END)
    builder.add_edge("build_allocation", "explain")
    builder.add_edge("explain", END)
    return builder.compile(checkpointer=checkpointer)


def build_default_advisory_graph(llm, repo, checkpointer):
    """用真实 DeepSeek 构造默认图。"""
    # DeepSeek 不支持默认的 response_format 结构化输出，
    # 但支持 function calling，因此显式指定该方法。
    profile_llm = llm.with_structured_output(
        RiskProfile, method="function_calling"
    )
    profile_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "从对话中提取风险承受能力、投资期限（月）、金额和投资目标。"
                "风险承受能力映射为 1-5，对应 R1-R5；未知字段返回 null。",
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def profile_parser(messages):
        return profile_llm.invoke(profile_prompt.invoke({"messages": messages}))

    def explainer(payload: dict) -> str:
        response = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "你是基金配置说明助手。请基于给定风险信息、候选基金和配置比例生成简洁说明，"
                        "不要编造数据，必须保留免责声明。"
                    )
                ),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        return response.content

    return build_advisory_graph(profile_parser, explainer, repo, checkpointer)

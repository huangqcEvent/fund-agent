"""私募 AI 专家核心状态图（阶段 4A）。"""

from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from fund_agent.domains.sales.intent import (
    build_intent_classifier,
    build_profile_parser,
)
from fund_agent.domains.sales.models import ClientProfile, IntentResult

REQUIRED_PROFILE_FIELDS = (
    "investment_amount",
    "risk_preference",
    "investment_horizon_months",
)

FIELD_LABELS = {
    "investment_amount": "计划投资金额",
    "risk_preference": "风险偏好",
    "investment_horizon_months": "投资期限（月）",
}

BRANCH_RESULTS = {
    "single_query": "已识别为单产品/公司查询，阶段 4B 将接入知识库和产品工具。",
    "compare": "已识别为多产品对比，阶段 4C 将接入并行产品查询。",
    "sales_talk": "已识别为销售话术，阶段 4C 将接入产品资料和合规话术生成。",
    "clarify": "当前问题需要补充具体产品或业务背景。",
    "other": "该问题不属于基金产品查询、对比、推荐或销售话术范围。",
}


class SalesState(TypedDict):
    """销售助手在节点之间传递的共享状态。"""

    messages: Annotated[list[AnyMessage], add_messages]
    rewritten_query: str
    current_intent: str
    current_client_profile: dict
    clarification_pending: bool
    pending_intent: str
    missing_fields: list[str]
    branch_result: str
    tool_events: list[dict]
    sources: list[dict]
    answer_instruction: str
    final_answer: str
    last_answer_summary: str


def build_sales_graph(
    classifier: Callable[[list[AnyMessage]], IntentResult],
    profile_parser: Callable[[list[AnyMessage]], ClientProfile],
    checkpointer,
    single_handler: Callable[[dict], dict] | None = None,
    compare_handler: Callable[[dict], dict] | None = None,
    recommend_handler: Callable[[dict], dict] | None = None,
    sales_handler: Callable[[dict], dict] | None = None,
):
    """构造阶段 4A 的销售助手状态图。"""

    def route_entry(state: SalesState) -> str:
        return "restore" if state.get("clarification_pending") else "new"

    def rewrite_query(state: SalesState) -> dict:
        # 4A 先做透传；4B 会替换成 LLM 问题改写。
        return {"rewritten_query": state["messages"][-1].content}

    def classify_intent(state: SalesState) -> dict:
        try:
            result = classifier(state.get("messages", []))
            intent = result.intent
        except Exception:
            intent = "clarify"
        return {"current_intent": intent}

    def restore_pending(state: SalesState) -> dict:
        return {
            "current_intent": state.get("pending_intent") or "clarify",
            "rewritten_query": state["messages"][-1].content,
        }

    def route_intent(state: SalesState) -> str:
        return state.get("current_intent") or "clarify"

    def handle_single(state: SalesState) -> dict:
        if single_handler is not None:
            return single_handler(state)
        return {"branch_result": BRANCH_RESULTS["single_query"]}

    def handle_compare(state: SalesState) -> dict:
        if compare_handler is not None:
            return compare_handler(state)
        return {"branch_result": BRANCH_RESULTS["compare"]}

    def handle_sales(state: SalesState) -> dict:
        if sales_handler is not None:
            return sales_handler(state)
        return {"branch_result": BRANCH_RESULTS["sales_talk"]}

    def handle_clarify(state: SalesState) -> dict:
        return {"branch_result": BRANCH_RESULTS["clarify"]}

    def handle_other(state: SalesState) -> dict:
        return {"branch_result": BRANCH_RESULTS["other"]}

    def handle_recommend(state: SalesState) -> dict:
        try:
            profile = profile_parser(state.get("messages", []))
        except Exception:
            profile = ClientProfile()

        # 把本轮抽取结果合并到 checkpoint 中的已有画像。
        existing = dict(state.get("current_client_profile") or {})
        for field in ClientProfile.model_fields:
            value = getattr(profile, field)
            if value is not None:
                existing[field] = value

        missing = [
            field
            for field in REQUIRED_PROFILE_FIELDS
            if existing.get(field) is None
        ]
        base = {
            "current_client_profile": existing,
            "missing_fields": missing,
            "clarification_pending": bool(missing),
            "pending_intent": "recommend" if missing else "",
            "branch_result": "" if missing else "客户画像已完整，阶段 4C 将生成产品推荐。",
        }
        if not missing and recommend_handler is not None:
            result = recommend_handler(
                {**state, "current_client_profile": existing}
            )
            return {**base, **result}
        return base

    def route_after_recommend(state: SalesState) -> str:
        return "clarify" if state.get("missing_fields") else "compose"

    def ask_clarification(state: SalesState) -> dict:
        labels = "、".join(
            FIELD_LABELS[field] for field in state.get("missing_fields", [])
        )
        question = f"为了继续推荐，请补充：{labels}。"
        return {"messages": [AIMessage(content=question)]}

    def compose_answer(state: SalesState) -> dict:
        if state.get("answer_instruction") == "direct":
            answer = state.get("branch_result", "")
        else:
            result = state.get("branch_result") or "暂未生成业务结果。"
            answer = f"处理结果：{result}\n\n（阶段 4A 核心流程演示）"
        return {"final_answer": answer}

    def summarize(state: SalesState) -> dict:
        return {"last_answer_summary": state["final_answer"][:100]}

    def final_answer(state: SalesState) -> dict:
        return {"messages": [AIMessage(content=state["final_answer"])]}

    builder = StateGraph(SalesState)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("restore_pending", restore_pending)
    builder.add_node("handle_router", lambda state: {})
    builder.add_node("handle_single", handle_single)
    builder.add_node("handle_compare", handle_compare)
    builder.add_node("handle_recommend", handle_recommend)
    builder.add_node("handle_sales", handle_sales)
    builder.add_node("handle_clarify", handle_clarify)
    builder.add_node("handle_other", handle_other)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("compose_answer", compose_answer)
    builder.add_node("summarize", summarize)
    builder.add_node("final_answer", final_answer)

    builder.add_conditional_edges(
        START,
        route_entry,
        {"new": "rewrite_query", "restore": "restore_pending"},
    )
    builder.add_edge("rewrite_query", "classify_intent")
    builder.add_edge("classify_intent", "handle_router")
    builder.add_edge("restore_pending", "handle_router")
    builder.add_conditional_edges(
        "handle_router",
        route_intent,
        {
            "single_query": "handle_single",
            "compare": "handle_compare",
            "recommend": "handle_recommend",
            "sales_talk": "handle_sales",
            "clarify": "handle_clarify",
            "other": "handle_other",
        },
    )

    for node in (
        "handle_single",
        "handle_compare",
        "handle_sales",
        "handle_clarify",
        "handle_other",
    ):
        builder.add_edge(node, "compose_answer")

    builder.add_conditional_edges(
        "handle_recommend",
        route_after_recommend,
        {"clarify": "ask_clarification", "compose": "compose_answer"},
    )
    builder.add_edge("ask_clarification", END)
    builder.add_edge("compose_answer", "summarize")
    builder.add_edge("summarize", "final_answer")
    builder.add_edge("final_answer", END)
    return builder.compile(checkpointer=checkpointer)


def build_default_sales_graph(
    llm,
    checkpointer,
    single_handler=None,
    compare_handler=None,
    recommend_handler=None,
    sales_handler=None,
):
    """用真实模型构造默认图。"""
    return build_sales_graph(
        build_intent_classifier(llm),
        build_profile_parser(llm),
        checkpointer,
        single_handler=single_handler,
        compare_handler=compare_handler,
        recommend_handler=recommend_handler,
        sales_handler=sales_handler,
    )

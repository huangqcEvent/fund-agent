"""FunctionCalling 局部推荐 Agent。"""

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from fund_agent.domains.sales.recommend import (
    risk_level_number,
    risk_limit_from_preference,
)

AGENT_SYSTEM_PROMPT = """
你是方德资产的【产品推荐分析 Agent】。
你的任务不是直接面向客户生成话术，而是基于客户画像调用产品工具，形成可验证的推荐分析。

工作规则：
1. 先使用工具获取产品列表、业绩、产品要素；不要凭空编造产品。
2. 风险匹配优先于收益，收益高但风险超限的产品不得推荐。
3. 如果客户信息不足，输出 needMoreInfo，不推荐具体产品。
4. 缺少最大回撤、流动性或收益目标时，输出 preliminary，不得使用“核心推荐”。
5. 只有硬性和软性信息都完整，才能输出 final。
6. 推荐通常不超过 3 个产品。
7. 历史业绩不代表未来表现，不承诺收益。

可用工具：
- get_product_list：按公司、策略、回撤、收益筛选产品。
- search_products：按产品名、公司、经理或策略搜索产品。
- get_product_key_elements：查询费用、锁定期、起投额和风险等级。
- get_fund_performance_data：查询近一年收益、最大回撤等业绩。
- get_product_performance_history：查询最近净值历史。
- get_manager_products：查询基金经理管理的产品。
- current_time：获取当前日期。
"""


class RecommendationItem(BaseModel):
    fund_code: str
    reason: str
    recommendation_level: Literal["初步候选", "待确认推荐", "核心推荐"]


class RecommendationResult(BaseModel):
    recommendation_mode: Literal["needMoreInfo", "preliminary", "final"]
    missing_info: list[str] = []
    clarifying_questions: list[str] = []
    recommendations: list[RecommendationItem] = []
    overall_analysis: str = ""
    compliance_note: str = ""


def _safe_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _format_metric(value, suffix: str = "%") -> str:
    number = _safe_float(value)
    return "数据暂缺" if number is None else f"{number:.1f}{suffix}"


def _score_product(value: dict) -> tuple[int, float]:
    one_year = _safe_float(value.get("one_year_return_pct"))
    drawdown = _safe_float(value.get("max_drawdown_pct"))
    complete = one_year is not None and drawdown is not None
    score = one_year + drawdown * 0.5 if complete else float("-inf")
    return (1 if complete else 0, score)


class RecommendationAgent:
    """模型选工具，代码校验事实并组装最终表格。"""

    def __init__(self, llm, tools, product_repo, knowledge_retriever, fallback_service):
        self.llm = llm
        self.tools = tools
        self.product_repo = product_repo
        self.knowledge_retriever = knowledge_retriever
        self.fallback_service = fallback_service

    def _run_tool_loop(self, state, max_steps=6):
        profile = state.get("current_client_profile") or {}
        question = (
            state["messages"][-1].content
            if state.get("messages")
            else "产品推荐"
        )
        messages = [
            SystemMessage(content=AGENT_SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(
                    {"question": question, "client_profile": profile},
                    ensure_ascii=False,
                )
            ),
        ]
        llm_with_tools = self.llm.bind_tools(self.tools)
        tool_map = {tool.name: tool for tool in self.tools}
        events = []
        draft = ""
        for _ in range(max_steps):
            response = llm_with_tools.invoke(messages)
            messages.append(response)
            if not getattr(response, "tool_calls", None):
                draft = str(response.content)
                break
            for call in response.tool_calls:
                name = call["name"]
                args = call.get("args", {})
                tool = tool_map.get(name)
                if tool is None:
                    result = {"error": "unknown_tool", "tool": name}
                else:
                    try:
                        result = tool.invoke(args)
                    except Exception as exc:
                        result = {"error": "tool_execution_failed", "message": str(exc)}
                events.append({"tool": name, "args": args, "result": result})
                messages.append(
                    ToolMessage(
                        content=json.dumps(result, ensure_ascii=False),
                        tool_call_id=call["id"],
                    )
                )
        else:
            draft = "达到最大工具调用次数，使用已有数据整理结果。"
        return profile, question, draft, events

    def _structured_result(self, profile, draft, events):
        structured = self.llm.with_structured_output(
            RecommendationResult, method="function_calling"
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "根据客户画像、工具结果和初步分析，输出结构化推荐。"
                    "只能推荐工具结果中出现过的基金代码。",
                ),
                (
                    "human",
                    "客户画像：{profile}\n工具结果：{events}\n初步分析：{draft}",
                ),
            ]
        )
        return structured.invoke(
            prompt.invoke(
                {
                    "profile": json.dumps(profile, ensure_ascii=False),
                    "events": json.dumps(events, ensure_ascii=False)[:8000],
                    "draft": draft[:4000],
                }
            )
        )

    def _validated_products(self, result, profile, events):
        limit = risk_limit_from_preference(profile.get("risk_preference"))
        allowed_codes = set()
        for event in events:
            payload = event.get("result")
            if not isinstance(payload, dict):
                continue
            if payload.get("fund_code"):
                allowed_codes.add(payload["fund_code"])
            for item in payload.get("items", []):
                if item.get("fund_code"):
                    allowed_codes.add(item["fund_code"])
        products = {}
        for item in result.recommendations:
            if item.fund_code not in allowed_codes:
                continue
            element = self.product_repo.get_product_elements(item.fund_code)
            performance = self.product_repo.get_performance(item.fund_code)
            if not element or not performance:
                continue
            risk = risk_level_number(element.get("risk_level"))
            if risk is None or risk > limit:
                continue
            products[item.fund_code] = {
                "element": element,
                "performance": performance,
                "reason": item.reason,
            }
        if not products:
            # 模型推荐无效时用确定性规则兜底，避免最终回答为空。
            fallback_items = self.product_repo.list_products(
                max_drawdown=profile.get("max_drawdown")
            )
            fallback_items = [
                item
                for item in fallback_items
                if (
                    risk_level_number(item.get("risk_level")) is not None
                    and risk_level_number(item.get("risk_level")) <= limit
                )
            ]
            fallback_items.sort(key=_score_product, reverse=True)
            for item in fallback_items[:3]:
                products[item["fund_code"]] = {
                    "element": item,
                    "performance": item,
                    "reason": "基于风险匹配和历史表现筛选",
                }
        return products, limit

    def handle_recommend(self, state):
        try:
            profile, question, draft, events = self._run_tool_loop(state)
            result = self._structured_result(profile, draft, events)
            products, limit = self._validated_products(result, profile, events)
            if not products:
                return {
                    "branch_result": (
                        "当前快照缺少可核验的风险等级或业绩数据，"
                        "暂时无法生成产品推荐。请补充产品风险等级和业绩后再试。"
                    ),
                    "answer_instruction": "direct",
                    "sources": [],
                    "tool_events": events
                    + [
                        {
                            "tool": "get_product_list",
                            "args": {"risk_limit": limit},
                        }
                    ],
                }
            preliminary = (
                result.recommendation_mode != "final"
                or any(
                    profile.get(field) is None
                    for field in ("max_drawdown", "liquidity_need", "target_return")
                )
            )
            level = "初步候选" if preliminary else "核心推荐"
            rows = []
            sources = []
            for code, item in products.items():
                element = item["element"]
                performance = item["performance"]
                rows.append(
                    f"| {element.get('display_name', code)} | {code} | "
                    f"{element.get('risk_level') or '未披露'} | "
                    f"{_format_metric(performance.get('one_year_return_pct'))} | "
                    f"{_format_metric(performance.get('max_drawdown_pct'))} | "
                    f"{item['reason']} |"
                )
                docs = self.knowledge_retriever(
                    question, fund_code=code, k=1
                )
                for doc in docs:
                    source = {
                        "title": doc.metadata.get("title"),
                        "source_type": doc.metadata.get("source_type"),
                    }
                    if source not in sources:
                        sources.append(source)
            table = (
                "| 产品 | 代码 | 风险 | 近一年收益 | 最大回撤 | 推荐理由 |\n"
                "|---|---|---|---:|---:|---|\n"
                + "\n".join(rows)
            )
            notes = []
            if result.missing_info:
                notes.append("仍需确认：" + "、".join(result.missing_info))
            elif preliminary:
                notes.append(
                    "当前为初步候选，正式推荐前仍需确认最大回撤承受能力、流动性要求和收益目标。"
                )
            answer = (
                f"根据客户画像和工具分析，给出以下{level}：\n\n"
                + table
                + ("\n\n" + "\n".join(notes) if notes else "")
                + "\n\n"
                + (result.overall_analysis or "")
                + "\n\n说明：风险匹配优先于收益，本结果不构成投资建议。"
            )
            return {
                "branch_result": answer,
                "answer_instruction": "direct",
                "sources": sources,
                "tool_events": events,
            }
        except Exception as exc:
            fallback = self.fallback_service.handle_recommend(state)
            fallback.setdefault("tool_events", []).append(
                {"tool": "recommendation_agent", "args": {}, "result": {"error": str(exc)}}
            )
            return fallback

"""合规销售话术生成服务。"""

from langchain_core.messages import HumanMessage, SystemMessage

from fund_agent.domains.sales.models import ClientProfile
from fund_agent.domains.sales.single_query import ProductQuery

SALES_SYSTEM_PROMPT = """
你是方德资产的基金销售话术助手。
请严格依据提供的产品和客户信息生成自然、专业、合规的话术。
要求：
1. 说明产品适合的客户类型和风险边界。
2. 不得承诺收益，不得使用保本、稳赚、无风险等表达。
3. 不得编造产品数据或客户信息。
4. 必须提醒历史业绩不代表未来表现。
5. 最后说明本内容仅为面试演示，不构成投资建议。
"""


def _format_pct(value) -> str:
    try:
        number = None if value is None else float(value)
    except (TypeError, ValueError):
        number = None
    return "数据暂缺" if number is None else f"{number:.1f}%"


class SalesTalkService:
    def __init__(self, product_repo, knowledge_retriever, llm, query_parser):
        self.product_repo = product_repo
        self.knowledge_retriever = knowledge_retriever
        self.llm = llm
        self.query_parser = query_parser

    def _sources(self, docs):
        seen = set()
        result = []
        for doc in docs:
            key = (doc.metadata.get("title"), doc.metadata.get("source_type"))
            if key not in seen:
                seen.add(key)
                result.append({"title": key[0], "source_type": key[1]})
        return result

    def handle_sales(self, state) -> dict:
        query = self.query_parser(state.get("messages", []))
        if not query.product_name:
            return {
                "branch_result": "请告诉我具体产品名称，以及客户的风险偏好。",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            }
        product = self.product_repo.find_by_name(query.product_name)
        if not product:
            return {
                "branch_result": f"未找到产品「{query.product_name}」的资料。",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            }
        code = product["fund_code"]
        elements = self.product_repo.get_product_elements(code)
        performance = self.product_repo.get_performance(code)
        profile = ClientProfile.model_validate(
            state.get("current_client_profile") or {}
        )
        question = (
            state["messages"][-1].content
            if state.get("messages")
            else query.product_name
        )
        docs = self.knowledge_retriever(question, fund_code=code, k=4)
        facts = {
            "product": elements,
            "performance": performance,
            "client_profile": profile.model_dump(),
            "knowledge": [doc.page_content for doc in docs],
        }
        try:
            response = self.llm.invoke(
                [
                    SystemMessage(content=SALES_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            "请基于以下事实生成销售话术：\n"
                            + str(facts)
                        )
                    ),
                ]
            )
            answer = response.content
        except Exception:
            answer = (
                f"可以这样介绍：{elements.get('display_name') or '该产品'}属于"
                f"{elements.get('strategy') or '未披露策略'}，"
                f"风险等级{elements.get('risk_level') or '未披露'}，"
                f"近一年收益{_format_pct(performance.get('one_year_return_pct'))}，"
                f"最大回撤{_format_pct(performance.get('max_drawdown_pct'))}。"
                "历史业绩不代表未来表现，请结合客户风险承受能力审慎沟通。"
            )
        if "不构成投资建议" not in answer:
            answer += "\n\n本内容仅为面试演示，不构成投资建议。"
        return {
            "branch_result": answer,
            "answer_instruction": "direct",
            "sources": self._sources(docs),
            "tool_events": [
                {"tool": "get_product_key_elements", "args": {"fund_code": code}},
                {"tool": "get_fund_performance_data", "args": {"fund_code": code}},
            ],
        }

"""单产品/公司查询服务。"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

SOURCE_LABELS = {
    "product": "产品资料",
    "manager": "管理人资料",
    "dd_notes": "尽调笔记",
}


class ProductQuery(BaseModel):
    product_name: str | None = None
    company_name: str | None = None
    is_company_query: bool = False


def build_product_query_parser(llm):
    structured = llm.with_structured_output(
        ProductQuery, method="function_calling"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "从用户问题中提取产品名称、公司名称，以及是否在询问公司/管理人。"
                "没有提到就返回 null。",
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def parse_query(messages):
        return structured.invoke(prompt.invoke({"messages": messages}))

    return parse_query


class SalesProductService:
    """用代码组装事实回答，避免模型编造产品和收益。"""

    def __init__(self, product_repo, analytics_repo, knowledge_retriever, query_parser):
        self.product_repo = product_repo
        self.analytics_repo = analytics_repo
        self.knowledge_retriever = knowledge_retriever
        self.query_parser = query_parser

    def _sources(self, docs) -> list[dict]:
        seen = set()
        sources = []
        for doc in docs:
            key = (doc.metadata.get("title"), doc.metadata.get("source_type"))
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "title": doc.metadata.get("title"),
                    "source_type": doc.metadata.get("source_type"),
                }
            )
        return sources

    def _format_sources(self, docs) -> str:
        return "；".join(
            f"{source['title']}（{SOURCE_LABELS.get(source['source_type'], source['source_type'])}）"
            for source in self._sources(docs)
        )

    def _company_answer(self, company: str, docs) -> dict:
        products = self.product_repo.list_products(company=company)
        if not products:
            answer = f"未找到公司「{company}」的产品资料。"
        else:
            lines = [f"公司：{company}", "旗下产品："]
            for item in products:
                lines.append(
                    f"- {item['display_name']}（{item['fund_code']}）："
                    f"{item['strategy']}，风险等级 {item['risk_level']}"
                )
            answer = "\n".join(lines)
        answer += "\n\n知识来源：" + self._format_sources(docs)
        return {
            "branch_result": answer,
            "answer_instruction": "direct",
            "sources": self._sources(docs),
            "tool_events": [
                {"tool": "get_product_list", "args": {"company": company}}
            ],
        }

    def _product_answer(self, product_name: str, elements: dict, performance: dict, docs) -> dict:
        amount = float(elements["min_investment"])
        answer = "\n".join(
            [
                f"产品：{elements['display_name']}（{elements['fund_code']}）",
                f"公司：{elements['company']}",
                f"基金经理：{elements.get('manager_name', '数据暂缺')}",
                f"策略：{elements['strategy']}",
                f"风险等级：{elements['risk_level']}",
                f"起投额：{amount:,.0f} 元",
                f"锁定期：{int(elements['lockup_days'])} 天；开放日：{elements['open_days']}",
                f"管理费：{float(elements['management_fee_pct']):.1f}%/年；"
                f"赎回规则：{elements['redemption_rule']}",
                f"近一年收益：{float(performance['one_year_return_pct']):.1f}%"
                f"（数据日期：{performance['nav_date']}）",
                f"成立以来收益：{float(performance['since_inception_return_pct']):.1f}%",
                f"最大回撤：{float(performance['max_drawdown_pct']):.1f}%",
                "",
                "知识来源：" + self._format_sources(docs),
                "说明：以上为本地面试演示 mock 数据，不构成投资建议。",
            ]
        )
        return {
            "branch_result": answer,
            "answer_instruction": "direct",
            "sources": self._sources(docs),
            "tool_events": [
                {"tool": "get_product_key_elements", "args": {"fund_code": elements["fund_code"]}},
                {"tool": "get_fund_performance_data", "args": {"fund_code": elements["fund_code"]}},
            ],
        }

    def handle_single(self, state) -> dict:
        """处理单产品/公司查询。"""
        query = self.query_parser(state.get("messages", []))
        if query.is_company_query and query.company_name:
            docs = self.knowledge_retriever(
                query.company_name, source_type="manager", k=4
            )
            return self._company_answer(query.company_name, docs)

        if not query.product_name:
            return {
                "branch_result": "请告诉我具体产品名称或公司名称。",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            }

        product = self.product_repo.find_by_name(query.product_name)
        if not product:
            matches = self.analytics_repo.find_funds(query.product_name)
            if len(matches) == 1:
                product = self.product_repo.get_product_elements(
                    matches[0]["fund_code"]
                )
        if not product:
            return {
                "branch_result": f"未找到产品「{query.product_name}」的资料。",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [{"tool": "get_fund_code", "args": {"fund_name": query.product_name}}],
            }

        code = product["fund_code"]
        elements = self.product_repo.get_product_elements(code)
        performance = self.product_repo.get_performance(code)
        if not elements or not performance:
            return {
                "branch_result": f"产品「{query.product_name}」的要素或业绩数据暂缺。",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            }
        docs = self.knowledge_retriever(
            query.product_name, fund_code=code, k=5
        )
        return self._product_answer(
            query.product_name, elements, performance, docs
        )

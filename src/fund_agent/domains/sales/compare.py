"""多产品对比服务。"""

from concurrent.futures import ThreadPoolExecutor

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel


class CompareQuery(BaseModel):
    product_names: list[str] = []


def build_compare_query_parser(llm):
    structured = llm.with_structured_output(
        CompareQuery, method="function_calling"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "从用户问题中提取要对比的产品名称列表。"
                "至少提取两个产品；没有就返回空列表。",
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def parse_query(messages):
        return structured.invoke(prompt.invoke({"messages": messages}))

    return parse_query


class CompareService:
    def __init__(self, product_repo, knowledge_retriever, query_parser):
        self.product_repo = product_repo
        self.knowledge_retriever = knowledge_retriever
        self.query_parser = query_parser

    def _load_product(self, name: str) -> dict:
        product = self.product_repo.find_by_name(name)
        if not product:
            return {"name": name, "error": "product_not_found"}
        code = product["fund_code"]
        return {
            "name": product["display_name"],
            "code": code,
            "elements": self.product_repo.get_product_elements(code),
            "performance": self.product_repo.get_performance(code),
        }

    def handle_compare(self, state) -> dict:
        messages = state.get("messages", [])
        question = messages[-1].content if messages else "产品对比"
        query = self.query_parser(messages)
        names = query.product_names
        if len(names) < 2:
            return {
                "branch_result": "请提供至少两个产品名称，我再帮您做对比。",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            }

        # 模拟 Dify 的并行产品查询，避免逐个串行等待。
        with ThreadPoolExecutor(max_workers=3) as pool:
            items = list(pool.map(self._load_product, names))

        rows = []
        for item in items:
            if item.get("error"):
                rows.append(f"| {item['name']} | - | 未找到 | - | - | - |")
                continue
            element = item["elements"]
            performance = item["performance"]
            rows.append(
                f"| {item['name']} | {item['code']} | {element['risk_level']} | "
                f"{float(performance['one_year_return_pct']):.1f}% | "
                f"{float(performance['max_drawdown_pct']):.1f}% | "
                f"{float(element['min_investment']):,.0f} |"
            )

        table = (
            "| 产品 | 代码 | 风险 | 近一年收益 | 最大回撤 | 起投额 |\n"
            "|---|---|---|---:|---:|---:|\n"
            + "\n".join(rows)
        )
        valid = [item for item in items if not item.get("error")]
        conclusion = ""
        if len(valid) >= 2:
            best_return = max(
                valid, key=lambda item: item["performance"]["one_year_return_pct"]
            )
            lowest_dd = max(
                valid, key=lambda item: item["performance"]["max_drawdown_pct"]
            )
            conclusion = (
                f"\n\n近一年收益较高的是{best_return['name']}，"
                f"回撤相对较小的是{lowest_dd['name']}；高收益通常伴随更高波动。"
            )

        docs = []
        for item in valid:
            docs.extend(
                self.knowledge_retriever(
                    question,
                    fund_code=item["code"],
                    k=2,
                )
            )
        sources = []
        seen = set()
        for doc in docs:
            key = (doc.metadata.get("title"), doc.metadata.get("source_type"))
            if key not in seen:
                seen.add(key)
                sources.append({"title": key[0], "source_type": key[1]})

        answer = (
            table
            + conclusion
            + "\n\n说明：本对比基于本地 mock 数据，不构成投资建议。"
        )
        return {
            "branch_result": answer,
            "answer_instruction": "direct",
            "sources": sources,
            "tool_events": [
                {"tool": "compare_products", "args": {"product_names": names}}
            ],
        }

"""销售知识库加载测试。"""

from fund_agent.domains.sales.knowledge import load_sales_documents


def test_load_sales_documents():
    docs = load_sales_documents("data/sales_knowledge")
    assert len(docs) >= 8
    assert {doc.metadata["source_type"] for doc in docs} >= {
        "product",
        "manager",
        "dd_notes",
    }
    product = next(doc for doc in docs if doc.metadata["title"] == "001234")
    assert product.metadata["fund_code"] == "001234"

"""销售产品 Repository 的单元测试。"""

from fund_agent.domains.sales.repository import SalesProductRepository


def test_sales_product_repository():
    repo = SalesProductRepository("data/market")
    item = repo.find_by_name("方德稳健增利一号")
    assert item["fund_code"] == "001234"
    assert repo.get_product_elements("001234")["min_investment"] == 1000000
    assert repo.get_performance("005678")["one_year_return_pct"] == 18.5
    assert [item["fund_code"] for item in repo.list_products(company="方德资产")] == [
        "001234",
        "005678",
        "003456",
        "006789",
    ]
    assert repo.search_products("科技")[0]["fund_code"] == "005678"
    assert repo.get_products_by_manager("张三")[0]["fund_code"] == "001234"
    history = repo.get_nav_history("001234", limit=3)
    assert [item["trade_date"] for item in history] == [
        "2026-09-18",
        "2026-10-20",
        "2026-11-20",
    ]

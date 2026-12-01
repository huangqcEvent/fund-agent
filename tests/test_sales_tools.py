"""销售产品工具测试。"""

from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository
from fund_agent.domains.sales.repository import SalesProductRepository
from fund_agent.domains.sales.tools import build_sales_tools


def test_sales_tools():
    analytics = CsvFundDataRepository("data/market")
    products = SalesProductRepository("data/market")
    tools = {
        item.name: item
        for item in build_sales_tools(
            products, analytics, lambda *args, **kwargs: []
        )
    }
    code = tools["get_fund_code"].invoke({"fund_name": "方德稳健增利一号"})
    assert code["fund_code"] == "001234"
    element = tools["get_product_key_elements"].invoke({"fund_code": "001234"})
    assert element["management_fee_pct"] == 1.0
    performance = tools["get_fund_performance_data"].invoke({"fund_code": "001234"})
    assert performance["one_year_return_pct"] == 8.2
    period = tools["get_fund_performance_over_period"].invoke(
        {"fund_code": "005678", "start_date": "2026-08-20", "end_date": "2026-11-20"}
    )
    assert period["period_return_pct"] == 16.9492
    listing = tools["get_product_list"].invoke({"company": "方德资产"})
    assert listing["count"] == 4
    search = tools["search_products"].invoke({"keyword": "科技"})
    assert search["items"][0]["fund_code"] == "005678"
    history = tools["get_product_performance_history"].invoke(
        {"fund_code": "001234", "limit": 3}
    )
    assert history["count"] == 3
    manager = tools["get_manager_products"].invoke({"manager_name": "张三"})
    assert manager["items"][0]["fund_code"] == "001234"
    company = tools["get_company_profile"].invoke(
        {"company_name": "方德资产"}
    )
    assert company["found"] is False
    people = tools["get_manager_profiles"].invoke({"manager_name": "张三"})
    assert people["count"] == 0
    documents = tools["search_fund_documents"].invoke(
        {"fund_code": "001234", "keyword": "季度"}
    )
    assert documents["count"] == 0

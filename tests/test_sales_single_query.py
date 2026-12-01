"""单产品查询服务测试。"""

from langchain_core.documents import Document

from fund_agent.domains.sales.single_query import ProductQuery, SalesProductService


class FakeProductRepo:
    def find_by_name(self, name):
        return {"fund_code": "001234", "display_name": name}

    def get_product_elements(self, code):
        return {
            "fund_code": code,
            "display_name": "方德稳健增利一号",
            "company": "方德资产",
            "manager_name": "张三",
            "strategy": "多资产复合",
            "risk_level": "R3",
            "min_investment": 1000000,
            "lockup_days": 90,
            "open_days": "每季度开放",
            "management_fee_pct": 1.0,
            "redemption_rule": "持有不满90天赎回费1%",
        }

    def get_performance(self, code):
        return {
            "nav_date": "2026-11-20",
            "one_year_return_pct": 8.2,
            "since_inception_return_pct": 5.5,
            "max_drawdown_pct": -3.5,
        }

    def list_products(self, company=None):
        return []


class FakeAnalyticsRepo:
    def find_funds(self, name):
        return []


def test_single_query_returns_facts_and_sources():
    service = SalesProductService(
        FakeProductRepo(),
        FakeAnalyticsRepo(),
        lambda *args, **kwargs: [
            Document(
                page_content="产品资料",
                metadata={"title": "001234", "source_type": "product"},
            )
        ],
        lambda messages: ProductQuery(product_name="方德稳健增利一号"),
    )
    result = service.handle_single({"messages": [], "current_client_profile": {}})
    assert "管理费：1.0%/年" in result["branch_result"]
    assert "锁定期：90 天" in result["branch_result"]
    assert "近一年收益：8.2%" in result["branch_result"]
    assert "基金经理：张三" in result["branch_result"]
    assert result["sources"][0]["title"] == "001234"


def test_single_query_handles_missing_uat_sales_elements():
    """UAT 产品缺少销售要素时，单产品查询不能抛 500。"""

    class UatProductRepo(FakeProductRepo):
        def get_product_elements(self, code):
            return {
                "fund_code": code,
                "display_name": "国盛资管安心5号",
                "company": "国盛证券资产管理有限公司",
                "manager_name": "",
                "strategy": "未披露",
                "risk_level": "未披露",
                "min_investment": None,
                "lockup_days": None,
                "open_days": None,
                "management_fee_pct": None,
                "redemption_rule": None,
            }

        def get_performance(self, code):
            return {
                "nav_date": "2024-09-30",
                "one_year_return_pct": None,
                "since_inception_return_pct": None,
                "max_drawdown_pct": None,
            }

    service = SalesProductService(
        UatProductRepo(),
        FakeAnalyticsRepo(),
        lambda *args, **kwargs: [],
        lambda messages: ProductQuery(product_name="国盛资管安心5号"),
    )

    result = service.handle_single({"messages": [], "current_client_profile": {}})

    assert "起投额：数据暂缺" in result["branch_result"]
    assert "基金经理：数据暂缺" in result["branch_result"]
    assert "管理费：数据暂缺" in result["branch_result"]
    assert "近一年收益：数据暂缺" in result["branch_result"]
    assert "最大回撤：数据暂缺" in result["branch_result"]

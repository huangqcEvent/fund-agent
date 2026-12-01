"""销售话术服务测试。"""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from fund_agent.domains.sales.sales_talk import SalesTalkService
from fund_agent.domains.sales.single_query import ProductQuery


class FakeProductRepo:
    def find_by_name(self, name):
        return {
            "fund_code": "001234",
            "display_name": "方德稳健增利一号",
        }

    def get_product_elements(self, code):
        return {
            "display_name": "方德稳健增利一号",
            "strategy": "多资产复合",
            "risk_level": "R3",
        }

    def get_performance(self, code):
        return {
            "one_year_return_pct": 8.2,
            "max_drawdown_pct": -3.5,
        }


class FakeLLM:
    def invoke(self, messages):
        return AIMessage(content="这是合规销售话术，历史业绩不代表未来表现。")


def test_sales_talk_service():
    service = SalesTalkService(
        FakeProductRepo(),
        lambda *args, **kwargs: [
            Document(
                page_content="产品要点",
                metadata={"title": "001234", "source_type": "product"},
            )
        ],
        FakeLLM(),
        lambda messages: ProductQuery(product_name="方德稳健增利一号"),
    )
    result = service.handle_sales(
        {
            "messages": [],
            "current_client_profile": {"risk_preference": "稳健"},
        }
    )
    assert "合规销售话术" in result["branch_result"]
    assert "不构成投资建议" in result["branch_result"]
    assert result["sources"][0]["title"] == "001234"


class UatMissingMetricRepository(FakeProductRepo):
    def get_product_elements(self, code):
        return {
            "display_name": "易同精选十二期1号",
            "strategy": "未披露",
            "risk_level": "未披露",
        }

    def get_performance(self, code):
        return {
            "one_year_return_pct": None,
            "max_drawdown_pct": None,
        }


class FailingLLM:
    def invoke(self, messages):
        raise RuntimeError("model unavailable")


def test_sales_talk_fallback_handles_missing_uat_metrics():
    """模型失败且 UAT 指标为空时，fallback 话术不能再次抛异常。"""
    service = SalesTalkService(
        UatMissingMetricRepository(),
        lambda *args, **kwargs: [],
        FailingLLM(),
        lambda messages: ProductQuery(product_name="SQR531"),
    )

    result = service.handle_sales(
        {
            "messages": [],
            "current_client_profile": {"risk_preference": "R5"},
        }
    )

    assert "近一年收益数据暂缺" in result["branch_result"]
    assert "最大回撤数据暂缺" in result["branch_result"]

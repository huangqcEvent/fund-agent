"""销售助手产品工具。"""

from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from fund_agent.domains.analytics.metrics import calculate_performance


class FundNameArgs(BaseModel):
    fund_name: str = Field(description="产品名称、简称或基金代码")


class FundCodeArgs(BaseModel):
    fund_code: str = Field(description="六位基金代码")


class PeriodArgs(FundCodeArgs):
    start_date: str = Field(description="开始日期 YYYY-MM-DD")
    end_date: str = Field(description="结束日期 YYYY-MM-DD")


class ProductListArgs(BaseModel):
    company: str | None = None
    strategy: str | None = None
    max_drawdown: float | None = None
    min_one_year_return: float | None = None


class SearchProductsArgs(BaseModel):
    keyword: str = Field(description="产品名、公司、经理或策略关键词")


class HistoryArgs(FundCodeArgs):
    limit: int = Field(default=20, ge=1, le=100, description="返回最近 N 条净值")


class ManagerArgs(BaseModel):
    manager_name: str = Field(description="基金经理姓名")


class CompanyArgs(BaseModel):
    company_name: str = Field(description="基金管理人公司名称或登记编号")


class DocumentSearchArgs(FundCodeArgs):
    keyword: str | None = Field(default=None, description="文档标题或备注关键词")
    limit: int = Field(default=10, ge=1, le=50, description="最多返回文档数")


def build_sales_tools(product_repo, analytics_repo, knowledge_retriever) -> list[BaseTool]:
    """构造私募销售场景的工具集。"""

    @tool("current_time")
    def current_time() -> dict:
        """获取当前日期，必须用于解释近一年、今年以来等时间口径。"""
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        return {"date": now.strftime("%Y-%m-%d"), "timezone": "Asia/Shanghai"}

    @tool("get_fund_code", args_schema=FundNameArgs)
    def get_fund_code(fund_name: str) -> dict:
        """根据产品名称、简称或代码查询唯一基金代码。"""
        product = product_repo.find_by_name(fund_name)
        if product:
            return {
                "matched": True,
                "fund_code": product["fund_code"],
                "display_name": product["display_name"],
            }
        matches = analytics_repo.find_funds(fund_name)
        if len(matches) == 1:
            return {
                "matched": True,
                "fund_code": matches[0]["fund_code"],
                "display_name": matches[0]["short_name"],
            }
        return {"matched": False, "candidates": matches}

    @tool("get_product_key_elements", args_schema=FundCodeArgs)
    def get_product_key_elements(fund_code: str) -> dict:
        """查询费用、起投额、锁定期、开放日和风险等级。"""
        item = product_repo.get_product_elements(fund_code)
        return item or {"error": "product_not_found", "fund_code": fund_code}

    @tool("get_fund_performance_data", args_schema=FundCodeArgs)
    def get_fund_performance_data(fund_code: str) -> dict:
        """查询产品基本业绩、净值、最大回撤和风险指标。"""
        item = product_repo.get_performance(fund_code)
        return item or {"error": "performance_not_found", "fund_code": fund_code}

    @tool("get_fund_performance_over_period", args_schema=PeriodArgs)
    def get_fund_performance_over_period(
        fund_code: str, start_date: str, end_date: str
    ) -> dict:
        """计算指定区间收益率和最大回撤。"""
        rows = analytics_repo.get_nav_history(fund_code, start_date, end_date)
        result = calculate_performance(rows)
        result["fund_code"] = fund_code
        return result

    @tool("get_product_list", args_schema=ProductListArgs)
    def get_product_list(
        company: str | None = None,
        strategy: str | None = None,
        max_drawdown: float | None = None,
        min_one_year_return: float | None = None,
    ) -> dict:
        """按公司和指标筛选产品列表。"""
        items = product_repo.list_products(
            company=company,
            strategy=strategy,
            max_drawdown=max_drawdown,
            min_one_year_return=min_one_year_return,
        )
        return {"count": len(items), "items": items}

    @tool("search_products", args_schema=SearchProductsArgs)
    def search_products(keyword: str) -> dict:
        """按产品名、公司、经理或策略关键词搜索产品。"""
        items = product_repo.search_products(keyword)
        return {"keyword": keyword, "count": len(items), "items": items}

    @tool("get_product_performance_history", args_schema=HistoryArgs)
    def get_product_performance_history(fund_code: str, limit: int = 20) -> dict:
        """查询产品最近 N 条净值历史，用于观察趋势。"""
        rows = product_repo.get_nav_history(fund_code, limit)
        return {"fund_code": fund_code, "count": len(rows), "history": rows}

    @tool("get_manager_products", args_schema=ManagerArgs)
    def get_manager_products(manager_name: str) -> dict:
        """查询某位基金经理管理的产品。"""
        items = product_repo.get_products_by_manager(manager_name)
        return {"manager_name": manager_name, "count": len(items), "items": items}

    @tool("get_company_profile", args_schema=CompanyArgs)
    def get_company_profile(company_name: str) -> dict:
        """查询基金管理人公司的登记、规模、简介和投资理念。"""
        item = product_repo.get_company_profile(company_name)
        return {
            "company_name": company_name,
            "found": item is not None,
            "profile": item,
        }

    @tool("get_manager_profiles", args_schema=ManagerArgs)
    def get_manager_profiles(manager_name: str) -> dict:
        """查询基金经理个人简介、所属管理人和从业资格。"""
        items = product_repo.get_manager_profiles(manager_name)
        return {"manager_name": manager_name, "count": len(items), "items": items}

    @tool("search_fund_documents", args_schema=DocumentSearchArgs)
    def search_fund_documents(
        fund_code: str,
        keyword: str | None = None,
        limit: int = 10,
    ) -> dict:
        """查询基金公告、策略跟踪、基本介绍和尽调笔记的元数据。"""
        items = product_repo.search_fund_documents(
            fund_code,
            keyword=keyword,
            limit=limit,
        )
        return {
            "fund_code": fund_code,
            "keyword": keyword,
            "count": len(items),
            "items": items,
        }

    return [
        current_time,
        get_fund_code,
        get_product_key_elements,
        get_fund_performance_data,
        get_fund_performance_over_period,
        get_product_list,
        search_products,
        get_product_performance_history,
        get_manager_products,
        get_company_profile,
        get_manager_profiles,
        search_fund_documents,
    ]

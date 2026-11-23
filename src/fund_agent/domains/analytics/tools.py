"""把基金数据能力包装成 LangChain Tool。

Tool 可以理解为「带参数说明的 Service 方法」：
模型需要知道工具名、用途和参数，才能决定什么时候调用。
"""

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from fund_agent.domains.analytics.metrics import calculate_performance
from fund_agent.domains.analytics.repository import FundDataRepository


class FundCodeArgs(BaseModel):
    """基金代码参数，类似 Java 的 DTO。"""

    fund_code: str = Field(description="基金代码或名称，例如 005678 或 示例基金B")


class DateRangeArgs(FundCodeArgs):
    """带日期区间的参数。"""

    start_date: str = Field(description="开始日期，格式 YYYY-MM-DD")
    end_date: str = Field(description="结束日期，格式 YYYY-MM-DD")


class HoldingsArgs(FundCodeArgs):
    """持仓查询参数。"""

    report_date: str | None = Field(
        default=None, description="报告期 YYYY-MM-DD；不传则使用最新一期"
    )
    top_n: int = Field(default=10, ge=1, le=10, description="返回前 N 大持仓")


def build_tools(repo: FundDataRepository) -> list[BaseTool]:
    """根据 Repository 构造一组工具。"""

    def resolve_code(query: str) -> tuple[str | None, str, list[dict]]:
        """把用户输入的代码/名称解析成唯一基金代码。"""
        query = query.strip()
        if repo.get_fund_profile(query) is not None:
            return query, "", []
        matches = repo.find_funds(query)
        if len(matches) == 1:
            return matches[0]["fund_code"], "", matches
        if len(matches) > 1:
            return None, "ambiguous_fund", matches
        return None, "fund_not_found", []

    @tool("get_fund_profile", args_schema=FundCodeArgs)
    def get_fund_profile(fund_code: str) -> dict:
        """查询基金基本信息，包括类型、风险等级和基金经理。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        profile = repo.get_fund_profile(fund_code)
        if profile is None:
            return {"error": "fund_not_found", "fund_code": fund_code}
        return profile

    @tool("get_nav_history", args_schema=DateRangeArgs)
    def get_nav_history(fund_code: str, start_date: str, end_date: str) -> dict:
        """查询基金在指定日期区间内的历史净值。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        rows = repo.get_nav_history(fund_code, start_date, end_date)
        if not rows:
            return {
                "error": "no_nav_data",
                "fund_code": fund_code,
                "start_date": start_date,
                "end_date": end_date,
            }
        return {
            "fund_code": fund_code,
            "start_date": start_date,
            "end_date": end_date,
            "nav": rows,
        }

    @tool("calculate_period_return", args_schema=DateRangeArgs)
    def calculate_period_return(
        fund_code: str, start_date: str, end_date: str
    ) -> dict:
        """计算基金指定区间的收益率与最大回撤，回答收益类问题优先使用本工具。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        rows = repo.get_nav_history(fund_code, start_date, end_date)
        result = calculate_performance(rows)
        result["fund_code"] = fund_code
        return result

    @tool("get_top_holdings", args_schema=HoldingsArgs)
    def get_top_holdings(
        fund_code: str, report_date: str | None = None, top_n: int = 10
    ) -> dict:
        """查询基金指定报告期的前 N 大持仓，并汇总这些持仓的权重合计。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        rows = repo.get_top_holdings(fund_code, report_date, top_n)
        if not rows:
            return {"error": "no_holdings_data", "fund_code": fund_code}
        total = round(sum(row["weight_pct"] for row in rows), 2)
        return {
            "fund_code": fund_code,
            "report_date": rows[0]["report_date"],
            "holdings": rows,
            "total_weight_pct": total,
        }

    return [
        get_fund_profile,
        get_nav_history,
        calculate_period_return,
        get_top_holdings,
    ]

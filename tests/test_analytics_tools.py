"""分析工具的单元测试。"""

from fund_agent.domains.analytics.tools import build_tools


class FakeRepo:
    """固定返回值的 Repository，用于离线测试工具。"""

    def get_fund_profile(self, fund_code):
        if fund_code != "001234":
            return None
        return {"fund_code": "001234", "fund_name": "示例基金A", "risk_level": "R3"}

    def find_funds(self, keyword):
        if keyword in {"001234", "示例基金A"}:
            return [
                {
                    "fund_code": "001234",
                    "fund_name": "示例基金A",
                    "short_name": "示例基金A",
                }
            ]
        return []

    def get_nav_history(self, fund_code, start_date, end_date):
        return [
            {"trade_date": "2026-08-20", "nav": 1.18},
            {"trade_date": "2026-11-20", "nav": 1.38},
        ]

    def get_top_holdings(self, fund_code, report_date=None, top_n=10):
        return [
            {
                "report_date": "2026-09-30",
                "rank": 1,
                "stock_code": "600519",
                "stock_name": "贵州茅台",
                "weight_pct": 4.2,
                "industry": "食品饮料",
            }
        ]


def test_build_tools_and_invoke():
    """四个工具应可构造，并能返回预期结果。"""
    tools = {tool.name: tool for tool in build_tools(FakeRepo())}
    assert set(tools) == {
        "get_fund_profile",
        "get_nav_history",
        "calculate_period_return",
        "get_top_holdings",
    }

    profile = tools["get_fund_profile"].invoke({"fund_code": "001234"})
    assert profile["fund_name"] == "示例基金A"

    performance = tools["calculate_period_return"].invoke(
        {"fund_code": "001234", "start_date": "2026-08-20", "end_date": "2026-11-20"}
    )
    assert performance["period_return_pct"] == 16.9492

    holdings = tools["get_top_holdings"].invoke(
        {"fund_code": "001234", "report_date": None, "top_n": 10}
    )
    assert holdings["total_weight_pct"] == 4.2


def test_tool_error_for_unknown_fund():
    """不存在的基金代码应返回结构化错误。"""
    tools = {tool.name: tool for tool in build_tools(FakeRepo())}
    result = tools["get_fund_profile"].invoke({"fund_code": "999999"})
    assert result["error"] == "fund_not_found"


def test_tool_resolves_fund_name():
    """工具应接受基金短名，并解析成基金代码。"""
    tools = {tool.name: tool for tool in build_tools(FakeRepo())}
    result = tools["calculate_period_return"].invoke(
        {
            "fund_code": "示例基金A",
            "start_date": "2026-08-20",
            "end_date": "2026-11-20",
        }
    )
    assert result["fund_code"] == "001234"

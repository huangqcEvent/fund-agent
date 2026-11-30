"""CSV Repository 的单元测试。"""

from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository


def _write_csv(path, text):
    path.write_text(text, encoding="utf-8")


def test_csv_repository(tmp_path):
    """应能按基金、日期区间和报告期正确过滤数据。"""
    _write_csv(
        tmp_path / "fund_profiles.csv",
        "fund_code,fund_name,short_name,fund_type,risk_level,manager,inception_date\n"
        "001234,示例基金A,示例基金A,混合型,R3,张三,2020-03-18\n"
        "005678,示例基金B,示例基金B,股票型,R4,李四,2021-06-01\n",
    )
    _write_csv(
        tmp_path / "nav_history.csv",
        "fund_code,trade_date,nav,accumulated_nav\n"
        "001234,2026-08-20,1.18,1.18\n"
        "001234,2026-09-18,1.30,1.30\n"
        "001234,2026-11-20,1.38,1.38\n",
    )
    _write_csv(
        tmp_path / "holdings.csv",
        "fund_code,report_date,rank,stock_code,stock_name,weight_pct,industry\n"
        "001234,2026-06-30,1,600519,贵州茅台,4.0,食品饮料\n"
        "001234,2026-09-30,1,600519,贵州茅台,4.2,食品饮料\n"
        "001234,2026-09-30,2,300750,宁德时代,3.8,新能源\n",
    )

    repo = CsvFundDataRepository(tmp_path)
    assert repo.get_fund_profile("001234")["fund_name"] == "示例基金A"
    assert repo.get_fund_profile("999999") is None
    assert repo.find_funds("示例基金A")[0]["fund_code"] == "001234"
    assert [f["fund_code"] for f in repo.list_funds(3)] == ["001234"]
    assert len(repo.list_funds(None)) == 2
    nav = repo.get_nav_history("001234", "2026-09-01", "2026-11-30")
    assert [row["nav"] for row in nav] == [1.3, 1.38]
    holdings = repo.get_top_holdings("001234", None, 1)
    assert holdings[0]["report_date"] == "2026-09-30"
    assert holdings[0]["stock_name"] == "贵州茅台"

"""PostgreSQL 销售 Repository 集成测试。"""

import pytest

from fund_agent.config import get_settings
from fund_agent.domains.sales.db_repository import PostgresSalesProductRepository


def test_postgres_repository_if_available():
    repo = PostgresSalesProductRepository(get_settings().database_url)
    try:
        repo.ping()
    except Exception:
        pytest.skip("PostgreSQL not available")

    product = repo.find_by_name("方德稳健增利一号")
    assert product["fund_code"] == "001234"
    assert product["manager_name"] == "张三"
    assert repo.search_products("科技")[0]["fund_code"] == "005678"
    assert repo.get_products_by_manager("张三")[0]["fund_code"] == "001234"
    history = repo.get_nav_history("001234", limit=3)
    assert len(history) == 3
    assert history[-1]["trade_date"] == "2026-11-20"

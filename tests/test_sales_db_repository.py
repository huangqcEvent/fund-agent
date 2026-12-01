"""PostgreSQL 销售 Repository 集成测试。"""

import uuid
from types import SimpleNamespace

import psycopg
import pytest
from psycopg import sql

from fund_agent.config import get_settings
from fund_agent.domains.sales.data_source import build_product_repository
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


def test_postgres_repository_rejects_unsafe_schema():
    """schema 会进入连接 search_path，不能接受 SQL 片段。"""
    with pytest.raises(ValueError, match="invalid PostgreSQL schema"):
        PostgresSalesProductRepository(
            "postgresql://postgres:postgres@localhost/fund_agent",
            schema="public; DROP SCHEMA public",
        )


def test_postgres_repository_uses_configured_schema():
    """配置快照 schema 后，查询不能落到 public 的同名表。"""
    settings = get_settings()
    database_url = settings.database_url.replace(
        "postgresql+psycopg://", "postgresql://"
    )
    try:
        conn = psycopg.connect(database_url, connect_timeout=5)
    except Exception:
        pytest.skip("PostgreSQL not available")

    schema = f"test_sales_{uuid.uuid4().hex[:10]}"
    try:
        with conn:
            conn.execute(
                sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
            )
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE {}.sales_product_elements (
                        fund_code TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL
                    )
                    """
                ).format(sql.Identifier(schema))
            )
            conn.execute(
                sql.SQL(
                    """
                    INSERT INTO {}.sales_product_elements
                        (fund_code, display_name)
                    VALUES (%s, %s)
                    """
                ).format(sql.Identifier(schema)),
                ("SNAP01", "仅存在于快照的产品"),
            )

        repo = PostgresSalesProductRepository(database_url, schema=schema)
        product = repo.find_by_name("仅存在于快照的产品")

        assert product["fund_code"] == "SNAP01"
    finally:
        conn.close()
        with psycopg.connect(database_url, connect_timeout=5) as cleanup:
            cleanup.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


def test_product_repository_factory_uses_sales_schema():
    """数据源工厂必须把 SALES_SCHEMA 传给 PostgreSQL Repository。"""
    settings = SimpleNamespace(
        sales_data_source="postgres",
        database_url=get_settings().database_url,
        sales_schema="uat_snapshot",
        market_data_dir="data/market",
    )

    repo, source = build_product_repository(settings)

    assert source == "postgres"
    assert repo.schema == "uat_snapshot"

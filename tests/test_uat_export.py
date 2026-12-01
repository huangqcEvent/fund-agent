"""UAT 快照映射的单元测试。"""

from datetime import date
from decimal import Decimal
import os
import uuid

import psycopg
import pymysql
import pytest
from psycopg import sql

from fund_agent.config import get_settings
from fund_agent.domains.sales.db_repository import PostgresSalesProductRepository
from fund_agent.uat_export import (
    export_uat_to_postgres,
    map_company_row,
    map_document_row,
    map_nav_row,
    map_performance_row,
    map_person_row,
    map_product_row,
    parse_mysql_url,
    read_uat_snapshot,
    write_uat_snapshot,
)


def _skip_if_uat_unreachable(exc: pymysql.err.OperationalError) -> None:
    """UAT 网络超时只跳过外部集成测试；认证或 SQL 错误仍应失败。"""
    if exc.args and exc.args[0] in {2002, 2003}:
        pytest.skip(f"UAT MySQL unavailable: {exc.args[1]}")
    raise exc


def test_parse_mysql_url():
    """连接串中的密码和库名必须被正确拆解，供 PyMySQL 使用。"""
    result = parse_mysql_url(
        "mysql://uat_user:p%40ss@db.example.com:3307/j3db"
        "?charset=utf8mb4&ssl_disabled=true"
    )

    assert result == {
        "host": "db.example.com",
        "port": 3307,
        "user": "uat_user",
        "password": "p@ss",
        "database": "j3db",
        "charset": "utf8mb4",
        "ssl_disabled": True,
    }


def test_map_product_row_keeps_company_and_person_managers_separate():
    """UAT manager_name 是管理人公司，基金经理来自人员关系表。"""
    product = map_product_row(
        {
            "fund_code": "SEY507",
            "fund_name": "展弘稳进1号8期",
            "manager_code": "M001",
            "manager_name": "上海展弘投资管理有限公司",
            "manager_person_names": "张三、李四",
            "strategy_name": "股票多头",
            "risk_level_code": 4,
        }
    )

    assert product["company"] == "上海展弘投资管理有限公司"
    assert product["manager_name"] == "张三、李四"
    assert product["strategy"] == "股票多头"
    assert product["risk_level"] == "R4"
    assert product["management_fee_pct"] is None
    assert product["is_main"] == 1


def test_map_product_row_treats_zero_strategy_id_as_unknown():
    """UAT 的 strategy_id=0 是未分类占位值，不应原样展示给用户。"""
    product = map_product_row(
        {
            "fund_code": "SQR531",
            "fund_name": "易同精选十二期1号",
            "strategy_name": None,
            "strategy_id": "0",
        }
    )

    assert product["strategy"] == "未披露"


def test_map_performance_row_normalizes_dates_and_drawdown():
    """快照业绩日期应统一为 date，回撤统一保存为负数。"""
    performance = map_performance_row(
        {
            "fund_code": "SEY507",
            "nav_date": "20240930",
            "nav": Decimal("1.2345"),
            "total_nav": Decimal("1.4567"),
            "p_week": Decimal("0.7"),
            "p_one_month": Decimal("1.2"),
            "p_three_month": Decimal("2.3"),
            "p_six_month": Decimal("3.8"),
            "p_one_year": Decimal("8.2"),
            "p_since_start": Decimal("5.5"),
            "m_since_start": Decimal("12.5"),
            "s_one_year": Decimal("1.1"),
            "c_one_year": Decimal("1.85"),
            "v_one_year": Decimal("18.0"),
        }
    )

    assert performance["nav_date"] == date(2024, 9, 30)
    assert performance["max_drawdown_pct"] == Decimal("-12.5")
    assert performance["one_year_return_pct"] == Decimal("8.2")


def test_map_nav_row_uses_accumulated_nav():
    """净值历史应把单位净值和累计净值放在正确字段。"""
    nav = map_nav_row(
        {
            "fundcode": "SEY507",
            "nav_date": date(2024, 9, 30),
            "nav_unit_value": Decimal("1.2345"),
            "nav_value": Decimal("1.4567"),
        }
    )

    assert nav == {
        "fund_code": "SEY507",
        "trade_date": date(2024, 9, 30),
        "nav": Decimal("1.2345"),
        "accumulated_nav": Decimal("1.4567"),
    }


def test_map_company_and_person_profiles():
    """管理人公司与基金经理是两类实体，字段不能混用。"""
    company = map_company_row(
        {
            "manager_code": "M001",
            "manager_name": "上海展弘投资管理有限公司",
            "manager_short_name": "展弘投资",
            "registration_no": "P1000001",
            "register_address": "上海",
            "office_address": "上海浦东",
            "management_scale": "50-100亿",
            "company_profile": "量化投资",
            "invest_philosophy": "稳健",
            "company_website": "https://example.com",
            "last_update_time": "2024-09-30 10:00:00",
        }
    )
    person = map_person_row(
        {
            "manager_person_id": 7,
            "person_name": "张三",
            "personal_info": "十年从业经验",
            "fund_certificate": "是",
            "manager_code": "M001",
            "company_name": "上海展弘投资管理有限公司",
        }
    )

    assert company["manager_code"] == "M001"
    assert company["company_name"] == "上海展弘投资管理有限公司"
    assert person["manager_person_id"] == 7
    assert person["person_name"] == "张三"


def test_map_document_row_preserves_fund_association():
    """同一份文档关联不同基金时必须保留 fund_code 作为联合键。"""
    document = map_document_row(
        {
            "id": "DOC-1",
            "fund_code": "SEY507",
            "file_name": "尽调报告.pdf",
            "file_type": "pdf",
            "file_url": "/documents/1.pdf",
            "documents_title": "2024年尽调报告",
            "documents_type": 3,
            "documents_comment": "季度更新",
            "documents_date": "2024-09-30 09:00:00",
        }
    )

    assert document["document_id"] == "DOC-1"
    assert document["fund_code"] == "SEY507"
    assert document["documents_type"] == 3


def test_write_uat_snapshot_is_idempotent_and_readable():
    """重复导入不应复制产品、业绩或净值，而且 Repository 能切换到快照。"""
    database_url = get_settings().database_url.replace(
        "postgresql+psycopg://", "postgresql://"
    )
    try:
        psycopg.connect(database_url, connect_timeout=5).close()
    except Exception:
        pytest.skip("PostgreSQL not available")

    schema = f"test_uat_snapshot_{uuid.uuid4().hex[:8]}"
    records = {
        "products": [
            map_product_row(
                {
                    "fund_code": "SEY507",
                    "fund_name": "展弘稳进1号8期",
                    "manager_code": "M001",
                    "manager_name": "上海展弘投资管理有限公司",
                    "manager_person_names": "张三",
                    "strategy_name": "股票多头",
                    "risk_level_code": 4,
                }
            )
        ],
        "performances": [
            map_performance_row(
                {
                    "fund_code": "SEY507",
                    "nav_date": "20240930",
                    "nav": Decimal("1.2345"),
                    "total_nav": Decimal("1.4567"),
                    "p_one_year": Decimal("8.2"),
                    "p_since_start": Decimal("5.5"),
                    "m_since_start": Decimal("12.5"),
                    "s_one_year": Decimal("1.1"),
                    "c_one_year": Decimal("1.85"),
                    "v_one_year": Decimal("18.0"),
                }
            )
        ],
        "nav_history": [
            map_nav_row(
                {
                    "fundcode": "SEY507",
                    "nav_date": date(2024, 9, 30),
                    "nav_unit_value": Decimal("1.2345"),
                    "nav_value": Decimal("1.4567"),
                }
            )
        ],
        "companies": [
            map_company_row(
                {
                    "manager_code": "M001",
                    "manager_name": "上海展弘投资管理有限公司",
                    "manager_short_name": "展弘投资",
                    "company_profile": "量化投资",
                }
            )
        ],
        "people": [
            map_person_row(
                {
                    "manager_person_id": 7,
                    "person_name": "张三",
                    "personal_info": "十年从业经验",
                    "fund_certificate": "是",
                    "manager_code": "M001",
                    "company_name": "上海展弘投资管理有限公司",
                }
            )
        ],
        "documents": [
            map_document_row(
                {
                    "id": "DOC-1",
                    "fund_code": "SEY507",
                    "file_name": "尽调报告.pdf",
                    "file_type": "pdf",
                    "file_url": "/documents/1.pdf",
                    "documents_title": "2024年尽调报告",
                    "documents_type": 3,
                    "documents_comment": "季度更新",
                    "documents_date": "2024-09-30 09:00:00",
                }
            )
        ],
        "source_max_nav_date": date(2024, 9, 30),
    }

    try:
        first = write_uat_snapshot(
            database_url,
            schema,
            records,
            source_label="uat-test",
        )
        second = write_uat_snapshot(
            database_url,
            schema,
            records,
            source_label="uat-test",
        )

        assert first["products"] == 1
        assert second["products"] == 1

        repo = PostgresSalesProductRepository(database_url, schema=schema)
        product = repo.find_by_name("展弘稳进1号8期")
        performance = repo.get_performance("SEY507")
        history = repo.get_nav_history("SEY507", limit=3)
        company = repo.get_company_profile("上海展弘投资管理有限公司")
        people = repo.get_manager_profiles("张三")
        documents = repo.search_fund_documents("SEY507", keyword="尽调")

        assert product["company"] == "上海展弘投资管理有限公司"
        assert performance["max_drawdown_pct"] == -12.5
        assert history == [
            {
                "trade_date": "2024-09-30",
                "nav": 1.2345,
                "accumulated_nav": 1.4567,
            }
        ]
        assert company["manager_code"] == "M001"
        assert company["company_profile"] == "量化投资"
        assert people[0]["person_name"] == "张三"
        assert documents[0]["document_id"] == "DOC-1"

        with psycopg.connect(database_url) as conn:
            products = conn.execute(
                sql.SQL("SELECT COUNT(*) FROM {}.sales_product_elements").format(
                    sql.Identifier(schema)
                )
            ).fetchone()[0]
            batches = conn.execute(
                sql.SQL("SELECT COUNT(*) FROM {}.uat_export_batches").format(
                    sql.Identifier(schema)
                )
            ).fetchone()[0]
        assert products == 1
        assert batches == 2
    finally:
        with psycopg.connect(database_url) as cleanup:
            cleanup.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


def test_write_uat_snapshot_replaces_previous_product_set():
    """新快照不能残留上一批未选中的产品。"""
    database_url = get_settings().database_url.replace(
        "postgresql+psycopg://", "postgresql://"
    )
    try:
        psycopg.connect(database_url, connect_timeout=5).close()
    except Exception:
        pytest.skip("PostgreSQL not available")
    schema = f"test_uat_replace_{uuid.uuid4().hex[:8]}"

    def bundle(code: str, name: str) -> dict:
        return {
            "products": [
                map_product_row(
                    {
                        "fund_code": code,
                        "fund_name": name,
                        "manager_name": "测试管理人",
                    }
                )
            ],
            "performances": [],
            "nav_history": [],
            "companies": [],
            "people": [],
            "documents": [],
            "source_max_nav_date": None,
        }

    try:
        write_uat_snapshot(
            database_url,
            schema,
            bundle("OLD01", "上一批产品"),
            source_label="first",
        )
        write_uat_snapshot(
            database_url,
            schema,
            bundle("NEW01", "当前批产品"),
            source_label="second",
        )
        repo = PostgresSalesProductRepository(database_url, schema=schema)

        assert repo.find_by_name("OLD01") is None
        assert repo.find_by_name("NEW01")["display_name"] == "当前批产品"
    finally:
        with psycopg.connect(database_url) as cleanup:
            cleanup.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


def test_read_uat_snapshot_from_configured_mysql():
    """配置 UAT 连接后，应能读取一个真实产品和它的净值。"""
    uat_url = os.getenv("UAT_DATABASE_URL")
    if not uat_url:
        pytest.skip("UAT_DATABASE_URL not configured")

    try:
        records = read_uat_snapshot(uat_url, max_funds=1)
    except pymysql.err.OperationalError as exc:
        _skip_if_uat_unreachable(exc)

    assert len(records["products"]) == 1
    assert len(records["performances"]) <= 1
    assert records["nav_history"]
    fund_code = records["products"][0]["fund_code"]
    assert {row["fund_code"] for row in records["nav_history"]} == {fund_code}


def test_read_uat_snapshot_selects_same_funds_across_runs():
    """相同筛选条件必须选中同一批产品，避免并列排序导致快照漂移。"""
    uat_url = os.getenv("UAT_DATABASE_URL")
    if not uat_url:
        pytest.skip("UAT_DATABASE_URL not configured")

    try:
        first = read_uat_snapshot(uat_url, max_funds=5)
        second = read_uat_snapshot(uat_url, max_funds=5)
    except pymysql.err.OperationalError as exc:
        _skip_if_uat_unreachable(exc)

    assert [row["fund_code"] for row in first["products"]] == [
        row["fund_code"] for row in second["products"]
    ]


def test_export_uat_to_postgres_end_to_end():
    """真实 UAT 的一个产品应能导入临时 PostgreSQL schema 并查询。"""
    uat_url = os.getenv("UAT_DATABASE_URL")
    if not uat_url:
        pytest.skip("UAT_DATABASE_URL not configured")
    postgres_url = get_settings().database_url.replace(
        "postgresql+psycopg://", "postgresql://"
    )
    schema = f"test_uat_e2e_{uuid.uuid4().hex[:8]}"

    try:
        try:
            result = export_uat_to_postgres(
                uat_url,
                postgres_url,
                schema,
                max_funds=1,
                source_label="uat-e2e",
            )
        except pymysql.err.OperationalError as exc:
            _skip_if_uat_unreachable(exc)
        repo = PostgresSalesProductRepository(postgres_url, schema=schema)
        product = repo.find_by_name(result["product_codes"][0])

        assert result["products"] == 1
        assert result["nav_history"] > 0
        assert product is not None
        assert repo.get_nav_history(product["fund_code"], limit=1)
    finally:
        with psycopg.connect(postgres_url) as cleanup:
            cleanup.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )

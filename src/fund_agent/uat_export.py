"""把公司 UAT MySQL 数据导出为本地 PostgreSQL 快照。"""

import argparse
from datetime import date, datetime
from decimal import Decimal
import re
from urllib.parse import parse_qs, unquote, urlsplit

import psycopg
import pymysql
from psycopg import sql
from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import PROJECT_ROOT, get_settings


def parse_mysql_url(database_url: str) -> dict:
    """把 mysql:// DSN 拆成 PyMySQL 连接参数。"""
    parsed = urlsplit(database_url)
    if parsed.scheme not in {"mysql", "mysql+pymysql"}:
        raise ValueError("UAT_DATABASE_URL must use mysql://")
    if not parsed.hostname or not parsed.path.strip("/"):
        raise ValueError("UAT_DATABASE_URL must include host and database")

    query = parse_qs(parsed.query)
    ssl_disabled = query.get("ssl_disabled", ["false"])[-1].lower() in {
        "1",
        "true",
        "yes",
    }
    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "database": unquote(parsed.path.strip("/")),
        "charset": query.get("charset", ["utf8mb4"])[-1],
        "ssl_disabled": ssl_disabled,
    }


def normalize_nav_date(value) -> date | None:
    """兼容 UAT 的 YYYYMMDD 字符串、ISO 字符串和 date 类型。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unsupported UAT date: {value!r}")


def _decimal(value) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def map_product_row(row: dict) -> dict:
    """把 UAT 产品主档映射到销售 Agent 的统一产品结构。"""
    risk_code = row.get("risk_level_code")
    risk_level = f"R{risk_code}" if risk_code is not None else "未披露"
    strategy_name = row.get("strategy_name")
    strategy_id = row.get("strategy_id")
    if strategy_name is None or str(strategy_name).strip() in {"", "0"}:
        strategy = strategy_id
    else:
        strategy = strategy_name
    if strategy is None or str(strategy).strip() in {"", "0"}:
        strategy = "未披露"
    return {
        "fund_code": str(row["fund_code"]),
        "display_name": row.get("fund_name") or str(row["fund_code"]),
        "company": row.get("manager_name") or "未披露",
        "manager_name": row.get("manager_person_names") or "",
        "strategy": strategy,
        "risk_level": risk_level,
        # 以下销售要素不在 UAT 产品主档中，保留为空而不是编造。
        "min_investment": None,
        "lockup_days": None,
        "open_days": None,
        "management_fee_pct": None,
        "redemption_rule": None,
        "warning_line_pct": None,
        "stop_line_pct": None,
        "is_main": 1,
    }


def map_performance_row(row: dict) -> dict:
    """把 UAT 业绩指标映射到现有销售 Repository 的字段。"""
    drawdown = _decimal(row.get("m_since_start"))
    if drawdown is not None:
        # 前端统一用负数表达回撤，避免 UAT 不同表正负号不一致。
        drawdown = -abs(drawdown)
    return {
        "fund_code": str(row["fund_code"]),
        "nav_date": normalize_nav_date(row.get("nav_date")),
        "nav": _decimal(row.get("nav")),
        "adjusted_nav": _decimal(row.get("total_nav")),
        "one_week_return_pct": _decimal(row.get("p_week")),
        "one_month_return_pct": _decimal(row.get("p_one_month")),
        "three_month_return_pct": _decimal(row.get("p_three_month")),
        "six_month_return_pct": _decimal(row.get("p_six_month")),
        "one_year_return_pct": _decimal(row.get("p_one_year")),
        "since_inception_return_pct": _decimal(row.get("p_since_start")),
        "max_drawdown_pct": drawdown,
        "sharpe": _decimal(row.get("s_one_year")),
        "calmar": _decimal(row.get("c_one_year")),
        "volatility_pct": _decimal(row.get("v_one_year")),
    }


def map_nav_row(row: dict) -> dict:
    """把 UAT 每日净值映射到快照净值表。"""
    return {
        "fund_code": str(row["fundcode"]),
        "trade_date": normalize_nav_date(row.get("nav_date")),
        "nav": _decimal(row.get("nav_unit_value")),
        "accumulated_nav": _decimal(row.get("nav_value")),
    }


def map_company_row(row: dict) -> dict:
    """映射基金管理人公司资料。"""
    return {
        "manager_code": str(row["manager_code"]),
        "company_name": row.get("manager_name") or "未披露",
        "manager_short_name": row.get("manager_short_name"),
        "register_no": row.get("registration_no"),
        "register_address": row.get("register_address"),
        "office_address": row.get("office_address"),
        "management_scale": row.get("management_scale"),
        "company_profile": row.get("company_profile"),
        "invest_philosophy": row.get("invest_philosophy"),
        "company_website": row.get("company_website"),
        "last_update_time": row.get("last_update_time"),
    }


def map_person_row(row: dict) -> dict:
    """映射基金经理个人资料。"""
    return {
        "manager_person_id": int(row["manager_person_id"]),
        "person_name": row.get("person_name") or "未披露",
        "personal_info": row.get("personal_info"),
        "fund_certificate": row.get("fund_certificate"),
        "manager_code": row.get("manager_code"),
        "company_name": row.get("company_name"),
    }


def map_document_row(row: dict) -> dict:
    """映射产品文档，并保留文档与基金的关联键。"""
    return {
        "document_id": str(row["id"]),
        "fund_code": str(row["fund_code"]),
        "file_name": row.get("file_name"),
        "file_type": row.get("file_type"),
        "file_url": row.get("file_url"),
        "documents_title": row.get("documents_title"),
        "documents_type": row.get("documents_type"),
        "documents_comment": row.get("documents_comment"),
        "documents_date": row.get("documents_date"),
    }


def _validate_schema(schema: str) -> None:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", schema):
        raise ValueError(f"invalid PostgreSQL schema: {schema!r}")


def _create_snapshot_tables(conn, schema: str) -> None:
    """在独立 schema 中建立与现有 Agent 兼容的快照表。"""
    table = lambda name: sql.SQL("{}.{}").format(  # noqa: E731
        sql.Identifier(schema), sql.Identifier(name)
    )
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                fund_code TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                company TEXT,
                manager_name TEXT,
                strategy TEXT,
                risk_level TEXT,
                min_investment NUMERIC,
                lockup_days INTEGER,
                open_days TEXT,
                management_fee_pct NUMERIC,
                redemption_rule TEXT,
                warning_line_pct NUMERIC,
                stop_line_pct NUMERIC,
                is_main INTEGER NOT NULL DEFAULT 1
            )
            """
        ).format(table("sales_product_elements"))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                fund_code TEXT PRIMARY KEY,
                nav_date DATE,
                nav NUMERIC,
                adjusted_nav NUMERIC,
                one_week_return_pct NUMERIC,
                one_month_return_pct NUMERIC,
                three_month_return_pct NUMERIC,
                six_month_return_pct NUMERIC,
                one_year_return_pct NUMERIC,
                since_inception_return_pct NUMERIC,
                max_drawdown_pct NUMERIC,
                sharpe NUMERIC,
                calmar NUMERIC,
                volatility_pct NUMERIC
            )
            """
        ).format(table("sales_product_performance"))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                fund_code TEXT NOT NULL,
                trade_date DATE NOT NULL,
                nav NUMERIC,
                accumulated_nav NUMERIC,
                PRIMARY KEY (fund_code, trade_date)
            )
            """
        ).format(table("sales_nav_history"))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                manager_code TEXT PRIMARY KEY,
                company_name TEXT NOT NULL,
                manager_short_name TEXT,
                register_no TEXT,
                register_address TEXT,
                office_address TEXT,
                management_scale TEXT,
                company_profile TEXT,
                invest_philosophy TEXT,
                company_website TEXT,
                last_update_time TIMESTAMP
            )
            """
        ).format(table("fund_company_profiles"))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                manager_person_id BIGINT PRIMARY KEY,
                person_name TEXT NOT NULL,
                personal_info TEXT,
                fund_certificate TEXT,
                manager_code TEXT,
                company_name TEXT
            )
            """
        ).format(table("fund_manager_profiles"))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                document_id TEXT NOT NULL,
                fund_code TEXT NOT NULL,
                file_name TEXT,
                file_type TEXT,
                file_url TEXT,
                documents_title TEXT,
                documents_type INTEGER,
                documents_comment TEXT,
                documents_date TIMESTAMP,
                PRIMARY KEY (document_id, fund_code)
            )
            """
        ).format(table("fund_documents"))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                batch_id BIGSERIAL PRIMARY KEY,
                source_label TEXT NOT NULL,
                source_max_nav_date DATE,
                product_count INTEGER NOT NULL,
                performance_count INTEGER NOT NULL,
                nav_history_count INTEGER NOT NULL,
                company_count INTEGER NOT NULL,
                person_count INTEGER NOT NULL,
                document_count INTEGER NOT NULL,
                exported_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        ).format(table("uat_export_batches"))
    )


def _upsert_rows(
    conn,
    schema: str,
    table_name: str,
    rows: list[dict],
    conflict_columns: tuple[str, ...],
) -> int:
    if not rows:
        return 0
    columns = tuple(rows[0])
    if any(tuple(row) != columns for row in rows):
        raise ValueError(f"{table_name} rows must have identical columns")

    table = sql.SQL("{}.{}").format(
        sql.Identifier(schema), sql.Identifier(table_name)
    )
    column_sql = sql.SQL(", ").join(map(sql.Identifier, columns))
    placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in columns)
    updates = sql.SQL(", ").join(
        sql.SQL("{} = EXCLUDED.{}").format(
            sql.Identifier(column), sql.Identifier(column)
        )
        for column in columns
        if column not in conflict_columns
    )
    conflict = sql.SQL(", ").join(map(sql.Identifier, conflict_columns))
    statement = sql.SQL(
        "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO UPDATE SET {}"
    ).format(table, column_sql, placeholders, conflict, updates)
    with conn.cursor() as cursor:
        cursor.executemany(
            statement,
            [tuple(row[column] for column in columns) for row in rows],
        )
    return len(rows)


def write_uat_snapshot(
    database_url: str,
    schema: str,
    records: dict,
    *,
    source_label: str,
) -> dict:
    """把已经映射好的 UAT 记录原子写入 PostgreSQL 快照 schema。"""
    _validate_schema(schema)
    database_url = database_url.replace(
        "postgresql+psycopg://", "postgresql://"
    )
    counts = {
        "products": len(records.get("products", [])),
        "performances": len(records.get("performances", [])),
        "nav_history": len(records.get("nav_history", [])),
        "companies": len(records.get("companies", [])),
        "people": len(records.get("people", [])),
        "documents": len(records.get("documents", [])),
    }

    with psycopg.connect(database_url, connect_timeout=10) as conn:
        conn.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                sql.Identifier(schema)
            )
        )
        _create_snapshot_tables(conn, schema)
        # 每次导入是一份完整快照：先在同一个事务里清空数据表，
        # 保留 uat_export_batches 作为历史审计记录。
        data_tables = (
            "sales_product_elements",
            "sales_product_performance",
            "sales_nav_history",
            "fund_company_profiles",
            "fund_manager_profiles",
            "fund_documents",
        )
        conn.execute(
            sql.SQL("TRUNCATE {}").format(
                sql.SQL(", ").join(
                    sql.SQL("{}.{}").format(
                        sql.Identifier(schema), sql.Identifier(table_name)
                    )
                    for table_name in data_tables
                )
            )
        )
        _upsert_rows(
            conn,
            schema,
            "sales_product_elements",
            records.get("products", []),
            ("fund_code",),
        )
        _upsert_rows(
            conn,
            schema,
            "sales_product_performance",
            records.get("performances", []),
            ("fund_code",),
        )
        _upsert_rows(
            conn,
            schema,
            "sales_nav_history",
            records.get("nav_history", []),
            ("fund_code", "trade_date"),
        )
        _upsert_rows(
            conn,
            schema,
            "fund_company_profiles",
            records.get("companies", []),
            ("manager_code",),
        )
        _upsert_rows(
            conn,
            schema,
            "fund_manager_profiles",
            records.get("people", []),
            ("manager_person_id",),
        )
        _upsert_rows(
            conn,
            schema,
            "fund_documents",
            records.get("documents", []),
            ("document_id", "fund_code"),
        )
        batch_row = conn.execute(
            sql.SQL(
                """
                INSERT INTO {}.uat_export_batches (
                    source_label, source_max_nav_date, product_count,
                    performance_count, nav_history_count, company_count,
                    person_count, document_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING batch_id
                """
            ).format(sql.Identifier(schema)),
            (
                source_label,
                records.get("source_max_nav_date"),
                counts["products"],
                counts["performances"],
                counts["nav_history"],
                counts["companies"],
                counts["people"],
                counts["documents"],
            ),
        ).fetchone()[0]
    return {**counts, "batch_id": batch_row}


def _existing_tables(cursor, names: tuple[str, ...]) -> set[str]:
    placeholders = ", ".join(["%s"] * len(names))
    cursor.execute(
        f"""
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = DATABASE()
          AND table_name IN ({placeholders})
        """,
        names,
    )
    return {row["table_name"] for row in cursor.fetchall()}


def _existing_columns(cursor, table: str) -> set[str]:
    cursor.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = DATABASE()
          AND table_name = %s
        """,
        (table,),
    )
    return {row["column_name"] for row in cursor.fetchall()}


def _column_expr(columns: set[str], table_alias: str, column: str, alias: str) -> str:
    if column not in columns:
        return f"NULL AS {alias}"
    return f"{table_alias}.{column} AS {alias}"


def _metric_expr(
    cursor,
    existing_tables: set[str],
    table: str,
    output_name: str,
) -> str:
    if table not in existing_tables:
        return f"NULL AS {output_name}"
    columns = _existing_columns(cursor, table)
    if output_name not in columns:
        return f"NULL AS {output_name}"
    return (
        f"(SELECT {output_name} FROM {table} "
        f"WHERE fund_code = a.fund_code LIMIT 1) AS {output_name}"
    )


def read_uat_snapshot(
    uat_database_url: str,
    *,
    max_funds: int = 50,
    fund_codes: list[str] | None = None,
    nav_start_date: date | None = None,
) -> dict:
    """从 UAT MySQL 读取一组产品，并转换为可写入 PostgreSQL 的记录。"""
    if max_funds < 1:
        raise ValueError("max_funds must be positive")
    connection_args = parse_mysql_url(uat_database_url)
    charset = connection_args.pop("charset")
    ssl_disabled = connection_args.pop("ssl_disabled")
    connection = pymysql.connect(
        **connection_args,
        charset=charset,
        ssl_disabled=ssl_disabled,
        connect_timeout=10,
        read_timeout=120,
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with connection.cursor() as cursor:
            existing_tables = _existing_tables(
                cursor,
                (
                    "fd_ty_fund_period",
                    "fd_fund_daily_nav",
                    "fd_ty_fund_calmar",
                    "fd_ty_fund_mdd",
                    "fd_ty_fund_sharp",
                    "fd_ty_fund_volatility",
                    "fd_manager_info",
                    "fd_manager_person_info",
                    "fd_manager_person_fund",
                    "t_sales_fund_documents",
                    "j3_fund_documents",
                ),
            )
            if not {"fd_ty_fund_period", "fd_fund_daily_nav"} <= existing_tables:
                raise RuntimeError("UAT database is missing required fund tables")

            fund_columns = _existing_columns(cursor, "fd_ty_fund_period")
            nav_parameters = []
            nav_filter = "WHERE rec_status = 'C'"
            fund_filter = ""
            if fund_codes:
                codes = tuple(str(code) for code in fund_codes)
                placeholders = ", ".join(["%s"] * len(codes))
                fund_filter = f" AND a.fund_code IN ({placeholders})"
                nav_filter += f" AND fundcode IN ({placeholders})"
                nav_parameters.extend(codes)

            risk_expr = _column_expr(
                fund_columns, "a", "risk_level_code", "risk_level_code"
            )
            metric_exprs = [
                _metric_expr(
                    cursor, existing_tables, "fd_ty_fund_calmar", "c_one_year"
                ),
                _metric_expr(
                    cursor, existing_tables, "fd_ty_fund_mdd", "m_since_start"
                ),
                _metric_expr(
                    cursor, existing_tables, "fd_ty_fund_sharp", "s_one_year"
                ),
                _metric_expr(
                    cursor, existing_tables, "fd_ty_fund_volatility", "v_one_year"
                ),
            ]
            period_value_exprs = [
                _column_expr(fund_columns, "a", column, column)
                for column in (
                    "nav",
                    "total_nav",
                    "nav_date",
                    "p_week",
                    "p_one_month",
                    "p_three_month",
                    "p_six_month",
                    "p_one_year",
                    "p_since_start",
                )
            ]
            fund_sql = f"""
                SELECT
                    a.fund_code,
                    a.fund_name,
                    a.manager_code,
                    a.manager_name,
                    COALESCE(a.strategy_name, a.strategy_id) AS strategy_name,
                    {risk_expr},
                    {", ".join(period_value_exprs)},
                    {", ".join(metric_exprs)}
                FROM fd_ty_fund_period a
                INNER JOIN (
                    SELECT fundcode, MAX(nav_date) AS latest_nav
                    FROM fd_fund_daily_nav
                    {nav_filter}
                    GROUP BY fundcode
                ) latest ON latest.fundcode = a.fund_code
                WHERE 1 = 1 {fund_filter}
                ORDER BY latest.latest_nav DESC, a.update_time DESC, a.fund_code
                LIMIT %s
            """
            cursor.execute(
                fund_sql,
                (
                    *nav_parameters,
                    *((tuple(str(c) for c in fund_codes)) if fund_codes else ()),
                    max_funds * 4,
                ),
            )
            raw_funds = cursor.fetchall()
            unique_funds = []
            seen_codes = set()
            for row in raw_funds:
                code = str(row["fund_code"])
                if code not in seen_codes:
                    unique_funds.append(row)
                    seen_codes.add(code)
                if len(unique_funds) == max_funds:
                    break
            raw_funds = unique_funds
            if not raw_funds:
                raise RuntimeError("no UAT funds matched the export filters")

            selected_codes = tuple(str(row["fund_code"]) for row in raw_funds)
            code_placeholders = ", ".join(["%s"] * len(selected_codes))
            person_names: dict[str, list[str]] = {}
            if {
                "fd_manager_person_info",
                "fd_manager_person_fund",
            } <= existing_tables:
                cursor.execute(
                    f"""
                    SELECT relation.fund_code, person.person_name
                    FROM fd_manager_person_fund relation
                    INNER JOIN fd_manager_person_info person
                        ON person.id = relation.manager_person_id
                    WHERE relation.fund_code IN ({code_placeholders})
                    ORDER BY relation.fund_code, person.id
                    """,
                    selected_codes,
                )
                for row in cursor.fetchall():
                    names = person_names.setdefault(str(row["fund_code"]), [])
                    if row["person_name"] and row["person_name"] not in names:
                        names.append(row["person_name"])

            products = []
            performances = []
            for row in raw_funds:
                fund_code = str(row["fund_code"])
                row["fund_code"] = fund_code
                row["manager_person_names"] = "、".join(
                    person_names.get(fund_code, [])
                )
                products.append(map_product_row(row))
                performances.append(map_performance_row(row))

            nav_where = [
                f"fundcode IN ({code_placeholders})",
                "rec_status = 'C'",
                "nav_value != 0",
                "nav_unit_value != 0",
            ]
            nav_params = list(selected_codes)
            if nav_start_date is not None:
                nav_where.append("nav_date >= %s")
                nav_params.append(nav_start_date)
            cursor.execute(
                f"""
                SELECT fundcode, nav_date, nav_unit_value, nav_value
                FROM fd_fund_daily_nav
                WHERE {" AND ".join(nav_where)}
                ORDER BY fundcode, nav_date
                """,
                nav_params,
            )
            nav_history = [map_nav_row(row) for row in cursor.fetchall()]

            companies = []
            manager_codes = tuple(
                {
                    str(row["manager_code"])
                    for row in raw_funds
                    if row.get("manager_code")
                }
            )
            if "fd_manager_info" in existing_tables and manager_codes:
                company_columns = _existing_columns(cursor, "fd_manager_info")
                fields = (
                    "manager_code",
                    "manager_name",
                    "manager_short_name",
                    "registration_no",
                    "register_address",
                    "office_address",
                    "management_scale",
                    "company_profile",
                    "invest_philosophy",
                    "company_website",
                    "last_update_time",
                )
                selects = [
                    _column_expr(company_columns, "company", field, field)
                    for field in fields
                ]
                manager_placeholders = ", ".join(["%s"] * len(manager_codes))
                cursor.execute(
                    f"""
                    SELECT {", ".join(selects)}
                    FROM fd_manager_info company
                    WHERE company.manager_code IN ({manager_placeholders})
                    """,
                    manager_codes,
                )
                companies = [map_company_row(row) for row in cursor.fetchall()]

            people = []
            if {
                "fd_manager_person_info",
                "fd_manager_person_fund",
                "fd_manager_info",
            } <= existing_tables:
                cursor.execute(
                    f"""
                    SELECT DISTINCT
                        person.id AS manager_person_id,
                        person.person_name,
                        person.personal_info,
                        person.fund_certificate,
                        person.manager_code,
                        company.manager_name AS company_name
                    FROM fd_manager_person_fund relation
                    INNER JOIN fd_manager_person_info person
                        ON person.id = relation.manager_person_id
                    LEFT JOIN fd_manager_info company
                        ON company.manager_code = person.manager_code
                    WHERE relation.fund_code IN ({code_placeholders})
                    """,
                    selected_codes,
                )
                people = [map_person_row(row) for row in cursor.fetchall()]

            documents = []
            if {
                "t_sales_fund_documents",
                "j3_fund_documents",
            } <= existing_tables:
                document_columns = _existing_columns(cursor, "j3_fund_documents")
                direct_filter = (
                    "AND document.documents_association_type = 0"
                    if "documents_association_type" in document_columns
                    else ""
                )
                cursor.execute(
                    f"""
                    SELECT
                        document.id,
                        relation.fund_or_manager_code AS fund_code,
                        document.file_name,
                        document.file_type,
                        document.file_url,
                        document.documents_title,
                        document.documents_type,
                        document.documents_comment,
                        document.documents_date
                    FROM t_sales_fund_documents relation
                    INNER JOIN j3_fund_documents document
                        ON document.id = relation.documents_id
                    WHERE relation.fund_or_manager_code IN ({code_placeholders})
                      AND relation.deleted = 0
                      AND document.documents_status = 0
                      {direct_filter}
                    """,
                    selected_codes,
                )
                documents = [map_document_row(row) for row in cursor.fetchall()]
    finally:
        connection.close()

    source_max_nav_date = max(
        (row["trade_date"] for row in nav_history), default=None
    )
    return {
        "products": products,
        "performances": performances,
        "nav_history": nav_history,
        "companies": companies,
        "people": people,
        "documents": documents,
        "source_max_nav_date": source_max_nav_date,
    }


def export_uat_to_postgres(
    uat_database_url: str,
    postgres_database_url: str,
    schema: str,
    *,
    max_funds: int = 50,
    fund_codes: list[str] | None = None,
    nav_start_date: date | None = None,
    source_label: str | None = None,
) -> dict:
    """执行“UAT 读取 -> 映射 -> PostgreSQL 快照”的完整流程。"""
    records = read_uat_snapshot(
        uat_database_url,
        max_funds=max_funds,
        fund_codes=fund_codes,
        nav_start_date=nav_start_date,
    )
    if source_label is None:
        source = parse_mysql_url(uat_database_url)
        source_label = f"{source['host']}/{source['database']}"
    result = write_uat_snapshot(
        postgres_database_url,
        schema,
        records,
        source_label=source_label,
    )
    return {
        **result,
        "product_codes": [row["fund_code"] for row in records["products"]],
        "schema": schema,
    }


def _parse_date(value: str | None) -> date | None:
    return normalize_nav_date(value) if value else None


def main(argv: list[str] | None = None) -> None:
    """命令行入口：把 UAT 数据导入本地 PostgreSQL 快照。"""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="导出公司 UAT 基金数据到本地 PostgreSQL 快照"
    )
    parser.add_argument(
        "--uat-url",
        default=settings.uat_database_url,
        help="UAT MySQL DSN，默认读取 UAT_DATABASE_URL",
    )
    parser.add_argument(
        "--postgres-url",
        default=settings.database_url,
        help="本地 PostgreSQL DSN，默认读取 DATABASE_URL",
    )
    parser.add_argument(
        "--schema",
        default=settings.uat_snapshot_schema,
        help="快照 schema，默认读取 UAT_SNAPSHOT_SCHEMA",
    )
    parser.add_argument(
        "--max-funds",
        type=int,
        default=50,
        help="最多导出多少个基金产品",
    )
    parser.add_argument(
        "--fund-codes",
        default="",
        help="逗号分隔的基金代码；留空时按最新净值选择产品",
    )
    parser.add_argument(
        "--nav-start-date",
        help="净值起始日期 YYYY-MM-DD；不传则导出所选基金全部净值",
    )
    args = parser.parse_args(argv)

    if not args.uat_url:
        parser.error("未配置 UAT_DATABASE_URL，也没有传入 --uat-url")
    fund_codes = [
        item.strip() for item in args.fund_codes.split(",") if item.strip()
    ]
    result = export_uat_to_postgres(
        args.uat_url,
        args.postgres_url,
        args.schema,
        max_funds=args.max_funds,
        fund_codes=fund_codes or None,
        nav_start_date=_parse_date(args.nav_start_date),
    )

    console = Console()
    console.print(
        "[green]UAT 快照导入完成：[/green]"
        f"{result['products']} 个产品、"
        f"{result['performances']} 条业绩、"
        f"{result['nav_history']} 条净值、"
        f"{result['companies']} 个管理人、"
        f"{result['people']} 位基金经理、"
        f"{result['documents']} 份文档"
    )
    console.print(f"[cyan]目标 schema：{result['schema']}[/cyan]")


if __name__ == "__main__":
    main()

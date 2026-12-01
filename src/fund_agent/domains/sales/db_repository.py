"""基于 PostgreSQL 的销售产品数据访问。"""

from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
import re

import psycopg
from psycopg.rows import dict_row


def _clean(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


class PostgresSalesProductRepository:
    def __init__(self, database_url: str, schema: str = "public"):
        self.database_url = database_url.replace(
            "postgresql+psycopg://", "postgresql://"
        )
        # schema 不能使用 SQL 参数占位符，因此必须在进入连接串前做白名单校验。
        # 这里只允许普通 PostgreSQL 标识符，禁止分号、空格和引号等注入片段。
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", schema):
            raise ValueError(f"invalid PostgreSQL schema: {schema!r}")
        self.schema = schema

    @contextmanager
    def _connect(self):
        with psycopg.connect(
            self.database_url,
            connect_timeout=5,
            row_factory=dict_row,
            # 通过 search_path 隔离 public 演示数据与 uat_snapshot。
            # 查询仍使用无前缀表名，两种数据源共享同一套 Repository 接口。
            options=f"-c search_path={self.schema},public",
        ) as conn:
            yield conn

    def ping(self) -> bool:
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True

    def find_by_name(self, name: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM sales_product_elements
                WHERE display_name = %s OR fund_code = %s
                LIMIT 1
                """,
                (name, name),
            ).fetchone()
        return _clean(row) if row else None

    def get_product_elements(self, fund_code: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sales_product_elements WHERE fund_code = %s",
                (fund_code,),
            ).fetchone()
        return _clean(row) if row else None

    def get_performance(self, fund_code: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sales_product_performance WHERE fund_code = %s",
                (fund_code,),
            ).fetchone()
        return _clean(row) if row else None

    def list_products(
        self,
        company: str | None = None,
        strategy: str | None = None,
        max_drawdown: float | None = None,
        min_one_year_return: float | None = None,
    ) -> list[dict]:
        where = []
        params = []
        if company:
            where.append("e.company = %s")
            params.append(company)
        if strategy:
            where.append("e.strategy ILIKE %s")
            params.append(f"%{strategy}%")
        if max_drawdown is not None:
            where.append("p.max_drawdown_pct >= %s")
            params.append(-abs(max_drawdown))
        if min_one_year_return is not None:
            where.append("p.one_year_return_pct >= %s")
            params.append(min_one_year_return)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT e.*, p.*
                FROM sales_product_elements e
                LEFT JOIN sales_product_performance p USING (fund_code)
                {clause}
                ORDER BY e.fund_code
                """,
                params,
            ).fetchall()
        return [_clean(row) for row in rows]

    def search_products(self, keyword: str) -> list[dict]:
        pattern = f"%{keyword}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*, p.*
                FROM sales_product_elements e
                LEFT JOIN sales_product_performance p USING (fund_code)
                WHERE e.display_name ILIKE %s
                   OR e.company ILIKE %s
                   OR e.manager_name ILIKE %s
                   OR e.strategy ILIKE %s
                ORDER BY e.fund_code
                """,
                (pattern, pattern, pattern, pattern),
            ).fetchall()
        return [_clean(row) for row in rows]

    def get_nav_history(self, fund_code: str, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT trade_date, nav, accumulated_nav
                FROM sales_nav_history
                WHERE fund_code = %s
                ORDER BY trade_date DESC
                LIMIT %s
                """,
                (fund_code, limit),
            ).fetchall()
        rows = list(reversed(rows))
        return [_clean(row) for row in rows]

    def get_products_by_manager(self, manager_name: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*, p.*
                FROM sales_product_elements e
                LEFT JOIN sales_product_performance p USING (fund_code)
                WHERE e.manager_name ILIKE %s
                ORDER BY e.fund_code
                """,
                (f"%{manager_name}%",),
            ).fetchall()
        return [_clean(row) for row in rows]

    def get_company_profile(self, company_name: str) -> dict | None:
        """按公司名称或管理人代码查询 UAT 管理人资料。"""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT * FROM fund_company_profiles
                    WHERE company_name = %s OR manager_code = %s
                    LIMIT 1
                    """,
                    (company_name, company_name),
                ).fetchone()
        except psycopg.errors.UndefinedTable:
            return None
        return _clean(row) if row else None

    def get_manager_profiles(self, manager_name: str) -> list[dict]:
        """按基金经理姓名查询个人资料。"""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM fund_manager_profiles
                    WHERE person_name ILIKE %s
                    ORDER BY person_name, manager_person_id
                    """,
                    (f"%{manager_name}%",),
                ).fetchall()
        except psycopg.errors.UndefinedTable:
            return []
        return [_clean(row) for row in rows]

    def search_fund_documents(
        self,
        fund_code: str,
        keyword: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """查询基金文档元数据；不读取或返回文件正文。"""
        where = ["fund_code = %s"]
        params = [fund_code]
        if keyword:
            pattern = f"%{keyword}%"
            where.append(
                "(documents_title ILIKE %s OR file_name ILIKE %s "
                "OR documents_comment ILIKE %s)"
            )
            params.extend((pattern, pattern, pattern))
        params.append(max(1, min(limit, 50)))
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    f"""
                    SELECT document_id, fund_code, file_name, file_type,
                           file_url, documents_title, documents_type,
                           documents_comment, documents_date
                    FROM fund_documents
                    WHERE {" AND ".join(where)}
                    ORDER BY documents_date DESC NULLS LAST
                    LIMIT %s
                    """,
                    params,
                ).fetchall()
        except psycopg.errors.UndefinedTable:
            return []
        return [_clean(row) for row in rows]

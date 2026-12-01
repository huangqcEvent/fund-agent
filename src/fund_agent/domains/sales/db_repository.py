"""基于 PostgreSQL 的销售产品数据访问。"""

from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal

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
    def __init__(self, database_url: str):
        self.database_url = database_url.replace(
            "postgresql+psycopg://", "postgresql://"
        )

    @contextmanager
    def _connect(self):
        with psycopg.connect(
            self.database_url,
            connect_timeout=5,
            row_factory=dict_row,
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

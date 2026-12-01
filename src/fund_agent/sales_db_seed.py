"""把本地销售 mock 数据写入 PostgreSQL。"""

import psycopg
import pandas as pd
from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import PROJECT_ROOT, get_settings, resolve_project_path


ELEMENTS_DDL = """
CREATE TABLE IF NOT EXISTS sales_product_elements (
    fund_code TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    company TEXT NOT NULL,
    manager_name TEXT NOT NULL,
    strategy TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    min_investment NUMERIC NOT NULL,
    lockup_days INTEGER NOT NULL,
    open_days TEXT NOT NULL,
    management_fee_pct NUMERIC NOT NULL,
    redemption_rule TEXT NOT NULL,
    warning_line_pct NUMERIC NOT NULL,
    stop_line_pct NUMERIC NOT NULL,
    is_main INTEGER NOT NULL
)
"""

PERFORMANCE_DDL = """
CREATE TABLE IF NOT EXISTS sales_product_performance (
    fund_code TEXT PRIMARY KEY,
    nav_date DATE NOT NULL,
    nav NUMERIC NOT NULL,
    adjusted_nav NUMERIC NOT NULL,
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

NAV_DDL = """
CREATE TABLE IF NOT EXISTS sales_nav_history (
    fund_code TEXT NOT NULL,
    trade_date DATE NOT NULL,
    nav NUMERIC NOT NULL,
    accumulated_nav NUMERIC NOT NULL,
    PRIMARY KEY (fund_code, trade_date)
)
"""


def _upsert(conn, table: str, frame: pd.DataFrame, key: str):
    columns = list(frame.columns)
    placeholders = ",".join(["%s"] * len(columns))
    updates = ",".join(
        f"{column}=EXCLUDED.{column}" for column in columns if column != key
    )
    sql = (
        f"INSERT INTO {table} ({','.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT ({key}) DO UPDATE SET {updates}"
    )
    with conn.cursor() as cursor:
        cursor.executemany(
            sql,
            [tuple(row) for row in frame.itertuples(index=False)],
        )


def main() -> None:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    settings = get_settings()
    market_dir = resolve_project_path(settings.market_data_dir)
    database_url = settings.database_url.replace(
        "postgresql+psycopg://", "postgresql://"
    )

    elements = pd.read_csv(market_dir / "product_elements.csv", dtype={"fund_code": str})
    performance = pd.read_csv(
        market_dir / "product_performance.csv", dtype={"fund_code": str}
    )
    nav = pd.read_csv(market_dir / "nav_history.csv", dtype={"fund_code": str})

    with psycopg.connect(database_url) as conn:
        conn.execute(ELEMENTS_DDL)
        conn.execute(PERFORMANCE_DDL)
        conn.execute(NAV_DDL)
        _upsert(conn, "sales_product_elements", elements, "fund_code")
        _upsert(conn, "sales_product_performance", performance, "fund_code")
        conn.execute("DELETE FROM sales_nav_history")
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO sales_nav_history
                    (fund_code, trade_date, nav, accumulated_nav)
                VALUES (%s, %s, %s, %s)
                """,
                [tuple(row) for row in nav.itertuples(index=False)],
            )
        conn.commit()

    console = Console()
    console.print(
        f"[green]已写入 PostgreSQL：{len(elements)} 个产品、"
        f"{len(performance)} 条业绩、{len(nav)} 条净值[/green]"
    )


if __name__ == "__main__":
    main()

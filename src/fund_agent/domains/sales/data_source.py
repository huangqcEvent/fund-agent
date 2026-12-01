"""销售产品数据源选择。"""

from fund_agent.config import resolve_project_path
from fund_agent.domains.sales.db_repository import PostgresSalesProductRepository
from fund_agent.domains.sales.repository import SalesProductRepository


def build_product_repository(settings):
    """优先连接 PostgreSQL，失败时回退 CSV。"""
    if settings.sales_data_source == "postgres":
        try:
            repo = PostgresSalesProductRepository(
                settings.database_url,
                schema=settings.sales_schema,
            )
            repo.ping()
            return repo, "postgres"
        except Exception:
            pass
    return (
        SalesProductRepository(resolve_project_path(settings.market_data_dir)),
        "csv",
    )

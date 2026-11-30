"""销售助手的 checkpointer 选择。"""

from contextlib import contextmanager

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from fund_agent.config import get_settings


@contextmanager
def sales_checkpointer():
    """优先使用 PostgreSQL，连接失败时回退到进程内 MemorySaver。"""
    settings = get_settings()
    if settings.sales_checkpointer == "postgres":
        uri = settings.database_url.replace(
            "postgresql+psycopg://", "postgresql://"
        )
        if "connect_timeout=" not in uri:
            uri += ("&" if "?" in uri else "?") + "connect_timeout=5"
        try:
            with PostgresSaver.from_conn_string(uri) as saver:
                saver.setup()
                yield saver, "postgres"
                return
        except Exception:
            # 本地数据库不可用时仍可演示，只是重启后状态不保留。
            pass
    yield MemorySaver(), "memory"

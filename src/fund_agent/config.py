"""统一配置模块。

Java 程序员可以把它理解为 Spring Boot 的 @ConfigurationProperties + @Value 的结合：
把散落在环境变量里的配置收敛成一个强类型对象，启动时一次性加载。
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# 当前文件位于 src/fund_agent/config.py，向上三级就是项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(value: str | Path) -> Path:
    """把相对路径解析为相对项目根目录的绝对路径。

    这样无论从项目根目录、Scripts 目录还是双击 exe 启动，
    都能稳定找到 .env 和 data 目录。
    """
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class Settings(BaseSettings):
    """应用配置。

    pydantic-settings 会自动把同名环境变量映射到字段上，
    例如环境变量 DEEPSEEK_API_KEY 会覆盖 deepseek_api_key 的默认值。
    这里的字段名遵循 Python 的 snake_case 命名习惯。
    """

    # extra="ignore" 表示遇到未知的环境变量时不报错，只忽略。
    model_config = SettingsConfigDict(extra="ignore")

    # DeepSeek 的 API Key，留空时 CLI 会提示用户配置。
    deepseek_api_key: str = ""
    # DeepSeek 的 OpenAI 兼容接口地址。
    deepseek_base_url: str = "https://api.deepseek.com"
    # DeepSeek 的模型名：deepseek-chat 是通用对话模型。
    deepseek_model: str = "deepseek-chat"
    # 本地向量化模型，使用 BGE 的中文小模型，首次运行会联网下载。
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    # 待入库的基金文档目录。
    data_dir: str = "data/funds"
    # 阶段 2 的 mock 市场数据目录。
    market_data_dir: str = "data/market"
    # PostgreSQL + pgvector 连接串（SQLAlchemy 格式，驱动用 psycopg）。
    # 类比 Java 里的 JDBC URL。
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/fund_agent"
    # PGVector 的集合（表）名，同一数据库下可用不同集合隔离不同业务。
    pg_collection_name: str = "fund_docs"
    # 销售助手 checkpointer 模式：postgres 或 memory。
    sales_checkpointer: str = "postgres"
    # 销售产品数据源：postgres 或 csv。
    sales_data_source: str = "postgres"
    # 销售数据所在 PostgreSQL schema。默认使用现有演示数据；
    # 导入 UAT 快照后可切换为 uat_snapshot，无需复制 Repository 代码。
    sales_schema: str = "public"
    # UAT MySQL 只读连接串，仅供离线导入脚本使用，Agent 运行时不直连公司库。
    uat_database_url: str = ""
    # UAT 快照写入的 PostgreSQL schema，与 public 演示数据相互隔离。
    uat_snapshot_schema: str = "uat_snapshot"
    # 采样温度：0.0 表示结果更稳定、更适合事实问答。
    temperature: float = 0.0


@lru_cache
def get_settings() -> Settings:
    """返回全局唯一的配置实例（带缓存）。

    lru_cache 相当于 Java 里的单例懒加载，避免每次调用都重新解析环境变量。
    注意：修改环境变量后需要调用 get_settings.cache_clear() 才能重新加载。
    """
    return Settings()

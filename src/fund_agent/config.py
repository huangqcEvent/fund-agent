"""统一配置模块。

Java 程序员可以把它理解为 Spring Boot 的 @ConfigurationProperties + @Value 的结合：
把散落在环境变量里的配置收敛成一个强类型对象，启动时一次性加载。
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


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
    # 本地向量库持久化目录。
    vector_dir: str = ".vectorstore"
    # 采样温度：0.0 表示结果更稳定、更适合事实问答。
    temperature: float = 0.0


@lru_cache
def get_settings() -> Settings:
    """返回全局唯一的配置实例（带缓存）。

    lru_cache 相当于 Java 里的单例懒加载，避免每次调用都重新解析环境变量。
    注意：修改环境变量后需要调用 get_settings.cache_clear() 才能重新加载。
    """
    return Settings()

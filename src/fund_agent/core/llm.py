"""大模型（LLM）工厂。

DeepSeek 提供 OpenAI 兼容接口，因此直接用 LangChain 的 ChatOpenAI 类，
只需把 base_url 指向 DeepSeek。Java 程序员可以把它理解为：
根据配置构建一个「模型客户端」，类似用连接串构建 HttpClient / JdbcTemplate。
"""

from langchain_openai import ChatOpenAI

from fund_agent.config import Settings


def build_llm(settings: Settings) -> ChatOpenAI:
    """根据配置构造 DeepSeek 聊天模型实例。"""
    return ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        # temperature=0 让输出更稳定，适合需要忠实于文档的事实问答。
        temperature=settings.temperature,
    )

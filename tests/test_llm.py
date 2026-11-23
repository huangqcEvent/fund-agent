"""LLM 工厂的单元测试。"""

from fund_agent.config import Settings
from fund_agent.core.llm import build_llm


def test_build_llm_uses_deepseek(monkeypatch):
    """工厂应把 DeepSeek 配置正确传给 ChatOpenAI。"""
    captured = {}

    # 用假函数替换 ChatOpenAI，捕获调用参数，避免真实网络请求。
    def fake_chat_openai(**kwargs):
        captured.update(kwargs)
        return "fake-llm"

    monkeypatch.setattr("fund_agent.core.llm.ChatOpenAI", fake_chat_openai)
    settings = Settings(deepseek_api_key="sk-test")
    llm = build_llm(settings)

    assert llm == "fake-llm"
    assert captured["model"] == "deepseek-chat"
    assert captured["base_url"] == "https://api.deepseek.com"
    assert captured["api_key"] == "sk-test"

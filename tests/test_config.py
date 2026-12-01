"""配置模块的单元测试。"""

from fund_agent.config import Settings, get_settings, resolve_project_path


def test_defaults():
    """未设置任何环境变量时，应返回文档中约定的默认值。"""
    settings = Settings()
    assert settings.deepseek_base_url == "https://api.deepseek.com"
    assert settings.deepseek_model == "deepseek-chat"
    assert settings.embedding_model == "BAAI/bge-small-zh-v1.5"
    assert settings.market_data_dir == "data/market"


def test_env_override(monkeypatch):
    """环境变量应能覆盖默认配置。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.deepseek_api_key == "sk-test"
    assert settings.deepseek_model == "deepseek-reasoner"
    # 测试结束清理缓存，避免影响其他测试。
    get_settings.cache_clear()


def test_resolve_project_path_is_absolute():
    """相对路径应解析到项目根目录下，而不是当前工作目录。"""
    path = resolve_project_path("data/market")
    assert path.is_absolute()
    assert path.name == "market"


def test_uat_snapshot_settings(monkeypatch):
    """UAT 导入连接和目标 schema 必须能通过环境变量分别配置。"""
    monkeypatch.setenv(
        "UAT_DATABASE_URL",
        "mysql://uat_user:secret@db.example.com:3306/j3db",
    )
    monkeypatch.setenv("UAT_SNAPSHOT_SCHEMA", "fund_uat_test")
    monkeypatch.setenv("SALES_SCHEMA", "fund_uat_test")

    settings = Settings()

    assert settings.uat_database_url.endswith("/j3db")
    assert settings.uat_snapshot_schema == "fund_uat_test"
    assert settings.sales_schema == "fund_uat_test"

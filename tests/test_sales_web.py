"""Web 页面静态资源测试。"""

from fastapi.testclient import TestClient

from fund_agent.domains.sales.api import create_app


def test_web_page_and_assets():
    with TestClient(create_app(object())) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "私募 AI 专家" in page.text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200

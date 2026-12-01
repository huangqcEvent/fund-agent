"""销售助手 API 的单元测试。"""

from fastapi.testclient import TestClient

from fund_agent.domains.sales.api import create_app


class FakeGraph:
    def invoke(self, payload, config):
        return {
            "messages": [type("M", (), {"content": "测试回答"})()],
            "rewritten_query": payload["messages"][-1].content,
            "current_intent": "single_query",
            "clarification_pending": False,
            "missing_fields": [],
            "tool_events": [],
            "sources": [],
            "current_client_profile": {},
            "branch_result": "测试结果",
        }


def test_health_and_chat():
    """健康检查和聊天接口应返回预期结构。"""
    with TestClient(create_app(FakeGraph())) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "checkpointer": "injected",
            "data_source": "injected",
        }
        response = client.post(
            "/chat",
            json={"session_id": "s1", "message": "测试"},
        )
        assert response.status_code == 200
        assert response.json()["answer"] == "测试回答"
        assert response.json()["intent"] == "single_query"
        assert response.json()["latency_ms"] >= 0

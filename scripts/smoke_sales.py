"""销售 Agent Web 接口冒烟测试。"""

import argparse
import uuid

import httpx


def check_http(client, method: str, path: str) -> None:
    response = client.request(method, path)
    response.raise_for_status()
    print(f"[HTTP {response.status_code}] {method} {path}")


def chat(client, session_id: str, message: str) -> dict:
    response = client.post(
        "/chat",
        json={"session_id": session_id, "message": message},
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("answer", "").strip():
        raise AssertionError(f"empty answer for {message!r}")
    print(
        f"[chat {response.status_code}] intent={data['intent']} "
        f"latency={data['latency_ms']}ms message={message}"
    )
    print(data["answer"][:240].replace("\n", " | "))
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()

    session = lambda: f"smoke-{uuid.uuid4()}"  # noqa: E731
    with httpx.Client(base_url=args.base_url, timeout=120) as client:
        health = client.get("/health")
        health.raise_for_status()
        print("health:", health.json())

        check_http(client, "GET", "/")
        check_http(client, "GET", "/static/app.js")
        check_http(client, "GET", "/static/styles.css")

        chat(client, session(), "SQR531的净值")
        chat(
            client,
            session(),
            "对比SQR531和DD3121的最大回撤、近一年收益和起投额。",
        )

        recommend_session = session()
        chat(client, recommend_session, "帮我推荐几款产品")
        chat(client, recommend_session, "计划100万，没有风险偏好，三年")
        chat(client, recommend_session, "R5")

        chat(client, session(), "怎么把SQR531推荐给一个R5客户？")
        chat(client, session(), "今天天气怎么样？")
        print("\nALL API SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()

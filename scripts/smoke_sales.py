"""面试演示冒烟脚本。"""

import argparse

import httpx


def chat(client, session_id, message):
    response = client.post(
        "/chat",
        json={"session_id": session_id, "message": message},
    )
    response.raise_for_status()
    data = response.json()
    print(f"\n[{data['intent']}] {message}")
    print(data["answer"][:500])
    print("tools:", [item["tool"] for item in data["trace"]["tool_events"]])
    print("sources:", [item["title"] for item in data["trace"]["sources"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=60) as client:
        print("health:", client.get("/health").json())
        chat(
            client,
            "smoke-single",
            "方德稳健增利一号的管理费、锁定期和近一年收益是多少？",
        )
        chat(
            client,
            "smoke-compare",
            "对比方德稳健增利一号和方德科技成长二号的最大回撤、近一年收益和起投额。",
        )
        chat(client, "smoke-recommend", "帮我推荐几款产品")
        chat(client, "smoke-recommend", "100万，中等风险，1年")
        chat(
            client,
            "smoke-sales",
            "怎么把方德稳健增利一号推荐给一个稳健型客户？",
        )
        chat(client, "smoke-other", "今天天气怎么样？")


if __name__ == "__main__":
    main()

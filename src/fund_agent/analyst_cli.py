"""基金分析助手命令行入口。

它会展示每次工具调用的名称和参数，方便观察 Agent 的执行过程。
"""

import argparse
import json

from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import PROJECT_ROOT, get_settings, resolve_project_path
from fund_agent.core.llm import build_llm
from fund_agent.domains.analytics.agent import run_tool_agent
from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository
from fund_agent.domains.analytics.tools import build_tools

console = Console()


def answer_question(question: str, llm, tools) -> None:
    """执行一次问答，并打印工具调用轨迹。"""
    result = run_tool_agent(llm, tools, question)
    for event in result.tool_events:
        args = json.dumps(event["args"], ensure_ascii=False)
        console.print(f"[dim][tool] {event['tool']}({args})[/dim]")
    console.print(f"[bold green]助手[/bold green]：{result.answer}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", help="只问一次后退出")
    args = parser.parse_args()

    # 显式从项目根目录加载 .env，避免双击 exe 时找不到配置文件。
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    settings = get_settings()
    if not settings.deepseek_api_key:
        console.print("[red]请先在 .env 中配置 DEEPSEEK_API_KEY[/red]")
        raise SystemExit(1)

    repo = CsvFundDataRepository(resolve_project_path(settings.market_data_dir))
    tools = build_tools(repo)
    llm = build_llm(settings)

    if args.question:
        answer_question(args.question, llm, tools)
        return

    console.print("[green]基金分析助手已启动，输入 exit 退出[/green]")
    while True:
        question = console.input("[bold cyan]你[/bold cyan]：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        try:
            answer_question(question, llm, tools)
        except Exception as exc:  # 网络/工具异常时提示，不直接退出
            console.print(f"[red]调用失败：{exc}[/red]")


if __name__ == "__main__":
    main()

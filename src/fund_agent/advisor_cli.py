"""基金配置建议命令行入口。

支持多轮补充风险信息；同一个进程内使用同一个 thread_id，
由 LangGraph MemorySaver 保存会话状态。
"""

import argparse
import sys
import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from rich.console import Console
from rich.table import Table

from fund_agent.config import PROJECT_ROOT, get_settings, resolve_project_path
from fund_agent.core.llm import build_llm
from fund_agent.domains.advisory.graph import build_default_advisory_graph
from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository

console = Console()


def read_question() -> str:
    """终端交互用 Rich 提示；管道输入用标准 input，便于脚本化测试。"""
    if sys.stdin.isatty():
        return console.input("[bold cyan]你[/bold cyan]：").strip()
    console.print("[bold cyan]你[/bold cyan]：", end="")
    return input().strip()


def print_allocation(allocation: list[dict]) -> None:
    """用 Rich 表格展示配置比例。"""
    table = Table(title="参考配置")
    table.add_column("基金")
    table.add_column("类型")
    table.add_column("风险")
    table.add_column("比例")
    table.add_column("金额")
    for item in allocation:
        amount = f"{item['amount']:.2f}" if item.get("amount") is not None else "-"
        table.add_row(
            f"{item['short_name']}({item['fund_code']})",
            item["fund_type"],
            item["risk_level"],
            f"{item['weight_pct']:.1f}%",
            amount,
        )
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", help="只处理一次后退出")
    parser.add_argument("--questions", nargs="*", help="按顺序处理多轮问题后退出")
    args = parser.parse_args()

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    settings = get_settings()
    if not settings.deepseek_api_key:
        console.print("[red]请先在 .env 中配置 DEEPSEEK_API_KEY[/red]")
        raise SystemExit(1)

    repo = CsvFundDataRepository(resolve_project_path(settings.market_data_dir))
    graph = build_default_advisory_graph(build_llm(settings), repo, MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    def run_turn(text: str) -> dict:
        state = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
        console.print(f"[bold green]助手[/bold green]：{state['messages'][-1].content}")
        if state.get("allocation"):
            print_allocation(state["allocation"])
        return state

    if args.question:
        run_turn(args.question)
        return

    if args.questions:
        for question in args.questions:
            run_turn(question)
        return

    console.print("[green]基金配置助手已启动，输入 exit 退出[/green]")
    while True:
        question = read_question()
        if question.lower() in {"exit", "quit"}:
            break
        try:
            run_turn(question)
        except Exception as exc:
            console.print(f"[red]调用失败：{exc}[/red]")


if __name__ == "__main__":
    main()

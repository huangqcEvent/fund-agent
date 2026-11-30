"""销售知识库入库命令行入口。"""

from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import PROJECT_ROOT
from fund_agent.domains.sales.knowledge import ingest_sales_knowledge


def main() -> None:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    count = ingest_sales_knowledge()
    Console().print(f"[green]已入库 {count} 个销售知识块[/green]")


if __name__ == "__main__":
    main()

"""入库命令行入口。

用法：.venv\\Scripts\\fund-agent-ingest
"""

from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import PROJECT_ROOT
from fund_agent.domains.qa.ingest import ingest


def main() -> None:
    # 先加载 .env，把环境变量读进进程，再构建配置。
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    console = Console()
    count, collection_name = ingest()
    console.print(
        f"[green]已入库 {count} 个文档块，集合名：{collection_name}[/green]"
    )


if __name__ == "__main__":
    main()

"""基金文档问答助手命令行入口。

用法：.venv\\Scripts\\fund-agent
"""

from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import PROJECT_ROOT, get_settings
from fund_agent.core.embeddings import build_embeddings
from fund_agent.core.llm import build_llm
from fund_agent.core.vectorstore import load_vectorstore
from fund_agent.domains.qa.chain import build_qa_chain

console = Console()


def main() -> None:
    # 加载 .env，让配置能读到 DeepSeek key 与数据库连接串。
    # 显式从项目根目录加载 .env，避免工作目录变化导致 key 读不到。
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    settings = get_settings()
    if not settings.deepseek_api_key:
        console.print("[red]请先在 .env 中配置 DEEPSEEK_API_KEY[/red]")
        raise SystemExit(1)

    # 组装：向量化 -> 向量库 -> 检索器 -> 问答链。
    embeddings = build_embeddings(settings.embedding_model)
    store = load_vectorstore(
        embeddings, settings.database_url, settings.pg_collection_name
    )
    retriever = store.as_retriever(search_kwargs={"k": 4})
    chain = build_qa_chain(build_llm(settings), retriever)

    console.print("[green]基金文档问答助手已启动，输入 exit 退出[/green]")
    while True:
        question = console.input("[bold cyan]你[/bold cyan]：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        try:
            answer = chain.invoke({"question": question})
        except Exception as exc:  # 网络/数据库异常时提示而不是直接崩溃
            console.print(f"[red]调用失败：{exc}[/red]")
            continue
        console.print(f"[bold green]助手[/bold green]：{answer}")


if __name__ == "__main__":
    main()

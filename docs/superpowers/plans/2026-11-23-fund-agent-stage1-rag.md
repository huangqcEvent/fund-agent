# 基金智能助手 阶段1：基金文档 RAG 问答 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成基金文档 RAG 问答的第一里程碑：加载示例基金文档、建立本地向量库、用 DeepSeek 带引用回答问题。

**Architecture:** 采用 src 布局的 Python 包，LangChain LCEL 组合「检索 -> 格式化 -> 提示词 -> 模型 -> 字符串输出」，PostgreSQL + pgvector 做向量库，fastembed 做本地中文向量化。

**Tech Stack:** Python 3.14（兼容则用，否则 3.12）、LangChain、langchain-openai、langchain-postgres、psycopg、fastembed、pydantic-settings、pytest、rich。

**Spec:** ../specs/2026-11-23-fund-agent-design.md

## Global Constraints

- Python >=3.11；优先 3.14，遇阻回退 3.12。
- DeepSeek 走 OpenAI 兼容协议，默认 base_url `https://api.deepseek.com`，默认模型 `deepseek-chat`。
- embedding 默认 `BAAI/bge-small-zh-v1.5`，使用本地 fastembed，不依赖 PyTorch。
- `.env` 不入库，`.env.example` 入库。
- 数据目录 `data/funds`（不入库）；向量库存 PostgreSQL + pgvector，连接串与集合名走 `.env`。
- 运行前需在目标数据库执行 `CREATE EXTENSION IF NOT EXISTS vector;`（或使用 `scripts/setup_pgvector.sql`）。
- 所有代码通过 `fund_agent.` 包名导入（src 布局），必须执行 `pip install -e .` 后运行。

---

## Task 1: 项目脚手架与依赖安装

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `README.md`

**Interfaces:**
- Produces: 可安装的 Python 包 `fund-agent`，命令行入口 `fund-agent` 与 `fund-agent-ingest`。

- [ ] **Step 1: 创建虚拟环境**

Run: `python -m venv .venv`

- [ ] **Step 2: 写入 pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "fund-agent"
version = "0.1.0"
description = "基金智能助手：Python Agent 学习项目"
requires-python = ">=3.11"
dependencies = [
  "langchain>=0.3",
  "langchain-openai>=0.2",
  "langchain-postgres>=0.0.19",
  "psycopg[binary]>=3.2",
  "langchain-text-splitters>=0.3",
  "fastembed>=0.4",
  "pydantic-settings>=2.4",
  "python-dotenv>=1.0",
  "rich>=13.7",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[project.scripts]
fund-agent = "fund_agent.cli:main"
fund-agent-ingest = "fund_agent.ingest:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 3: 写入 .gitignore**

```gitignore
.venv/
__pycache__/
*.pyc
.env
.vectorstore/
.pytest_cache/
```

- [ ] **Step 4: 写入 .env.example**

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
DATA_DIR=data/funds
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/fund_agent
PG_COLLECTION_NAME=fund_docs
TEMPERATURE=0.0
```

- [ ] **Step 5: 写入 README.md**

````markdown
# fund-agent

基金智能助手：以基金业务为背景，循序学习 Python Agent 开发（LangChain / LangGraph）。

## 阶段 1：基金文档 RAG 问答

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY
.venv\Scripts\fund-agent-ingest
.venv\Scripts\fund-agent
```
````

- [ ] **Step 6: 安装依赖并验证**

Run:

```powershell
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -c "import langchain, langchain_openai, langchain_postgres, fastembed, pydantic_settings, rich; print('ok')"
```

Expected: 输出 `ok`，无报错。

- [ ] **Step 7: 提交**

```bash
git add pyproject.toml .gitignore .env.example README.md
git commit -m "chore: 初始化 fund-agent 项目脚手架"
```

## Task 2: 配置模块

**Files:**
- Create: `src/fund_agent/__init__.py`
- Create: `src/fund_agent/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings`（pydantic-settings 配置类）与 `get_settings()`（带缓存的单例获取函数）。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.config import Settings, get_settings

def test_defaults():
    settings = Settings()
    assert settings.deepseek_base_url == "https://api.deepseek.com"
    assert settings.deepseek_model == "deepseek-chat"
    assert settings.embedding_model == "BAAI/bge-small-zh-v1.5"

def test_env_override(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.deepseek_api_key == "sk-test"
    assert settings.deepseek_model == "deepseek-reasoner"
    get_settings.cache_clear()
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`

Expected: FAIL（`fund_agent` 模块不存在）。

- [ ] **Step 3: 实现**

`src/fund_agent/__init__.py`：

```python
"""fund-agent 基金智能助手。"""

__version__ = "0.1.0"
```

`src/fund_agent/config.py`：

```python
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    data_dir: str = "data/funds"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/fund_agent"
    pg_collection_name: str = "fund_docs"
    temperature: float = 0.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`

Expected: 2 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent tests/test_config.py
git commit -m "feat(config): 添加 Settings 配置模块"
```

## Task 3: 基金文档加载器

**Files:**
- Create: `src/fund_agent/domains/__init__.py`
- Create: `src/fund_agent/domains/qa/__init__.py`
- Create: `src/fund_agent/domains/qa/loader.py`
- Test: `tests/test_loader.py`

**Interfaces:**
- Produces: `load_fund_documents(data_dir) -> list[Document]`，每个 Document 的 metadata 含 `source` 与 `name`。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.domains.qa.loader import load_fund_documents

def test_load_fund_documents(tmp_path):
    (tmp_path / "a.md").write_text("# 基金A\n风险等级 R3", encoding="utf-8")
    (tmp_path / "b.txt").write_text("基金B 净值 1.2", encoding="utf-8")
    (tmp_path / "ignore.csv").write_text("x,y", encoding="utf-8")

    docs = load_fund_documents(tmp_path)

    assert len(docs) == 2
    assert {d.metadata["name"] for d in docs} == {"a", "b"}
    assert all(d.metadata["source"].endswith((".md", ".txt")) for d in docs)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_loader.py -v`

Expected: FAIL（`load_fund_documents` 不存在）。

- [ ] **Step 3: 实现**

`src/fund_agent/domains/__init__.py` 与 `src/fund_agent/domains/qa/__init__.py` 均为空文件。

`src/fund_agent/domains/qa/loader.py`：

```python
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_fund_documents(data_dir: str | Path) -> list[Document]:
    root = Path(data_dir)
    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        documents.append(
            Document(
                page_content=text,
                metadata={"source": str(path), "name": path.stem},
            )
        )
    return documents
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_loader.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains tests/test_loader.py
git commit -m "feat(qa): 添加基金文档加载器"
```

## Task 4: 本地向量化封装

**Files:**
- Create: `src/fund_agent/core/__init__.py`
- Create: `src/fund_agent/core/embeddings.py`
- Test: `tests/test_embeddings.py`

**Interfaces:**
- Produces: `FastEmbedEmbeddings`（实现 LangChain `Embeddings` 接口）与 `build_embeddings(model_name) -> FastEmbedEmbeddings`。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.core.embeddings import FastEmbedEmbeddings, build_embeddings

class FakeModel:
    def embed(self, texts):
        return [[0.1] * 5 for _ in texts]

def test_embed_documents_shape(monkeypatch):
    monkeypatch.setattr(
        "fund_agent.core.embeddings.TextEmbedding",
        lambda model_name: FakeModel(),
    )
    embeddings = FastEmbedEmbeddings("fake-model")
    vectors = embeddings.embed_documents(["a", "b"])
    assert len(vectors) == 2
    assert all(len(v) == 5 for v in vectors)

def test_embed_query(monkeypatch):
    monkeypatch.setattr(
        "fund_agent.core.embeddings.TextEmbedding",
        lambda model_name: FakeModel(),
    )
    embeddings = build_embeddings("fake-model")
    assert len(embeddings.embed_query("问题")) == 5
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_embeddings.py -v`

Expected: FAIL（`FastEmbedEmbeddings` 不存在）。

- [ ] **Step 3: 实现**

`src/fund_agent/core/__init__.py` 为空文件。

`src/fund_agent/core/embeddings.py`：

```python
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


class FastEmbedEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self._model.embed(list(texts))]

    def embed_query(self, text):
        return list(self._model.embed([text]))[0].tolist()


def build_embeddings(model_name: str) -> FastEmbedEmbeddings:
    return FastEmbedEmbeddings(model_name=model_name)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_embeddings.py -v`

Expected: 2 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/core tests/test_embeddings.py
git commit -m "feat(core): 封装 fastembed 本地向量化"
```

## Task 5: DeepSeek LLM 工厂

**Files:**
- Create: `src/fund_agent/core/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Produces: `build_llm(settings: Settings) -> ChatOpenAI`，使用 DeepSeek 的 OpenAI 兼容配置。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.config import Settings
from fund_agent.core.llm import build_llm

def test_build_llm_uses_deepseek(monkeypatch):
    captured = {}

    def fake_chat_openai(**kwargs):
        captured.update(kwargs)
        return "fake-llm"

    monkeypatch.setattr("fund_agent.core.llm.ChatOpenAI", fake_chat_openai)
    settings = Settings(deepseek_api_key="sk-test")
    llm = build_llm(settings)

    assert llm == "fake-llm"
    assert captured["model"] == "deepseek-chat"
    assert captured["base_url"] == "https://api.deepseek.com"
    assert captured["api_key"] == "sk-test"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_llm.py -v`

Expected: FAIL（`build_llm` 不存在）。

- [ ] **Step 3: 实现**

`src/fund_agent/core/llm.py`：

```python
from langchain_openai import ChatOpenAI

from fund_agent.config import Settings


def build_llm(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=settings.temperature,
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_llm.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/core/llm.py tests/test_llm.py
git commit -m "feat(core): 添加 DeepSeek LLM 工厂"
```

## Task 6: 向量库与入库脚本

**Files:**
- Create: `src/fund_agent/core/vectorstore.py`
- Create: `src/fund_agent/domains/qa/ingest.py`
- Create: `src/fund_agent/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `load_fund_documents(data_dir)`, `build_embeddings(model_name)`, `Settings`。
- Produces: `split_documents(docs, chunk_size=800, chunk_overlap=100) -> list[Document]`、`build_vectorstore(chunks, embeddings, database_url, collection_name) -> PGVector`、`load_vectorstore(embeddings, database_url, collection_name) -> PGVector`、`ingest(data_dir=None, database_url=None, collection_name=None) -> tuple[int, str]`。

- [ ] **Step 1: 写失败测试**

```python
from langchain_core.documents import Document

from fund_agent.domains.qa.ingest import build_vectorstore, split_documents

def test_split_documents_preserves_metadata():
    doc = Document(page_content="这是基金文档内容。" * 60, metadata={"name": "示例基金A"})
    chunks = split_documents([doc], chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["name"] == "示例基金A" for c in chunks)

def test_build_vectorstore(monkeypatch):
    captured = {}

    def fake_from_documents(documents, embedding, connection, collection_name, **kwargs):
        captured["documents"] = documents
        captured["connection"] = connection
        captured["collection_name"] = collection_name
        return "fake-store"

    monkeypatch.setattr(
        "fund_agent.domains.qa.ingest.PGVector.from_documents",
        fake_from_documents,
    )
    chunks = [Document(page_content="x")]
    store = build_vectorstore(chunks, "fake-emb", "fake-url", "fake-collection")

    assert store == "fake-store"
    assert captured["connection"] == "fake-url"
    assert captured["collection_name"] == "fake-collection"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_ingest.py -v`

Expected: FAIL（`split_documents` 不存在）。

- [ ] **Step 3: 实现**

`src/fund_agent/core/vectorstore.py`：

```python
from langchain_postgres import PGVector


def load_vectorstore(embeddings, database_url: str, collection_name: str) -> PGVector:
    return PGVector(
        embeddings=embeddings,
        connection=database_url,
        collection_name=collection_name,
        use_jsonb=True,
    )
```

`src/fund_agent/domains/qa/ingest.py`：

```python
from pathlib import Path

from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fund_agent.config import get_settings
from fund_agent.core.embeddings import build_embeddings
from fund_agent.domains.qa.loader import load_fund_documents


def split_documents(docs, chunk_size: int = 800, chunk_overlap: int = 100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks, embeddings, database_url: str, collection_name: str) -> PGVector:
    return PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection=database_url,
        collection_name=collection_name,
        use_jsonb=True,
    )


def ingest(data_dir: str | None = None, database_url: str | None = None, collection_name: str | None = None) -> tuple[int, str]:
    settings = get_settings()
    data_dir = Path(data_dir or settings.data_dir)
    database_url = database_url or settings.database_url
    collection_name = collection_name or settings.pg_collection_name
    embeddings = build_embeddings(settings.embedding_model)
    docs = load_fund_documents(data_dir)
    chunks = split_documents(docs)
    build_vectorstore(chunks, embeddings, database_url, collection_name)
    return len(chunks), collection_name
```

`src/fund_agent/ingest.py`：

```python
from dotenv import load_dotenv
from rich.console import Console

from fund_agent.domains.qa.ingest import ingest


def main() -> None:
    load_dotenv()
    console = Console()
    count, collection_name = ingest()
    console.print(f"[green]已入库 {count} 个文档块，集合名：{collection_name}[/green]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_ingest.py -v`

Expected: 2 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/core/vectorstore.py src/fund_agent/domains/qa/ingest.py src/fund_agent/ingest.py tests/test_ingest.py
git commit -m "feat(qa): 添加向量库与入库脚本"
```

## Task 7: 提示词与 RAG 链

**Files:**
- Create: `src/fund_agent/domains/qa/prompt.py`
- Create: `src/fund_agent/domains/qa/chain.py`
- Test: `tests/test_chain.py`

**Interfaces:**
- Consumes: LangChain `Retriever` 与 `llm`（Runnable）。
- Produces: `qa_prompt`（ChatPromptTemplate）、`format_docs(docs) -> str`、`build_qa_chain(llm, retriever) -> Runnable`。

- [ ] **Step 1: 写失败测试**

```python
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from fund_agent.domains.qa.chain import build_qa_chain, format_docs

class FakeRetriever:
    def invoke(self, query, *args, **kwargs):
        return [
            Document(
                page_content="示例基金A风险等级为 R3",
                metadata={"name": "示例基金A"},
            )
        ]

def test_format_docs_includes_source():
    text = format_docs([Document(page_content="正文", metadata={"name": "示例基金A"})])
    assert "[1]" in text
    assert "示例基金A" in text

def test_build_qa_chain_answers(monkeypatch):
    fake_llm = RunnableLambda(lambda _: "根据资料，风险等级为 R3")
    chain = build_qa_chain(fake_llm, FakeRetriever())
    result = chain.invoke({"question": "基金A的风险等级？"})
    assert "R3" in result
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_chain.py -v`

Expected: FAIL（`build_qa_chain` 不存在）。

- [ ] **Step 3: 实现**

`src/fund_agent/domains/qa/prompt.py`：

```python
from langchain_core.prompts import ChatPromptTemplate

QA_SYSTEM = (
    "你是一名基金文档问答助手。请只依据用户提供的资料回答问题，"
    "并在每条结论后用 [编号] 标注来源。若资料不足以回答，请明确说明。"
)

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM),
        ("human", "资料：\n{context}\n\n问题：{question}"),
    ]
)
```

`src/fund_agent/domains/qa/chain.py`：

```python
from operator import itemgetter

from langchain_core.output_parsers import StrOutputParser

from fund_agent.domains.qa.prompt import qa_prompt


def format_docs(docs) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("name", doc.metadata.get("source", "未知来源"))
        blocks.append(f"[{i}] {doc.page_content}\n（来源：{source}）")
    return "\n\n".join(blocks)


def build_qa_chain(llm, retriever):
    context_chain = itemgetter("question") | retriever | format_docs
    return (
        {"context": context_chain, "question": itemgetter("question")}
        | qa_prompt
        | llm
        | StrOutputParser()
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_chain.py -v`

Expected: 2 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/qa/prompt.py src/fund_agent/domains/qa/chain.py tests/test_chain.py
git commit -m "feat(qa): 添加提示词与 RAG 链"
```

## Task 8: CLI 入口与示例数据

**Files:**
- Create: `src/fund_agent/cli.py`
- Create: `data/funds/示例基金A_招募说明书摘要.md`
- Create: `data/funds/示例基金B_2026Q3季度报告.md`

**Interfaces:**
- Consumes: `get_settings()`, `build_embeddings()`, `build_llm()`, `load_vectorstore()`, `build_qa_chain()`。
- Produces: 命令行交互入口 `fund-agent`。

- [ ] **Step 1: 写入 CLI**

`src/fund_agent/cli.py`：

```python
from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import get_settings
from fund_agent.core.embeddings import build_embeddings
from fund_agent.core.llm import build_llm
from fund_agent.core.vectorstore import load_vectorstore
from fund_agent.domains.qa.chain import build_qa_chain

console = Console()


def main() -> None:
    load_dotenv()
    settings = get_settings()
    if not settings.deepseek_api_key:
        console.print("[red]请先在 .env 中配置 DEEPSEEK_API_KEY[/red]")
        raise SystemExit(1)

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
        except Exception as exc:
            console.print(f"[red]调用失败：{exc}[/red]")
            continue
        console.print(f"[bold green]助手[/bold green]：{answer}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 写入示例数据**

`data/funds/示例基金A_招募说明书摘要.md`：

```markdown
# 示例稳健增利混合型证券投资基金 招募说明书摘要

基金代码：001234
基金类型：混合型
风险等级：R3（中风险）
投资目标：在控制回撤的前提下，追求长期稳健增值。
投资范围：股票资产占基金资产的比例为 0%-40%，债券及货币市场工具合计不低于 60%。
业绩比较基准：中债综合财富指数收益率×80% + 沪深300指数收益率×20%。
基金经理：张三，具有 12 年证券从业经验。
管理费率：1.0%/年；托管费率：0.2%/年。
```

`data/funds/示例基金B_2026Q3季度报告.md`：

```markdown
# 示例科技成长股票型证券投资基金 2026 年第三季度报告

基金代码：005678
基金类型：股票型
风险等级：R4（中高风险）
报告期：2026年7月1日至2026年9月30日
本期净值增长率：8.5%
业绩比较基准增长率：6.2%
投资策略：重点投资于科技成长行业，包括人工智能、半导体与高端制造。
基金经理：李四，专注科技行业研究。
```

- [ ] **Step 3: 执行入库并验证**

Run: `.venv\Scripts\fund-agent-ingest`

Expected: 输出 `已入库 N 个文档块，向量库位置：.vectorstore`（首次运行会下载 embedding 模型，需要网络）。

- [ ] **Step 4: 配置 key 并冒烟验证**

Run: `.venv\Scripts\fund-agent`

Expected: 输入「示例基金A的风险等级是多少？」后，回答包含 R3 与来源标注。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/cli.py data/funds
git commit -m "feat(cli): 添加命令行交互入口与示例基金文档"
```

## Task 9: 全量测试与收尾

**Files:**
- Modify: `README.md`（如快速启动步骤有出入则校正）

**Interfaces:**
- Consumes: 全部既有模块。

- [ ] **Step 1: 运行全量测试**

Run: `.venv\Scripts\python -m pytest -v`

Expected: 全部测试通过。

- [ ] **Step 2: 核对 .gitignore 生效**

Run: `git status --short`

Expected: `.env`、`.vectorstore/`、`.venv/` 不出现在未跟踪列表中。

- [ ] **Step 3: 提交收尾**

```bash
git add -A
git commit -m "test: 阶段1 全量测试通过"
```

# fund-agent

基金智能助手：以基金业务为背景，循序渐进学习 Python Agent 开发（LangChain / LangGraph）。

## 阶段 1：基金文档 RAG 问答

本阶段实现一个「基金文档问答助手」：把基金公告、季报等文档切分后做向量化，存入 PostgreSQL 的 pgvector 向量库，再用 DeepSeek 根据检索到的片段回答问题并标注来源。

### 技术栈

- Python 3.14 + venv
- LangChain（LCEL 链式编排）
- langchain-openai（DeepSeek 走 OpenAI 兼容协议）
- langchain-postgres + PostgreSQL pgvector（向量库）
- fastembed（本地中文向量化）
- pytest（测试）

### 前置条件

需要一个开启了 pgvector 扩展的 PostgreSQL 数据库。可以先在目标库里执行一次：

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

也提供了脚本 [scripts/setup_pgvector.sql](scripts/setup_pgvector.sql)。

### 快速开始（PowerShell）

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env
# 编辑 .env：填入 DEEPSEEK_API_KEY 和 DATABASE_URL
.venv\Scripts\fund-agent-ingest
.venv\Scripts\fund-agent
```

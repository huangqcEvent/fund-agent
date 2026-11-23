# fund-agent

基金智能助手：以基金业务为背景，循序渐进学习 Python Agent 开发（LangChain / LangGraph）。

## 阶段 1：基金文档 RAG 问答

本阶段实现一个「基金文档问答助手」：把基金公告、季报等文档切分后做向量化，存入本地 Chroma，再用 DeepSeek 根据检索到的片段回答问题并标注来源。

快速开始（PowerShell）：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY
.venv\Scripts\fund-agent-ingest
.venv\Scripts\fund-agent
```

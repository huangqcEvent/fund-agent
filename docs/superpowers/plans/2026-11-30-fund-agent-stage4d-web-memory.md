# 阶段4D：Web UI、持久记忆与面试材料实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把阶段 4A-4C 包装成面试可演示的 Web 产品：三栏聊天界面、Trace 面板、PostgreSQL 持久记忆、一键启动和固定演示脚本。

**Architecture:** FastAPI 用 lifespan 管理 PostgresSaver，失败时回退 MemorySaver；浏览器端负责聊天、Demo 场景和 Trace 展示；产品/知识/工具能力复用 4B-4C。

**Tech Stack:** FastAPI、静态 HTML/CSS/JS、LangGraph PostgresSaver、PostgreSQL、pytest。

**Spec:** `../specs/2026-11-30-fund-agent-stage4-sales-assistant-design.md`

## Global Constraints

- 保留 4A-4C 全部功能与测试。
- PostgreSQL 不可用时必须回退 MemorySaver，并健康检查显示当前模式。
- Web 页面不依赖外部 CDN，面试现场可离线演示。
- `/chat` 必须展示意图、工具、来源、澄清状态和耗时。
- 一键启动脚本必须自动打开浏览器。
- 所有演示数据仍是本地 mock 数据，不构成投资建议。

---

## Task 1: PostgreSQL Checkpointer

**Files:**
- Modify: `pyproject.toml`
- Create: `src/fund_agent/domains/sales/checkpoint.py`
- Modify: `src/fund_agent/config.py`
- Modify: `.env.example`
- Test: `tests/test_sales_checkpoint.py`

**Interfaces:**
- Produces: `sales_checkpointer() -> contextmanager[(checkpointer, mode)]`。
- 模式：`postgres` 或 `memory`。

- [ ] **Step 1: 增加依赖和配置**

`pyproject.toml`：

```toml
"langgraph-checkpoint-postgres>=3.2",
```

`Settings`：

```python
sales_checkpointer: str = "postgres"
```

`.env.example`：

```dotenv
SALES_CHECKPOINTER=postgres
```

- [ ] **Step 2: 实现 checkpointer**

```python
"""销售助手的 checkpointer 选择。"""

from contextlib import contextmanager

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from fund_agent.config import get_settings


@contextmanager
def sales_checkpointer():
    settings = get_settings()
    if settings.sales_checkpointer == "postgres":
        uri = settings.database_url.replace(
            "postgresql+psycopg://", "postgresql://"
        )
        try:
            with PostgresSaver.from_conn_string(uri) as saver:
                saver.setup()
                yield saver, "postgres"
                return
        except Exception:
            pass
    yield MemorySaver(), "memory"
```

- [ ] **Step 3: 测试**

```python
from fund_agent.domains.sales.checkpoint import sales_checkpointer


def test_checkpointer_factory():
    with sales_checkpointer() as (saver, mode):
        assert saver is not None
        assert mode in {"postgres", "memory"}
```

- [ ] **Step 4: 运行测试并提交**

Run: `.venv\Scripts\python -m pytest tests/test_sales_checkpoint.py -v`

```bash
git add pyproject.toml .env.example src/fund_agent/config.py src/fund_agent/domains/sales/checkpoint.py tests/test_sales_checkpoint.py
git commit -m "feat(sales): 添加PostgreSQL持久记忆"
```

## Task 2: API lifespan 与健康信息

**Files:**
- Modify: `src/fund_agent/domains/sales/api.py`
- Test: `tests/test_sales_api.py`

**Interfaces:**
- `/health` 增加 `checkpointer` 字段。
- `/chat` 增加 `latency_ms`。

- [ ] **Step 1: API 使用 lifespan**

```python
@asynccontextmanager
async def lifespan(app):
    external = app.state.external_graph
    if external is not None:
        app.state.graph = external
        app.state.checkpointer_mode = "injected"
        yield
        return
    with sales_checkpointer() as (checkpointer, mode):
        app.state.checkpointer_mode = mode
        app.state.graph = build_runtime_graph(checkpointer)
        yield
```

- [ ] **Step 2: 测试 FakeGraph 模式**

健康检查仍为 200，聊天仍返回 answer、intent、trace、state、latency_ms。

- [ ] **Step 3: 运行测试并提交**

```bash
git add src/fund_agent/domains/sales/api.py tests/test_sales_api.py
git commit -m "feat(sales): 接入持久checkpointer与耗时信息"
```

## Task 3: Web 聊天界面与 Trace 面板

**Files:**
- Create: `src/fund_agent/domains/sales/web/index.html`
- Create: `src/fund_agent/domains/sales/web/styles.css`
- Create: `src/fund_agent/domains/sales/web/app.js`
- Modify: `src/fund_agent/domains/sales/api.py`

**Interfaces:**
- `GET /` 返回页面。
- `/static/*` 提供静态资源。

- [ ] **Step 1: 页面结构**

三栏布局：场景/新会话、聊天区、Trace 区。

场景按钮固定六条：

1. 单产品查询
2. 多产品对比
3. 推荐第一步
4. 推荐补充画像
5. 销售话术
6. 非投资问题

- [ ] **Step 2: 前端请求**

```javascript
const res = await fetch("/chat", {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({session_id: sessionId, message})
});
const data = await res.json();
renderAnswer(data.answer);
renderTrace(data);
```

- [ ] **Step 3: Trace 展示**

显示 intent、rewritten_query、missing_fields、tool_events、sources、latency_ms、checkpointer 状态。

- [ ] **Step 4: 简单 Markdown 渲染**

前端实现表格、标题、加粗和换行渲染，不依赖 CDN。

- [ ] **Step 5: 测试与提交**

增加 `GET /` 返回 200 和静态资源存在性测试。

```bash
git add src/fund_agent/domains/sales/web src/fund_agent/domains/sales/api.py tests/test_sales_web.py
git commit -m "feat(sales): 添加Web聊天与Trace面板"
```

## Task 4: 一键启动与面试材料

**Files:**
- Create: `start-sales.bat`
- Create: `docs/interview-sales-demo.md`
- Create: `scripts/smoke_sales.py`
- Modify: `README.md`

- [ ] **Step 1: 启动脚本**

```bat
@echo off
cd /d "%~dp0"
start "fund-agent-sales-api" ".venv\Scripts\fund-agent-sales-api.exe"
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:8000/
```

- [ ] **Step 2: 面试脚本**

文档包含：

- 5 分钟演示顺序
- 每个场景的输入和讲解点
- 架构图
- 为什么是 Agentic Workflow 而不是单一大 Agent
- RAG、工具、状态、记忆、合规分别怎么讲
- 常见追问与回答

- [ ] **Step 3: 冒烟脚本**

`scripts/smoke_sales.py` 使用 httpx 顺序调用：

- 单产品查询
- 多产品对比
- 推荐两轮
- 销售话术
- 非投资问题

---

## Task 5: 真实持久化与浏览器验收

- [ ] 启动 API，确认 `/health` 显示 `postgres`
- [ ] 用同一个 session 完成推荐第一轮，停止 API，重启，再发第二轮，确认状态恢复
- [ ] 打开首页，检查三栏布局、场景按钮、Markdown 表格和 Trace 面板
- [ ] 运行全量测试
- [ ] 更新 README 并提交

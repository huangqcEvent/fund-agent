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

也可以直接双击项目根目录下的 `start-rag.bat` 启动，它会先切到项目根目录再运行。

## 导入公司 UAT 数据到本地 PostgreSQL

Agent 运行时不直连公司数据库。UAT 只作为离线数据源，导入到独立的
`uat_snapshot` schema，避免覆盖 `public` 中的演示数据。

```powershell
# .env 中配置只读的 UAT_DATABASE_URL 后执行
.venv\Scripts\fund-agent-uat-export --max-funds 20

# 指定产品代码和净值起始日期
.venv\Scripts\fund-agent-uat-export --fund-codes SEY507,SGZ555 --nav-start-date 2022-01-01

# 切换 Agent 使用 UAT 快照：在 .env 中设置
# SALES_SCHEMA=uat_snapshot
```

导出内容包括基金产品、业绩指标、净值历史、管理人公司资料、基金经理资料和
基金文档元数据。每次导入在事务内替换快照数据，并保留批次历史，避免不同批次
的产品混在一起。

## 阶段 2：基金分析助手（工具调用）

阶段 2 增加了基金档案、净值、收益率和持仓查询工具。Agent 会自己决定调用哪个工具，并用代码计算收益率和最大回撤。

提问时可以直接用基金代码（如 `005678`），也可以用短名（如 `示例基金B`）。

也可以直接双击项目根目录下的 `start-analyst.bat` 启动，避免工作目录问题。

交互式使用：

```powershell
.venv\Scripts\fund-agent-analyst
```

单次提问：

```powershell
.venv\Scripts\fund-agent-analyst --question "示例基金B从2026-08-20到2026-11-20的收益率和最大回撤是多少？"
```

## 阶段 3：基金配置建议（LangGraph）

阶段 3 用 LangGraph 组织多轮流程：先收集风险承受能力和投资期限，信息不足时追问，信息完整后生成配置比例和解释。

交互式使用：

```powershell
.venv\Scripts\fund-agent-advisor
```

多轮示例：

```text
你：我想做基金配置
助手：请补充风险承受能力（R1-R5）、投资期限（多少个月）。
你：R3，12个月，5万
助手：给出配置表、解释和免责声明
```

脚本化多轮（避免 Windows 管道中文编码问题）：

```powershell
.venv\Scripts\fund-agent-advisor --questions "我想做基金配置" "R3，12个月，5万"
```

## 阶段 4A：私募 AI 专家核心接口

阶段 4A 提供 6 类意图路由、会话状态和推荐场景澄清恢复。

```powershell
.venv\Scripts\fund-agent-sales-api
```

浏览器访问 `http://127.0.0.1:8000/docs`，调用 `POST /chat`。

请求体：

```json
{"session_id": "demo", "message": "帮我推荐几款产品"}
```

两轮澄清演示：使用同一个 `session_id`，第一轮会追问金额、风险和期限；第二轮发送：

```json
{"session_id": "demo", "message": "100万，中等风险，1年"}
```

第二轮会恢复推荐意图，输出完整的客户画像，并把 `clarification_pending` 置为 `false`。

### 阶段 4B：销售知识库与单产品查询

先入库销售知识：

```powershell
.venv\Scripts\fund-agent-sales-ingest
```

再调用 `/chat`：

```json
{"session_id": "demo-single", "message": "方德稳健增利一号的管理费、锁定期和近一年收益是多少？"}
```

回答会包含产品要素、业绩数据、数据日期和知识来源。

### 阶段 4C：对比、推荐与销售话术

多产品对比：

```json
{"session_id": "demo-compare", "message": "对比方德稳健增利一号和方德科技成长二号的最大回撤、近一年收益和起投额。"}
```

推荐场景使用同一个 `session_id`：

```json
{"session_id": "demo-recommend", "message": "帮我推荐几款产品"}
{"session_id": "demo-recommend", "message": "100万，中等风险，1年"}
```

第二轮会输出风险匹配的初步候选，并提示仍需确认最大回撤、流动性和收益目标。

推荐分支使用真正的 FunctionCalling 局部 Agent：模型自主选择产品、要素和业绩工具，再由代码校验基金代码、风险等级和事实数据。

### 数据源：PostgreSQL

把销售 mock 数据写入 PostgreSQL：

```powershell
.venv\Scripts\fund-agent-sales-db-seed
```

默认 `SALES_DATA_SOURCE=postgres`，使用 `sales_product_elements`、`sales_product_performance`、`sales_nav_history` 三张表。数据库不可用时自动回退 CSV。

当前销售工具包括：基金代码解析、产品要素、基本业绩、区间业绩、产品列表、产品搜索、净值历史、经理产品和当前时间。

销售话术：

```json
{"session_id": "demo-sales", "message": "怎么把方德稳健增利一号推荐给一个稳健型客户？"}
```

回答会包含客户适配、风险边界、产品事实、历史业绩口径和合规提示。

## 阶段 4D：Web 界面与持久记忆

一键启动并打开浏览器：

```powershell
.\start-sales.bat
```

页面地址：`http://127.0.0.1:8000/`

默认使用 PostgreSQL checkpointer，保存多轮会话；数据库不可用时自动回退到内存模式。`/health` 会显示当前 checkpointer 类型。

面试演示流程和常见追问见 [面试演示指南](docs/interview-sales-demo.md)。

如果主要是面试时口头讲解，而不是现场操作 UI，优先看 [面试讲解稿](docs/interview-talk-guide.md)。

也可以通过脚本跑完整冒烟：

```powershell
.venv\Scripts\python scripts\smoke_sales.py
```

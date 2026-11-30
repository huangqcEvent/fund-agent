# 阶段 4：私募 AI 专家（面试版）设计

- 日期：2026-11-30
- 状态：待评审
- 参考系统：内部 Dify「私募AI专家」Chatflow
- 前置分支：`codex/fund-agent-stage3`

## 1. 背景

内部 Dify 工作流包含 58 个节点、66 条边，核心能力包括：

- 问题改写和 6 类意图识别。
- 单产品/公司查询、多产品对比、产品推荐、销售话术、澄清、非投资问题六条分支。
- 产品知识库检索、产品工具调用、区间业绩和产品要素查询。
- 会话变量、澄清状态、上一轮摘要和 5 轮记忆。
- 多产品并行迭代和严格的最终回答生成。

本项目要复刻的是这些**行为和交互效果**，不是 Dify 编辑器本身，也不要求节点数量完全一致。

## 2. 目标

做出一个面试可演示的「私募 AI 专家」：

- 能识别用户意图并路由到不同处理链。
- 能处理单产品查询、多产品对比、产品推荐、销售话术、澄清和非投资问题。
- 能调用基金产品工具和知识库，回答中带数据口径与来源。
- 能在信息不足时追问，补齐后恢复原任务。
- 能保留多轮会话状态，并在回答后生成上一轮摘要。
- 提供 Web 聊天界面和可观测面板，展示意图、工具、来源和状态。
- 提供固定的面试演示脚本和一键启动方式。

## 3. 非目标

- 不复制 Dify 的 58 个节点和可视化编排器。
- 不接真实客户、真实持仓或真实交易系统。
- 不承诺收益，不生成投资建议。
- 不实现生产级权限、审批和风控；只保留必要的合规护栏。
- 不追求一次覆盖所有边缘业务，先覆盖面试高频场景。

## 4. 功能对齐矩阵

| Dify 能力 | 本项目实现 |
|---|---|
| 问题改写 | `rewrite_query` 节点 |
| 6 类意图分类 | `classify_intent` + 条件边 |
| 会话变量 | LangGraph `SalesState` + checkpointer |
| 澄清/纠错 | `clarify` 节点 + `clarification_pending` |
| 3 个知识库 | pgvector 中按 `source_type` 区分产品/管理人/尽调文档 |
| 产品工具 | 6 个本地 Tool |
| Function Calling Agent | 推荐子图内使用显式工具调用循环 |
| 多产品并行 | LangGraph `Send` 并行 fan-out |
| 上一轮摘要 | `summarize_conversation` 节点 |
| 最终回答 | `compose_answer` 节点 + 合规规则 |
| 工作流可视化 | Web 右侧 Trace 面板 |

## 5. 总体架构

```text
Web Chat
  -> FastAPI /chat
     -> LangGraph Sales Graph
          rewrite_query
          -> classify_intent
          -> route_intent
               single_query
               compare_products
               recommend_products
               sales_talk
               clarify
               other
          -> compose_answer
          -> summarize_conversation
          -> final_answer
```

新增 `domains/sales`：

- `models.py`：意图枚举、客户画像、产品候选、状态模型。
- `intent.py`：问题改写与意图分类。
- `tools.py`：基金产品工具。
- `knowledge.py`：知识库检索适配。
- `graph.py`：LangGraph 主图与子图。
- `api.py`：FastAPI 接口。
- `web/`：聊天页、Trace 面板和演示场景按钮。

## 6. 状态设计

```python
class SalesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    rewritten_query: str
    current_intent: str
    current_product_name: str
    current_product_names: list[str]
    current_company_name: str
    current_client_profile: dict
    clarification_pending: bool
    clarification_type: str
    pending_intent: str
    missing_fields: list[str]
    answer_instruction: str
    branch_result: str
    sources: list[dict]
    tool_events: list[dict]
    final_answer: str
    last_answer_summary: str
```

状态由 LangGraph checkpointer 按 `session_id` 保存。

## 7. 意图分类

与 Dify 保持一致，分为 6 类：

1. `single_query`：单产品/公司查询。
2. `compare`：多产品对比。
3. `recommend`：产品推荐。
4. `sales_talk`：销售话术。
5. `clarify`：需要澄清或纠错。
6. `other`：非投资类问题。

分类不依赖纯关键词，使用结构化输出；无法确定时归入 `clarify`。

## 8. 澄清恢复协议

当缺少关键字段时：

```text
clarification_pending = true
pending_intent = 原意图
missing_fields = ["investment_amount", "risk_preference"]
```

下一轮用户补充信息后：

1. 不重新做一次完整的意图分类，优先恢复 `pending_intent`。
2. 合并已有的客户画像和产品信息。
3. 缺失字段全部满足后清空澄清状态，继续原分支。

面试演示必须展示一次「先追问、再恢复」。

## 9. 产品工具

| 工具 | 用途 |
|---|---|
| `current_time` | 获取当前日期，保证“近一年/今年以来”等口径正确 |
| `get_product_list` | 按收益、回撤、策略筛选产品 |
| `get_fund_code` | 产品名称/简称解析基金代码 |
| `get_product_key_elements` | 费用、起投额、锁定期、开放日、风险等级 |
| `get_fund_performance_data` | 基本业绩、净值、回撤、夏普等 |
| `get_fund_performance_over_period` | 指定区间业绩 |

数字一律由代码/工具计算，模型不得自行编造。

## 10. 知识库

使用一个 pgvector collection，通过 metadata 区分三类资料：

- `product`：方德销售-产品资料库。
- `manager`：方德销售-管理人介绍。
- `dd_note`：方德销售-尽调笔记。

检索结果必须带 `source_type`、文档标题和片段，前端 Trace 面板展示。

## 11. 分支处理

### single_query

提取产品/公司 -> 知识库检索 -> 产品代码解析 -> 查询产品要素和业绩 -> 汇总。

### compare

提取多个产品 -> 缺产品则追问 -> 用 `Send` 并行查询每个产品 -> 汇总对比表 -> 生成对比结论。

### recommend

提取客户画像 -> 硬性信息不足则追问；软性信息不足则标记 `preliminary` -> 产品列表和业绩工具 -> 推荐 Agent -> 结构化推荐结果。

推荐模式：

- `needMoreInfo`：硬性信息不足，不推荐具体产品。
- `preliminary`：可初步推荐，但必须列出缺失项和追问。
- `final`：信息完整，才能输出正式推荐。

### sales_talk

提取产品和客户画像 -> 检索产品/管理人资料 -> 生成合规销售话术，明确风险边界。

### clarify

根据缺失字段生成追问，不编造产品信息。

### other

简短回应非投资问题，并引导回基金业务。

## 12. 最终回答器

最终回答节点只能使用 `branch_result`、工具结果和知识库来源，不得新增事实。必须：

- 不承诺收益，不使用“保本、稳赚、无风险”。
- 历史业绩必须说明区间。
- 推荐类回答说明适合客户类型、推荐理由和风险边界。
- 初步推荐不得改写为核心推荐。
- 不暴露节点名、变量名和内部工具调用。
- 末尾保留合规提示。

## 13. Web 界面

页面分三块：

- 左侧：会话列表和 Demo 场景按钮。
- 中间：聊天对话。
- 右侧：Trace 面板，展示意图、改写后的问题、工具调用、知识来源、当前状态和耗时。

面试版不要求像素级复刻 Dify，重点是让流程可见、可讲清楚。

## 14. 面试演示脚本

### 场景 1：单产品查询

> 方德稳健增利一号的管理费、锁定期和近一年收益是多少？

展示：意图分类、产品代码解析、知识检索、产品要素和业绩工具、来源引用。

### 场景 2：多产品对比

> 对比方德稳健增利一号和方德科技成长二号的最大回撤、近一年收益和起投额。

展示：多产品参数提取、并行查询、对比表。

### 场景 3：推荐 + 澄清恢复

第一轮：

> 帮我推荐几款产品。

助手追问金额、风险偏好、期限等。

第二轮：

> 计划投 100 万，中等风险，1 年，最大回撤不超过 10%。

展示：恢复待推荐任务、筛选产品、输出初步/正式推荐。

### 场景 4：销售话术

> 怎么把方德稳健增利一号推荐给一个稳健型客户？

展示：客户画像、产品资料、合规话术。

### 场景 5：非投资问题

> 今天天气怎么样？

展示：正确识别为非投资问题并引导回业务范围。

## 15. 阶段拆分

### 4A：核心状态机与澄清恢复

- 意图分类、问题改写、状态模型。
- 6 类分支骨架。
- 澄清状态和恢复。
- FastAPI `/chat` 和 `/health`。
- 基础 Trace 数据。

### 4B：知识库与单产品/公司查询

- pgvector 知识库。
- 产品工具适配层。
- 产品代码解析、产品要素和业绩查询。
- 来源引用。

### 4C：对比、推荐和销售话术

- 多产品并行查询。
- 推荐 Agent 和推荐模式。
- 销售话术分支。
- 最终回答器。

### 4D：Web UI、持久记忆与面试材料

- 聊天页和 Trace 面板。
- PostgreSQL checkpointer。
- 演示数据、固定脚本和一键启动。
- 评测用例和面试讲解文档。

## 16. 验收标准

- 5 个面试场景可稳定复现。
- 6 类意图都能正确路由。
- 澄清后能恢复原任务。
- 多产品对比能并行查询并汇总。
- 数字来自工具，不出现模型编造。
- 回答带数据口径、来源和合规提示。
- 全量测试通过，README 有一键启动和面试讲解。

## 17. 风险

- 全量复刻 Dify 的业务规则成本高，必须按场景优先级取舍。
- LLM 分类和参数抽取可能出现误判，需要评测集和兜底。
- 多轮状态变量多，容易出现覆盖和丢失，需要单测。
- 推荐类场景合规风险最高，必须限制措辞和推荐模式。
- 面试演示不能依赖内网 Dify；全部使用本地 mock 数据和本地服务。

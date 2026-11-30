# 阶段 3：基金配置建议（LangGraph）设计

- 日期：2026-11-30
- 状态：待评审
- 前置设计：`2026-11-23-fund-agent-design.md`、`2026-11-23-fund-agent-stage2-tools-design.md`
- 前置分支：`codex/fund-agent-stage2`

## 1. 背景与目标

阶段 1 完成了单轮 RAG 文档问答，阶段 2 完成了工具调用。阶段 3 引入 LangGraph，实现一个有状态、多步骤的基金配置流程：

```text
风险测评 -> 基金筛选 -> 配置比例 -> 解释说明
```

本阶段重点不是给出真实投资建议，而是学习以下能力：

- `StateGraph`：用状态图组织多个节点。
- 条件边：信息不足时先追问，信息完整时继续分析。
- 多轮状态：用户分几次提供信息，图能记住前几轮内容。
- Checkpointer：保存会话状态，让后续轮次接着执行。
- 规则计算与模型解释分离：配置比例由代码生成，模型只负责说明。

## 2. 非目标与合规边界

- 只使用 mock 数据和教学规则，不接真实产品、不构成投资建议。
- 不做收益预测、择时判断或个性化荐股。
- 不引入真实客户信息；示例金额和风险偏好在本地运行。
- 本阶段使用 `MemorySaver` 保存当前进程内的会话；跨进程持久化留到阶段 3.5，用 PostgreSQL checkpointer 扩展。
- 不做复杂组合优化，配置规则保持可解释、可测试。

所有最终回答都必须包含一句：本结果仅为教学演示，不构成投资建议。

## 3. 用户场景

用户可以一次说完整：

> 我风险承受能力是 R3，投资期限 1 年，计划投 5 万元，给我一个基金配置建议。

也可以分多轮：

```text
用户：我想做一个基金配置。
助手：请告诉我风险承受能力（R1-R5）和投资期限（月）。
用户：R3，1 年。
助手：（继续筛选基金并生成配置）
```

## 4. 总体架构

新增 `domains/advisory` 业务域，阶段 1、2 保持可用：

```text
Advisor CLI
  -> LangGraph StateGraph
       parse_profile（提取风险信息）
          -> 信息不足：ask_clarification -> END
          -> 信息完整：select_funds
                        -> build_allocation
                        -> explain
                        -> END
```

核心文件：

- `models.py`：`RiskProfile`、`AllocationItem` 等数据模型。
- `allocation.py`：确定性的配置比例规则。
- `graph.py`：LangGraph 状态、节点、条件边和 checkpointer。
- `advisor_cli.py`：多轮命令行入口。

## 5. 数据补充

在现有 `data/market` 增加两只低风险 mock 基金，覆盖 R1-R5：

- `003456` 示例基金C：债券型，R2。
- `006789` 示例基金D：货币型，R1。

`FundDataRepository` 新增：

```python
list_funds(max_risk: int | None = None) -> list[dict]
```

返回基金代码、全名、短名、类型和风险等级，供筛选节点使用。

## 6. LangGraph 状态

```python
class AdvisoryState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    risk_tolerance: int | None       # 1-5
    horizon_months: int | None
    amount: float | None
    goal: str | None
    missing_fields: list[str]
    eligible_funds: list[dict]
    allocation: list[dict]
    final_answer: str
```

`messages` 使用 `add_messages` reducer，保证多轮消息追加而不是覆盖。其余字段由各节点增量更新。

## 7. 节点与边

### parse_profile

从完整消息历史中提取风险信息：

- `risk_tolerance`：1-5。
- `horizon_months`：正整数。
- `amount`：可选金额。
- `goal`：可选目标。

使用 DeepSeek 的结构化输出（Pydantic `RiskProfile`）完成提取。DeepSeek 不支持默认的 `response_format`，因此使用 `method="function_calling"`。模型没有提取到的字段返回 `None`。

### route_after_parse

- 缺少 `risk_tolerance` 或 `horizon_months`：进入 `ask_clarification`。
- 信息完整：进入 `select_funds`。

### ask_clarification

用确定性文案追问缺失字段，不调用模型，保证稳定。

### select_funds

调用 `repo.list_funds(max_risk=risk_tolerance)`，只保留风险等级不高于用户风险承受能力的基金。

### build_allocation

调用纯函数 `build_allocation(...)` 生成配置比例。比例由代码计算，模型不参与。

### explain

把风险信息、候选基金和配置比例交给模型，生成中文说明，并强制附加免责声明。

## 8. 配置规则

基础配置（百分比）：

| 风险承受能力 | 006789 货币 | 003456 债券 | 001234 混合 | 005678 股票 |
|---|---:|---:|---:|---:|
| R1 | 100 | 0 | 0 | 0 |
| R2 | 30 | 70 | 0 | 0 |
| R3 | 0 | 40 | 60 | 0 |
| R4 | 0 | 20 | 30 | 50 |
| R5 | 0 | 10 | 20 | 70 |

调整规则：

- 投资期限小于 12 个月：从最高风险候选基金（`005678` 优先，否则 `001234`）转移 10 个百分点到债券基金 `003456`。
- 投资期限大于等于 36 个月：从债券基金 `003456` 转移 5 个百分点到股票基金 `005678`；若没有 `005678`，则转到混合基金 `001234`。
- 如果目标基金不在候选池，跳过该调整。
- 最终按候选基金的可用权重归一化到 100%，保留 1 位小数。
- 如果用户填写金额，按比例计算每只基金的参考金额。

## 9. 多轮记忆

使用 LangGraph `MemorySaver`：

- 每个 CLI 会话使用一个稳定的 `thread_id`。
- 第一轮缺少信息时，图停在 `ask_clarification`，但状态已 checkpoint。
- 第二轮用户补充信息时，图从 checkpoint 恢复消息历史并继续。
- 只保存当前进程内的会话；CLI 退出后清空。跨进程持久化在阶段 3.5 用 PostgreSQL checkpointer。

## 10. 错误处理

- 风险等级不在 R1-R5：要求用户重新提供。
- 投资期限不是正整数：要求重新提供。
- 找不到符合风险等级的基金：返回明确错误，不生成配置。
- 模型结构化提取失败：返回「暂时无法识别，请按 R3、12 个月这样的格式提供」。
- 配置比例校验失败：直接报错，不输出错误配置。

## 11. 测试策略

- `test_allocation.py`：R3/R4 权重、期限调整、总和 100%。
- `test_advisory_graph.py`：第一轮信息不足进入追问；第二轮补齐后进入配置和解释。
- 使用假的 profile parser、explainer 和 Repository，不依赖真实 DeepSeek。
- 端到端：用真实 DeepSeek 分两轮完成一次风险测评和配置。

## 12. 分支与提交

- 从 `codex/fund-agent-stage2` 拉出 `codex/fund-agent-stage3`。
- 每个任务一个提交。
- 远程仓库仍然等整体开发完成后再统一上传。

## 13. 验收标准

- 阶段 1、2 的全部测试仍然通过。
- 新增测试全部通过。
- CLI 能分多轮收集风险信息，并在第二轮生成配置。
- 配置比例总和为 100%，且只包含风险等级匹配的基金。
- 最终回答包含配置表、解释和免责声明。

## 14. 学习点与 Java 类比

- `StateGraph` = 状态机 / 工作流引擎。
- 节点 = 一个处理步骤（类似 Handler / Processor）。
- 条件边 = 根据状态选择下一个节点。
- `AdvisoryState` = 共享上下文对象 / WorkflowContext。
- Checkpointer = 流程状态快照，类似工作流引擎的持久化执行状态。
- `MemorySaver` = 进程内快照存储。

## 15. 风险

- 配置规则是教学简化，不代表真实适当性规则。
- DeepSeek 的结构化输出需要真实调用验证。
- 多轮状态容易产生字段覆盖问题，必须用 reducer 和增量更新。
- 免责声明不能省略，避免把演示结果误解为投资建议。

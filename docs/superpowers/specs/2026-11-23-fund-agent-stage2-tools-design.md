# 阶段 2：基金持仓与业绩分析（工具调用）设计

- 日期：2026-11-23
- 状态：待评审
- 前置设计：`2026-11-23-fund-agent-design.md`
- 前置分支：`codex/fund-agent-stage1`

## 1. 背景与目标

阶段 1 已经完成单轮 RAG 知识问答：每次提问都会检索基金文档，再让 DeepSeek 基于检索结果回答。阶段 2 在此基础上增加「查数据、算指标、做解读」的能力，让模型自己决定调用哪些工具。

本阶段的目标不是做投资建议，而是完成第一个真正的工具调用 Agent：

- 能查询基金档案、历史净值、前十大持仓。
- 能用代码计算区间收益率和最大回撤。
- 能根据工具结果组织解释，并明确数据口径和日期。
- 保留阶段 1 的文档问答能力，不破坏既有测试。

## 2. 非目标

- 不接真实行情、真实持仓或公司内部数据。
- 不让大模型直接计算收益率，数字计算必须由 Python 代码完成。
- 不做对话记忆；多轮记忆留到阶段 3 或单独的阶段 1.5。
- 暂不引入 LangGraph；阶段 2 继续使用 LangChain 的工具调用能力。
- 不做基金推荐、组合优化或投资建议。

## 3. 用户场景

用户可以问：

- 示例基金A的基本信息是什么？
- 示例基金B近三个月的收益率和最大回撤是多少？
- 示例基金A最新一期前十大持仓有哪些？集中度高不高？
- 对比示例基金A和示例基金B同期的收益表现。

Agent 会根据问题选择工具；涉及数字时，先调用工具取数或计算，再解释结果。

## 4. 总体架构

阶段 1 的 `domains/qa` 保持不变；阶段 2 新增 `domains/analytics`：

```text
用户问题
  -> Analyst CLI
  -> Tool-Calling Agent
       -> 模型判断要调用哪个工具
       -> 执行工具（Repository / pandas）
       -> 把工具结果回填给模型
       -> 模型生成最终解释
  -> 输出回答 + 工具调用记录
```

组件职责：

- `FundDataRepository`：数据访问接口，定义查档案、查净值、查持仓的方法。
- `CsvFundDataRepository`：使用 pandas 读取本地 CSV 的实现。
- `metrics.py`：纯计算函数，计算区间收益率与最大回撤。
- `tools.py`：把 Repository 和 metrics 包装成 LangChain Tool。
- `agent.py`：实现「模型 -> 调工具 -> 回填 -> 再回答」的循环。
- `analyst_cli.py`：新的命令行入口，展示工具调用过程和最终回答。

## 5. 数据模型

所有 mock 数据放在 `data/market/`：

### fund_profiles.csv

| 字段 | 含义 |
|---|---|
| fund_code | 基金代码 |
| fund_name | 基金名称 |
| short_name | 基金短名，例如「示例基金B」，用于自然语言提问时解析 |
| fund_type | 基金类型 |
| risk_level | 风险等级 |
| manager | 基金经理 |
| inception_date | 成立日期 |

### nav_history.csv

| 字段 | 含义 |
|---|---|
| fund_code | 基金代码 |
| trade_date | 净值日期（YYYY-MM-DD） |
| nav | 单位净值 |
| accumulated_nav | 累计净值 |

### holdings.csv

| 字段 | 含义 |
|---|---|
| fund_code | 基金代码 |
| report_date | 报告期（YYYY-MM-DD） |
| rank | 持仓排名 |
| stock_code | 股票代码 |
| stock_name | 股票名称 |
| weight_pct | 占净值比例（%） |
| industry | 所属行业 |

数据先用 CSV，后续可以新增 `PostgresFundDataRepository`，上层工具和 Agent 不改。

## 6. 工具设计

| 工具 | 参数 | 返回 |
|---|---|---|
| `get_fund_profile` | fund_code（代码/全名/短名） | 基金基本信息；找不到返回 `fund_not_found` |
| `get_nav_history` | fund_code, start_date, end_date | 区间内的净值列表 |
| `calculate_period_return` | fund_code, start_date, end_date | 区间收益率、最大回撤、期间天数 |
| `get_top_holdings` | fund_code, report_date（可选）, top_n | 指定报告期的前 N 大持仓 |

工具描述必须写清楚「什么时候用」，因为模型是靠描述来选择工具的。工具参数使用 Pydantic 模型校验，类似 Java 的 DTO + Bean Validation。

## 7. Agent 循环

采用显式的工具调用循环，而不是黑盒 Agent：

```text
messages = [SystemMessage, HumanMessage(question)]
llm_with_tools = llm.bind_tools(tools)

循环最多 6 次：
  response = llm_with_tools.invoke(messages)
  messages.append(response)
  如果 response.tool_calls 为空：返回 response.content
  否则：
    逐个执行工具
    把结果包装成 ToolMessage 追加到 messages
```

这样做的目的：

- 让学习者看清「模型返回 tool_calls -> 应用执行工具 -> ToolMessage 回填」的全过程。
- 避免直接依赖高层 Agent 封装，后续迁移到 LangGraph 更容易。
- 可以记录每次工具调用，方便在 CLI 中展示和测试。

## 8. 错误处理

- 基金代码不存在：工具返回 `{"error": "fund_not_found"}`，模型向用户说明。
- 名称匹配到多只基金：返回 `{"error": "ambiguous_fund", "candidates": [...]}`。
- 日期格式错误：工具返回 `{"error": "invalid_date"}`。
- 区间内没有净值：返回 `{"error": "no_nav_data"}`。
- 工具执行异常：捕获异常并转成错误信息，不让整个 Agent 崩溃。
- 超过最大循环次数：输出「达到最大工具调用次数」，并保留已执行的工具记录。

## 9. 测试策略

- `test_metrics.py`：用固定净值序列验证收益率和最大回撤。
- `test_csv_repository.py`：验证档案、净值区间、持仓过滤。
- `test_analytics_tools.py`：验证工具返回结构和错误分支。
- `test_agent_loop.py`：用假模型先返回一次 tool_call，再返回最终答案，验证工具被执行且 ToolMessage 被回填。
- 端到端：用真实 DeepSeek 问「示例基金B近三个月表现怎么样？」，检查工具调用和回答。

## 10. 分支与提交

- 从 `codex/fund-agent-stage1` 拉出 `codex/fund-agent-stage2`。
- 每个任务一个提交，提交信息使用约定式格式。
- 远程仓库仍然等整体开发完成后再统一上传。

## 11. 验收标准

- 阶段 1 的全部测试仍然通过。
- 新增测试全部通过。
- CLI 能展示工具调用名称、参数和最终回答。
- 收益率与最大回撤由代码计算，模型只负责解释。
- 问「示例基金B近三个月表现怎么样？」时，Agent 能先查净值再回答，而不是编造数字。

## 12. 学习点与 Java 类比

- Tool = 带 schema 的 Service 方法。
- Pydantic 参数模型 = DTO + 参数校验。
- `llm.bind_tools` = 告诉模型「有哪些服务可以调用」。
- `ToolMessage` = 工具执行结果回填到对话。
- Agent 循环 = 一个带状态的消息处理循环。
- pandas DataFrame = 内存里的表格 / `List<Map<String, Object>>` 的加强版。

## 13. 风险

- DeepSeek 的 function calling 兼容性需要真实调用验证。
- 工具描述不清晰会导致模型选错工具。
- 工具返回内容过大会占用上下文，工具应返回摘要而不是整张表。
- mock 数据只用于学习，不能作为真实投资依据。

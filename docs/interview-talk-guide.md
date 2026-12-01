# 私募 AI 专家项目讲解稿

## 1. 一句话介绍

这是一个面向私募基金销售场景的 Agentic Workflow：用 LangChain 做模型、工具和 RAG，用 LangGraph 做多轮状态编排，把单产品查询、多产品对比、产品推荐、销售话术、澄清恢复和非投资问题统一到一个可解释的流程里。

## 2. 先讲清楚它解决什么问题

基金销售人员在日常工作中经常遇到四类问题：

1. 某个产品的费率、锁定期、业绩、回撤是什么。
2. 两个或多个产品怎么对比。
3. 给定客户画像，推荐哪些风险匹配的产品。
4. 面对具体客户，应该怎么合规地介绍产品。

普通聊天机器人容易出现三个问题：

- 编造收益、费率和持仓；
- 多轮对话丢失上下文；
- 推荐产品时忽略客户风险承受能力。

这个项目用「工作流 + 局部 Agent + 工具 + RAG + Checkpointer」解决这些问题。

## 3. 架构怎么讲

```text
浏览器 / FastAPI
  -> LangGraph 状态图
       问题改写
       -> 6 类意图分类
       -> 单产品/公司查询
       -> 多产品对比
       -> 产品推荐
       -> 销售话术
       -> 澄清
       -> 非投资问题
  -> 工具层
       产品要素、业绩、区间收益、产品列表、基金代码解析
  -> RAG
       产品资料、管理人资料、尽调笔记
  -> 规则层
       风险匹配、配置/推荐约束、合规检查
  -> PostgreSQL
       pgvector 存知识，checkpointer 存会话状态
```

## 4. 为什么不是一个大 Agent

这是我重点讲的设计取舍。

纯 Agent 的优点是灵活，但基金销售场景更看重：

- 事实准确；
- 风险匹配；
- 回答可解释；
- 出问题能定位。

如果让一个大模型从意图识别到查数据、算收益、推荐产品全部自由发挥，容易出现：

- 该查工具时没有查；
- 编造不存在的收益或费率；
- 跳过风险测评；
- 推荐超出客户承受能力的产品。

所以我采用 **Agentic Workflow**：

- 外层流程是确定的：意图分类、分支、澄清、最终回答都有明确边界。
- 局部保留模型自主性：意图识别、参数抽取、销售话术使用 LLM。
- 事实和数字交给工具与代码。

可以把它类比成 Java 里的工作流引擎：节点固定，节点内部可以调用不同服务和模型。

## 5. LangChain 和 LangGraph 分别做了什么

### LangChain

- `ChatOpenAI`：接入 DeepSeek。
- `ChatPromptTemplate`：提示词模板。
- `@tool` / `with_structured_output`：结构化输出和工具。
- RAG 组件：文档切分、embedding、PGVector 检索。

### LangGraph

- `StateGraph`：把多个业务节点组织成状态机。
- 条件边：根据意图和状态选择分支。
- `messages` reducer：多轮消息追加。
- Checkpointer：保存会话状态。
- 澄清恢复：保存 `pending_intent`、`missing_fields` 和已提取客户画像。

一句话：LangChain 提供零件，LangGraph 负责把零件编排成业务流程。

## 5.0 和 Dify 对齐到什么程度

当前版本和 Dify 版本**核心行为接近，但不是节点级完全复刻**。

已经对齐：

- 6 类意图。
- 问题改写基础链路。
- 单产品/公司查询、多产品对比、推荐、销售话术、澄清、非投资问题。
- 产品知识库和来源引用。
- FunctionCalling 推荐局部 Agent。
- 产品工具调用（当前 9 个工具）。
- 多轮会话状态和澄清恢复。
- PostgreSQL 持久记忆。
- Trace 可观测。

仍有差异：

- 没有复刻 Dify 的 58 个节点。
- 多产品对比用代码并行查询，不是 Dify 的可视化 iteration 节点。
- 知识库是本地 pgvector mock，不是公司 Dify 的真实知识库。
- 产品数据是 PostgreSQL mock 表，不是公司的 UAT/生产数据库。
- 没有完全复刻 Dify 的全部提示词和策略 ID 映射。

面试时可以说：

> 我不是照搬 Dify 的节点，而是复刻它的业务能力和 Agentic 架构，再用 LangGraph 做可控、可测试、可解释的实现。

## 5.1 推荐分支的局部 Agent 具体怎么做

推荐分支不是让模型直接编一段推荐，而是一个显式的 FunctionCalling 循环：

```text
客户画像完整
  -> llm.bind_tools(销售工具)
  -> 模型返回 tool_calls
  -> 应用执行 current_time / get_product_list /
     get_product_key_elements / get_fund_performance_data
  -> ToolMessage 回填
  -> 模型继续判断，直到给出分析
  -> structured output 生成推荐模式与推荐理由
  -> 代码校验基金代码、风险等级和事实数据
  -> 代码生成最终表格
```

对应代码在 `sales/recommend_agent.py`。几个关键点：

1. `bind_tools` 把工具 schema 交给模型，由模型决定调用顺序。
2. 工具结果用 `ToolMessage` 回填，形成标准的 FunctionCalling 对话。
3. 模型输出只作为“分析草稿”和推荐理由。
4. 最终推荐代码必须在工具结果中出现过，否则丢弃。
5. 产品风险等级必须不高于客户风险上限。
6. 表格中的收益、回撤、起投额全部重新从 Repository 取，不使用模型口算。
7. Agent 异常时回退到确定性推荐规则，保证演示不中断。

推荐 Agent 现在可以调用 9 个工具，包括产品列表、产品搜索、产品要素、业绩、净值历史、经理产品和当前时间。

真实冒烟中，模型调用了：

```text
current_time
get_product_list
get_product_key_elements(001234)
get_product_key_elements(003456)
get_fund_performance_data(001234)
get_fund_performance_data(003456)
```

最终排除了 R4 科技成长产品，只保留与客户中等风险匹配的 R3/R2 产品。

面试时可以这样讲：

> 推荐节点是真正的局部 FunctionCalling Agent，模型自主选择产品和业绩工具；但最终推荐必须经过代码校验，模型不能凭记忆编产品，也不能越过客户风险等级。

## 6. 关键代码 walkthrough 顺序

面试时不要从 `main` 开始逐个文件念，按「状态 -> 路由 -> 服务 -> 入口」讲。

### 第一步：状态模型

`src/fund_agent/domains/sales/graph.py`

重点讲 `SalesState`：

- `messages`：多轮对话。
- `current_intent`：当前意图。
- `current_client_profile`：客户画像。
- `clarification_pending`、`pending_intent`、`missing_fields`：澄清恢复。
- `tool_events`、`sources`：可观测和引用。

### 第二步：意图路由

`src/fund_agent/domains/sales/intent.py`

重点讲：

- 6 类意图定义。
- DeepSeek function calling 做结构化输出。
- 为什么分类失败时落到 `clarify`，而不是乱选一个分支。

### 第三步：状态图

`src/fund_agent/domains/sales/graph.py`

重点讲：

- `parse/classify -> route -> handler -> compose`。
- 推荐场景缺信息时进入 `ask_clarification`。
- 下一轮通过 checkpoint 恢复 `pending_intent`。

### 第四步：工具和数据

`src/fund_agent/domains/sales/tools.py`

重点讲：

- `get_product_list`、`get_fund_code`、`get_product_key_elements`、`get_fund_performance_data`、`get_fund_performance_over_period`。
- 为什么收益和回撤由代码计算，不让模型算。
- 工具返回值如何进入 Trace。

### 第五步：RAG

`src/fund_agent/domains/sales/knowledge.py`

重点讲：

- 一个 pgvector 集合，按 `source_type` 区分产品、管理人、尽调资料。
- 检索结果带标题和来源。
- 为什么 RAG 只负责“资料事实”，不负责算业绩。

### 第六步：业务服务

- `single_query.py`：单产品/公司查询。
- `compare.py`：多产品并行查询和对比表。
- `recommend.py`：风险匹配和候选排序。
- `recommend_agent.py`：FunctionCalling 推荐 Agent、工具循环和事实校验。
- `sales_talk.py`：基于产品事实生成合规话术。

### 第七步：入口与展示

- `api.py`：FastAPI `/chat`、`/health` 和 lifespan checkpointer。
- `web/`：聊天页和 Trace 面板。
- `start-sales.bat`：一键启动。

## 7. 5 分钟讲法

### 第 1 分钟：问题与定位

“这是一个私募基金销售助手。它不是单纯聊天，而是把产品查询、对比、推荐和销售话术做成一条可解释的 Agentic Workflow。”

### 第 2 分钟：总体架构

画一条线：`FastAPI -> LangGraph -> 工具/RAG -> PostgreSQL`。

强调三点：

- 工作流负责稳定；
- LLM 负责理解语言；
- 工具负责事实和计算。

### 第 3 分钟：意图与状态

讲 6 类意图和 `SalesState`。重点提澄清恢复：用户第一轮说“帮我推荐产品”，系统追问；第二轮补充金额和风险后恢复原任务。

### 第 4 分钟：RAG 和工具

讲产品资料知识库、产品要素工具、业绩工具。强调数字来自代码，不来自模型。

### 第 5 分钟：取舍与下一步

“我刻意没有做成单个大 Agent，因为基金场景需要可解释和风险匹配。后续可以接入真实产品接口、增加评测集和人工审核。”

## 8. 10 分钟讲法

在 5 分钟基础上增加：

- LangChain 和 LangGraph 的分工。
- 多产品对比的并行查询。
- 推荐的 `needMoreInfo / preliminary / final` 三态。
- PostgreSQL checkpointer 跨重启恢复。
- 一个失败案例：模型返回错误基金代码时，如何用名称解析兜底。
- 合规边界：不承诺收益，不保本，初步推荐不能写成核心推荐。

## 9. 常见追问与回答

### 这算 Agent 吗？

“算混合式 Agent。局部有自主意图识别和工具调用，外层有确定的工作流和状态机。企业场景里，这种可控 Agent 往往比全自主 Agent 更适合落地。”

### 为什么不用 Dify 直接做？

“Dify 适合快速搭建和运营，但这个项目也用于学习 Python Agent 开发和工程化。我用 LangChain/LangGraph 自己实现，能控制状态、工具、存储、测试和部署。”

### 为什么不用 Spring AI？

“我本身是 Java 背景，Spring AI 也可以做。但这个项目明确要学习 Python 生态，LangChain 和 LangGraph 的状态编排、工具调用和 RAG 组件更成熟，也方便对比 Java 工作流引擎。”

### 如何保证数字不出错？

“收益率、回撤、费率等全部来自工具和本地数据；模型只组织语言。回答会带数据日期，推荐会说明风险匹配。”

### 多轮记忆怎么实现？

“LangGraph 用 checkpoint 保存状态，`thread_id` 对应 `session_id`。默认 PostgresSaver，数据库不可用时回退 MemorySaver。”

### 工具调用失败怎么办？

“工具返回结构化错误，图可以继续走兜底分支；测试里也会覆盖不存在产品和缺失字段。”

### 如何评测？

“目前有意图、路由、澄清恢复、工具、对比、推荐、话术和 Web 测试。生产化后可以增加固定问题集、人工评分和线上 Trace 采样。”

### 如何扩展到生产？

“替换 Repository 接真实数据，加权限和审批，增加监控和评测，推荐类回答引入人工复核。”

## 10. 讲的时候不要踩的坑

- 不要说“模型会自己算收益”。
- 不要说“这是全自主 Agent”。
- 不要说“Recommendation 一定适合客户”。
- 不要把 mock 数据说成真实产品数据。
- 不要把 Dify 的 58 个节点说成必须照搬；讲能力对齐，不讲节点数量。
- 不要从 UI 开始讲，先讲架构和取舍，再展示 UI 作为辅助。

## 11. 代码讲解推荐顺序

```text
sales/models.py
  -> sales/intent.py
  -> sales/graph.py
  -> sales/tools.py
  -> sales/knowledge.py
  -> sales/single_query.py
  -> sales/compare.py
  -> sales/recommend.py
  -> sales/sales_talk.py
  -> sales/api.py
  -> sales/web/
```

讲每个文件时只回答三个问题：

1. 它负责什么？
2. 它的输入和输出是什么？
3. 它为什么和别的模块分开？

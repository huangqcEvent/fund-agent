# 基金智能助手（fund-agent）设计文档

- 日期：2026-11-23
- 状态：待评审
- 技术栈：Python / LangChain / LangGraph
- 目标读者：具备 Java 后端经验的 Python Agent 学习者

## 1. 背景与目标

本项目有两个并列目标：第一，以基金业务为背景，循序渐进地学习 Python Agent 开发框架，重点是 LangChain 与 LangGraph；第二，产出一个可运行的基金场景 Agent，理解基金类 Agent 的常见落地场景。

作者是 Java 程序员，因此每个里程碑都会用 Java 中熟悉的概念做类比，降低上手成本。

## 2. 非目标

- 不在第一版直接对接真实基金数据源或公司内部系统。
- 不追求生产级高可用、权限体系与部署平台，先保证本地可运行、可学习、可演进。
- 不在一开始同时实现四个场景，而是按里程碑逐步扩展。

## 3. 总体架构

产品形态为统一的「基金智能助手」，四个能力阶段共用同一代码库，按难度递增：

- 阶段 1：基金文档问答（RAG）。
- 阶段 2：基金持仓与业绩分析（工具调用）。
- 阶段 3：定投与配置建议（LangGraph 多步编排）。
- 阶段 4：文档合规与分类（业务落地，预留 FDMS 接口）。

核心原则：核心业务逻辑与交互入口分离；数据访问走统一接口，便于替换 mock 与真实实现；每个阶段独立可运行、独立提交。

## 4. 里程碑设计

### 阶段 1：基金文档问答（RAG）

链路：加载基金公告、招募说明书、季报等文档，切分后向量化存入本地向量库，检索相关片段，交给 DeepSeek 生成带来源引用的回答。

Java 类比：数据源 -> 解析 -> 存储 -> 查询的经典链路。

教学点：LangChain 的 Document、TextSplitter、Embeddings、VectorStore、Retriever、Chain。

### 阶段 2：持仓与业绩分析（工具调用）

引入 Tool / Function Calling，Agent 能调用净值、持仓、收益率等 mock 数据接口做计算并解读。

Java 类比：服务接口与依赖注入。

教学点：LangChain 的 Tool、ToolCalling、结构化输出，pandas 数据处理。

### 阶段 3：定投与配置建议（LangGraph）

用 LangGraph 实现有状态多步流程：风险测评 -> 基金筛选 -> 组合建议 -> 输出说明。

Java 类比：状态机与工作流编排。

教学点：StateGraph、节点、条件边、Checkpointer、状态管理。

### 阶段 4：文档合规与分类（业务落地）

把文档分类、审核做成业务能力，预留对接 FDMS 文档中心的接口层。

教学点：企业级 Agent 的边界设计、外部系统适配、可观测性。

## 5. 技术栈与依赖

- Python：优先使用现有 Python 3.14 创建 venv；若个别依赖未提供兼容轮子，回退安装 Python 3.12。
- 框架：langchain、langchain-openai、langgraph、langchain-postgres、psycopg。
- 数据与工具：pandas、python-dotenv、rich、pytest。
- 向量化：阶段 1 使用本地轻量 fastembed（ONNX 版 BGE 中文小模型，免装 PyTorch），后续可替换为国内 embedding API。
- 大模型：DeepSeek deepseek-chat，走 OpenAI 兼容协议，base_url 与 key 通过 .env 配置。

## 6. 目录结构

```
D:\fund-agent
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
├── docs/
├── src/fund_agent/
│   ├── config.py
│   ├── core/
│   ├── data/
│   ├── domains/
│   │   ├── qa/
│   │   ├── analytics/
│   │   ├── advisory/
│   │   └── compliance/
│   ├── agents/
│   └── cli.py
└── tests/
```

src 布局对应 Java 的 src/main 与 src/test 分离，domains 下每个子目录对应一个里程碑。

## 7. 数据流与错误处理

阶段 1 主链路：CLI 问题 -> 加载文档 -> 切分 -> 向量化 -> 存入 PostgreSQL pgvector -> 检索 -> 拼 prompt -> DeepSeek -> 带引用回答。

错误处理：统一异常 FundAgentError；启动时校验配置，缺失 key 时给出清晰提示；模型调用加重试与超时；关键步骤记录结构化日志。

## 8. 数据层与替换点

统一 FundDataRepository 接口，阶段 1 与阶段 2 使用 mock 实现，阶段 3 与阶段 4 根据实际情况决定是否替换为真实或内部实现，上层业务代码不感知变化，思路与 Java 中替换 DataSource 一致。

## 9. 测试策略

- 单元测试覆盖文档解析、收益计算、配置加载等纯逻辑。
- LLM 相关使用 mock 响应测试，不依赖真实 key。
- 每个阶段交付时附带一条冒烟测试，验证输入到输出整条链路。

## 10. Git 与提交节奏

- 仓库位于 D:\fund-agent，分支开发，每个阶段一个提交点。
- 提交信息使用约定式格式，例如 feat(qa): 基金文档 RAG 问答。
- .env 与本地数据不提交，只提交 .env.example 与示例 mock 数据。

## 11. 配置与密钥管理

- .env 不进入版本控制，.env.example 进入版本控制。
- DeepSeek 相关配置：DEEPSEEK_API_KEY、DEEPSEEK_BASE_URL、DEEPSEEK_MODEL。
- 没有 key 时，骨架与 mock 流程仍可运行，仅真实模型调用需要 key。

## 12. 风险与缓解

- Python 3.14 兼容性：优先 venv 实测，遇阻则安装 3.12。
- DeepSeek 不提供 embedding：阶段 1 使用本地 fastembed，后续可换 embedding API。
- 真实基金数据接口不稳定：先用 mock，数据层解耦，后续按需切换。

## 13. 验收标准

- 阶段 1：能对示例基金文档进行问答并给出来源引用，pytest 通过，有提交记录。
- 阶段 2：能对 mock 净值与持仓数据做计算和自然语言解读。
- 阶段 3：能完成多步配置建议流程并输出可解释结果。
- 阶段 4：具备文档分类能力并预留外部系统接口。

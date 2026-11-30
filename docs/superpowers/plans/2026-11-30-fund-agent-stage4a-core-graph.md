# 阶段4A：核心状态机与澄清恢复实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 先搭出「私募 AI 专家」的核心图：6 类意图路由、会话状态、推荐场景澄清追问与下一轮恢复，并提供 FastAPI `/chat` 接口。

**Architecture:** 新增 sales 业务域；LLM 负责意图分类和客户画像抽取，LangGraph 负责状态、路由和澄清恢复；4A 的业务分支只返回占位结果，后续 4B/4C 接入知识库、工具和最终回答。

**Tech Stack:** Python 3.14、LangChain 1.x、LangGraph 1.x、FastAPI、DeepSeek、pydantic、pytest。

**Spec:** `../specs/2026-11-30-fund-agent-stage4-sales-assistant-design.md`

## Global Constraints

- 从 `codex/fund-agent-stage3` 拉出 `codex/fund-agent-stage4-sales-assistant`。
- 4A 不接真实产品数据和知识库，只实现状态机与接口。
- 6 类意图固定为：`single_query`、`compare`、`recommend`、`sales_talk`、`clarify`、`other`。
- 推荐场景硬性字段：投资金额、风险偏好、投资期限（月）。
- 澄清后下一轮必须恢复原意图，不能重新误分类。
- 数字和业务事实不得由模型编造；4A 只返回流程占位结果。
- 所有新代码使用中文注释。

---

## Task 1: 依赖、意图模型与分类器

**Files:**
- Modify: `pyproject.toml`
- Create: `src/fund_agent/domains/sales/__init__.py`
- Create: `src/fund_agent/domains/sales/models.py`
- Create: `src/fund_agent/domains/sales/intent.py`
- Test: `tests/test_sales_intent.py`

**Interfaces:**
- Produces: `IntentResult`、`ClientProfile`、`build_intent_classifier(llm)`、`build_profile_parser(llm)`。

- [ ] **Step 1: 增加依赖**

在 `pyproject.toml` 的 `dependencies` 中增加：

```toml
  "fastapi>=0.115",
  "uvicorn[standard]>=0.30",
```

Run: `.venv\Scripts\python -m pip install -e ".[dev]"`

- [ ] **Step 2: 写失败测试**

```python
from fund_agent.domains.sales.intent import build_intent_classifier


class FakeStructuredModel:
    def __init__(self, result):
        self.result = result

    def invoke(self, messages):
        return self.result


class FakeLLM:
    def __init__(self, result):
        self.result = result

    def with_structured_output(self, schema, method=None):
        return FakeStructuredModel(self.result)


def test_build_intent_classifier():
    from fund_agent.domains.sales.models import IntentResult

    result = IntentResult(intent="recommend", confidence=0.9, reason="用户要求推荐")
    classifier = build_intent_classifier(FakeLLM(result))
    actual = classifier([])
    assert actual.intent == "recommend"
```

- [ ] **Step 3: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_sales_intent.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 4: 实现模型与分类器**

`models.py`：

```python
"""私募销售助手的数据模型。"""

from typing import Literal

from pydantic import BaseModel, Field

IntentName = Literal[
    "single_query",
    "compare",
    "recommend",
    "sales_talk",
    "clarify",
    "other",
]


class IntentResult(BaseModel):
    intent: IntentName
    confidence: float = Field(ge=0, le=1)
    reason: str


class ClientProfile(BaseModel):
    investment_amount: float | None = None
    risk_preference: str | None = None
    investment_horizon_months: int | None = None
    target_return: str | None = None
    max_drawdown: float | None = None
    liquidity_need: str | None = None
    strategy_preference: str | None = None
    investment_goal: str | None = None
```

`intent.py`：

```python
"""意图分类与客户画像抽取。"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from fund_agent.domains.sales.models import ClientProfile, IntentResult

INTENT_DESCRIPTIONS = """
- single_query：单产品/公司查询，只围绕一个产品或管理人。
- compare：多产品对比，要求比较两个或多个产品。
- recommend：产品推荐，询问什么产品好或提供客户条件希望推荐。
- sales_talk：销售话术，询问如何向客户介绍或推荐。
- clarify：问题缺少关键信息、产品名模糊或对象不明确。
- other：与基金产品、对比、推荐、销售话术无关。
"""


def build_intent_classifier(llm):
    structured = llm.with_structured_output(
        IntentResult, method="function_calling"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是私募基金销售助手的意图分类器。"
                "请从以下六类中选择最合适的一类；无法判断时选择 clarify。"
                + INTENT_DESCRIPTIONS,
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def classify(messages):
        return structured.invoke(prompt.invoke({"messages": messages}))

    return classify


def build_profile_parser(llm):
    structured = llm.with_structured_output(
        ClientProfile, method="function_calling"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "从对话中提取客户投资金额、风险偏好、投资期限（月）、收益目标、"
                "最大回撤、流动性需求、策略偏好和投资目标。未知字段返回 null。",
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def parse_profile(messages):
        return structured.invoke(prompt.invoke({"messages": messages}))

    return parse_profile
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_sales_intent.py -v`

Expected: 1 passed。

- [ ] **Step 6: 提交**

```bash
git add pyproject.toml src/fund_agent/domains/sales tests/test_sales_intent.py
git commit -m "feat(sales): 添加意图分类与客户画像模型"
```

## Task 2: 核心状态图与 6 类分支骨架

**Files:**
- Create: `src/fund_agent/domains/sales/graph.py`
- Test: `tests/test_sales_graph.py`

**Interfaces:**
- Produces: `SalesState`、`build_sales_graph(classifier, profile_parser, checkpointer)`、`build_default_sales_graph(llm, checkpointer)`。

- [ ] **Step 1: 写失败测试**

```python
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from fund_agent.domains.sales.graph import build_sales_graph
from fund_agent.domains.sales.models import ClientProfile, IntentResult


class FakeClassifier:
    def __init__(self, intent):
        self.intent = intent

    def __call__(self, messages):
        return IntentResult(intent=self.intent, confidence=0.9, reason="test")


class FakeProfileParser:
    def __init__(self, profiles):
        self.profiles = iter(profiles)

    def __call__(self, messages):
        return next(self.profiles)


@pytest.mark.parametrize(
    "intent",
    ["single_query", "compare", "recommend", "sales_talk", "clarify", "other"],
)
def test_six_intents_route(intent):
    parser = FakeProfileParser(
        [ClientProfile(investment_amount=1000000, risk_preference="中等", investment_horizon_months=12)]
    )
    graph = build_sales_graph(
        FakeClassifier(intent), parser, MemorySaver()
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="测试问题")]},
        {"configurable": {"thread_id": f"t-{intent}"}},
    )
    assert result["current_intent"] == intent
    assert result["final_answer"]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_sales_graph.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现图**

```python
"""私募 AI 专家核心状态图（阶段 4A）。"""

from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from fund_agent.domains.sales.intent import (
    build_intent_classifier,
    build_profile_parser,
)
from fund_agent.domains.sales.models import ClientProfile, IntentResult

REQUIRED_PROFILE_FIELDS = (
    "investment_amount",
    "risk_preference",
    "investment_horizon_months",
)

FIELD_LABELS = {
    "investment_amount": "计划投资金额",
    "risk_preference": "风险偏好",
    "investment_horizon_months": "投资期限（月）",
}

BRANCH_RESULTS = {
    "single_query": "已识别为单产品/公司查询，阶段 4B 将接入知识库和产品工具。",
    "compare": "已识别为多产品对比，阶段 4C 将接入并行产品查询。",
    "sales_talk": "已识别为销售话术，阶段 4C 将接入产品资料和合规话术生成。",
    "clarify": "当前问题需要补充具体产品或业务背景。",
    "other": "该问题不属于基金产品查询、对比、推荐或销售话术范围。",
}


class SalesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    rewritten_query: str
    current_intent: str
    current_client_profile: dict
    clarification_pending: bool
    pending_intent: str
    missing_fields: list[str]
    branch_result: str
    tool_events: list[dict]
    sources: list[dict]
    final_answer: str
    last_answer_summary: str


def build_sales_graph(
    classifier: Callable[[list[AnyMessage]], IntentResult],
    profile_parser: Callable[[list[AnyMessage]], ClientProfile],
    checkpointer,
):
    def route_entry(state: SalesState) -> str:
        return "restore" if state.get("clarification_pending") else "new"

    def rewrite_query(state: SalesState) -> dict:
        return {"rewritten_query": state["messages"][-1].content}

    def classify_intent(state: SalesState) -> dict:
        try:
            result = classifier(state.get("messages", []))
            intent = result.intent
        except Exception:
            intent = "clarify"
        return {"current_intent": intent}

    def route_intent(state: SalesState) -> str:
        return state.get("current_intent") or "clarify"

    def restore_pending(state: SalesState) -> dict:
        return {
            "current_intent": state.get("pending_intent") or "clarify",
            "rewritten_query": state["messages"][-1].content,
        }

    def handle_single(state: SalesState) -> dict:
        return {"branch_result": BRANCH_RESULTS["single_query"]}

    def handle_compare(state: SalesState) -> dict:
        return {"branch_result": BRANCH_RESULTS["compare"]}

    def handle_sales(state: SalesState) -> dict:
        return {"branch_result": BRANCH_RESULTS["sales_talk"]}

    def handle_clarify(state: SalesState) -> dict:
        return {"branch_result": BRANCH_RESULTS["clarify"]}

    def handle_other(state: SalesState) -> dict:
        return {"branch_result": BRANCH_RESULTS["other"]}

    def handle_recommend(state: SalesState) -> dict:
        try:
            profile = profile_parser(state.get("messages", []))
        except Exception:
            profile = ClientProfile()
        existing = dict(state.get("current_client_profile") or {})
        for field in ClientProfile.model_fields:
            value = getattr(profile, field)
            if value is not None:
                existing[field] = value
        missing = [
            field for field in REQUIRED_PROFILE_FIELDS if existing.get(field) is None
        ]
        return {
            "current_client_profile": existing,
            "missing_fields": missing,
            "clarification_pending": bool(missing),
            "pending_intent": "recommend" if missing else "",
            "branch_result": "" if missing else "客户画像已完整，阶段 4C 将生成产品推荐。",
        }

    def route_after_recommend(state: SalesState) -> str:
        return "clarify" if state.get("missing_fields") else "compose"

    def ask_clarification(state: SalesState) -> dict:
        labels = "、".join(
            FIELD_LABELS[field] for field in state.get("missing_fields", [])
        )
        question = f"为了继续推荐，请补充：{labels}。"
        return {"messages": [AIMessage(content=question)]}

    def compose_answer(state: SalesState) -> dict:
        result = state.get("branch_result") or "暂未生成业务结果。"
        answer = f"处理结果：{result}\n\n（阶段 4A 核心流程演示）"
        return {"final_answer": answer}

    def summarize(state: SalesState) -> dict:
        return {"last_answer_summary": state["final_answer"][:100]}

    def final_answer(state: SalesState) -> dict:
        return {"messages": [AIMessage(content=state["final_answer"])]}

    builder = StateGraph(SalesState)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("restore_pending", restore_pending)
    builder.add_node("handle_single", handle_single)
    builder.add_node("handle_compare", handle_compare)
    builder.add_node("handle_recommend", handle_recommend)
    builder.add_node("handle_sales", handle_sales)
    builder.add_node("handle_clarify", handle_clarify)
    builder.add_node("handle_other", handle_other)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("compose_answer", compose_answer)
    builder.add_node("summarize", summarize)
    builder.add_node("final_answer", final_answer)
    builder.add_node("handle_router", lambda state: {})

    builder.add_conditional_edges(
        START,
        route_entry,
        {"new": "rewrite_query", "restore": "restore_pending"},
    )
    builder.add_edge("rewrite_query", "classify_intent")
    builder.add_edge("classify_intent", "handle_router")
    builder.add_edge("restore_pending", "handle_router")
    builder.add_conditional_edges(
        "handle_router",
        route_intent,
        {
            "single_query": "handle_single",
            "compare": "handle_compare",
            "recommend": "handle_recommend",
            "sales_talk": "handle_sales",
            "clarify": "handle_clarify",
            "other": "handle_other",
        },
    )

    for node in ("handle_single", "handle_compare", "handle_sales", "handle_clarify", "handle_other"):
        builder.add_edge(node, "compose_answer")

    builder.add_conditional_edges(
        "handle_recommend",
        route_after_recommend,
        {"clarify": "ask_clarification", "compose": "compose_answer"},
    )
    builder.add_edge("ask_clarification", END)
    builder.add_edge("compose_answer", "summarize")
    builder.add_edge("summarize", "final_answer")
    builder.add_edge("final_answer", END)

    return builder.compile(checkpointer=checkpointer)


def build_default_sales_graph(llm, checkpointer):
    return build_sales_graph(
        build_intent_classifier(llm),
        build_profile_parser(llm),
        checkpointer,
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_sales_graph.py -v`

Expected: 6 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/sales/graph.py tests/test_sales_graph.py
git commit -m "feat(sales): 添加六类意图路由与状态图"
```

## Task 3: 澄清恢复

**Files:**
- Test: `tests/test_sales_clarification.py`

**Interfaces:**
- Consumes: `build_sales_graph`。
- Produces: 两轮 recommendation 澄清恢复行为。

- [ ] **Step 1: 写失败测试**

```python
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from fund_agent.domains.sales.graph import build_sales_graph
from fund_agent.domains.sales.models import ClientProfile, IntentResult


class FakeClassifier:
    def __call__(self, messages):
        return IntentResult(intent="recommend", confidence=0.9, reason="推荐")


class FakeProfileParser:
    def __init__(self):
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        if self.calls == 1:
            return ClientProfile()
        return ClientProfile(
            investment_amount=1000000,
            risk_preference="中等风险",
            investment_horizon_months=12,
        )


def test_recommend_clarification_and_restore():
    graph = build_sales_graph(
        FakeClassifier(), FakeProfileParser(), MemorySaver()
    )
    config = {"configurable": {"thread_id": "clarify-thread"}}

    first = graph.invoke(
        {"messages": [HumanMessage(content="帮我推荐几款产品")]},
        config,
    )
    assert first["clarification_pending"] is True
    assert "计划投资金额" in first["messages"][-1].content

    second = graph.invoke(
        {"messages": [HumanMessage(content="100万，中等风险，1年")]},
        config,
    )
    assert second["clarification_pending"] is False
    assert second["current_intent"] == "recommend"
    assert "客户画像已完整" in second["branch_result"]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_sales_clarification.py -v`

Expected: FAIL（`clarification_pending` 未正确恢复）。

- [ ] **Step 3: 修正路由**

确保 `restore_pending` 后走 `handle_router`，且 `handle_recommend` 从 checkpoint 合并已有画像。若测试未通过，检查：

- `route_entry` 是否优先判断 `clarification_pending`。
- `restore_pending` 是否把 `pending_intent` 写回 `current_intent`。
- `handle_recommend` 是否把新抽取字段合并到 `state["current_client_profile"]`。

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_sales_clarification.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add tests/test_sales_clarification.py
git commit -m "test(sales): 验证推荐场景澄清恢复"
```

## Task 4: FastAPI 接口与一键启动

**Files:**
- Create: `src/fund_agent/domains/sales/api.py`
- Modify: `pyproject.toml`
- Modify: `README.md`
- Test: `tests/test_sales_api.py`

**Interfaces:**
- Produces: `create_app(graph=None)`、`app`、`/health`、`/chat`、`fund-agent-sales-api`。

- [ ] **Step 1: 实现 API**

```python
"""私募 AI 专家 FastAPI 接口。"""

from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from fund_agent.config import PROJECT_ROOT, get_settings
from fund_agent.core.llm import build_llm
from fund_agent.domains.sales.graph import build_default_sales_graph
from dotenv import load_dotenv

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    trace: dict
    state: dict


def create_app(graph=None) -> FastAPI:
    graph_holder = {"graph": graph}

    def get_graph():
        # 延迟构建：导入 app 时不需要 API key，第一次聊天时才创建默认图。
        if graph_holder["graph"] is None:
            settings = get_settings()
            graph_holder["graph"] = build_default_sales_graph(
                build_llm(settings), MemorySaver()
            )
        return graph_holder["graph"]

    app = FastAPI(title="私募 AI 专家")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        active_graph = get_graph()
        state = active_graph.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            {"configurable": {"thread_id": request.session_id}},
        )
        answer = state["messages"][-1].content
        trace = {
            "rewritten_query": state.get("rewritten_query"),
            "missing_fields": state.get("missing_fields", []),
            "tool_events": state.get("tool_events", []),
            "sources": state.get("sources", []),
        }
        summary_state = {
            "current_intent": state.get("current_intent"),
            "clarification_pending": state.get("clarification_pending", False),
            "current_client_profile": state.get("current_client_profile", {}),
            "branch_result": state.get("branch_result", ""),
        }
        return ChatResponse(
            answer=answer,
            intent=state.get("current_intent", "clarify"),
            trace=trace,
            state=summary_state,
        )

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run(
        "fund_agent.domains.sales.api:app",
        host="127.0.0.1",
        port=8000,
    )
```

- [ ] **Step 2: 写 API 测试**

```python
from fastapi.testclient import TestClient

from fund_agent.domains.sales.api import create_app


class FakeGraph:
    def invoke(self, payload, config):
        return {
            "messages": [type("M", (), {"content": "测试回答"})()],
            "rewritten_query": payload["messages"][-1].content,
            "current_intent": "single_query",
            "clarification_pending": False,
            "missing_fields": [],
            "tool_events": [],
            "sources": [],
            "current_client_profile": {},
            "branch_result": "测试结果",
        }


def test_health_and_chat():
    client = TestClient(create_app(FakeGraph()))
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post(
        "/chat",
        json={"session_id": "s1", "message": "测试"},
    )
    assert response.status_code == 200
    assert response.json()["answer"] == "测试回答"
    assert response.json()["intent"] == "single_query"
```

- [ ] **Step 3: 增加入口**

在 `pyproject.toml` 中增加：

```toml
fund-agent-sales-api = "fund_agent.domains.sales.api:run"
```

Run: `.venv\Scripts\python -m pip install -e ".[dev]"`

- [ ] **Step 4: 更新 README**

增加：

````markdown
## 阶段 4A：私募 AI 专家核心接口

```powershell
.venv\Scripts\fund-agent-sales-api
```

浏览器访问 `http://127.0.0.1:8000/docs`，调用 `POST /chat`。

请求体：

```json
{"session_id": "demo", "message": "帮我推荐几款产品"}
```
````

- [ ] **Step 5: 运行测试**

Run: `.venv\Scripts\python -m pytest tests/test_sales_api.py -v`

Expected: 1 passed。

- [ ] **Step 6: 提交**

```bash
git add src/fund_agent/domains/sales/api.py pyproject.toml README.md tests/test_sales_api.py
git commit -m "feat(sales): 添加核心FastAPI接口"
```

## Task 5: 全量测试与真实澄清演示

**Files:**
- Modify: `README.md`（如启动方式有差异则校正）

- [ ] **Step 1: 运行全量测试**

Run: `.venv\Scripts\python -m pytest -q`

Expected: 全部通过。

- [ ] **Step 2: 启动 API**

Run: `.venv\Scripts\fund-agent-sales-api`

- [ ] **Step 3: 真实两轮澄清**

在 `/docs` 里使用同一个 `session_id` 发送：

```json
{"session_id": "demo", "message": "帮我推荐几款产品"}
```

期望返回追问。然后发送：

```json
{"session_id": "demo", "message": "100万，中等风险，1年"}
```

期望识别为 `recommend`、`clarification_pending=false`，并返回“客户画像已完整”的阶段 4A 分支结果。

- [ ] **Step 4: 提交收尾**

```bash
git add README.md
git commit -m "test: 阶段4A 全量测试与澄清恢复验证"
```

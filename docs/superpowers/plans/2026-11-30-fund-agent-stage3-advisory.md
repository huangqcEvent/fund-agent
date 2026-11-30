# 阶段3：基金配置建议（LangGraph）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用 LangGraph 实现一个多轮基金配置流程：先收集风险信息，信息不足就追问，信息完整后筛选基金、生成配置比例并解释。

**Architecture:** 新增 advisory 业务域；RiskProfile 负责结构化风险信息，allocation 负责确定性配置规则，graph 用 StateGraph + 条件边 + MemorySaver 组织多轮流程，CLI 负责展示配置表与免责声明。

**Tech Stack:** Python 3.14、LangChain 1.x、LangGraph 1.x、DeepSeek、pydantic、pytest、rich。

**Spec:** `../specs/2026-11-30-fund-agent-stage3-advisory-design.md`

## Global Constraints

- 从 `codex/fund-agent-stage2` 拉出 `codex/fund-agent-stage3` 开发。
- 只使用 mock 数据，不接真实客户或真实产品。
- 配置比例由 Python 规则计算，模型只负责提取风险信息和生成解释。
- 最终回答必须包含「本结果仅为教学演示，不构成投资建议」。
- 本阶段使用 `MemorySaver`，只保存当前进程内的多轮会话。
- 保留阶段 1、2 的全部功能与测试。
- 所有新代码使用中文注释。

---

## Task 1: 低风险基金数据与候选基金接口

**Files:**
- Modify: `data/market/fund_profiles.csv`
- Modify: `data/market/nav_history.csv`
- Modify: `src/fund_agent/domains/analytics/repository.py`
- Modify: `src/fund_agent/domains/analytics/csv_repository.py`
- Modify: `tests/test_csv_repository.py`

**Interfaces:**
- Produces: `list_funds(max_risk: int | None = None) -> list[dict]`。
- 每项包含 `fund_code`、`fund_name`、`short_name`、`fund_type`、`risk_level`。

- [ ] **Step 1: 写失败测试**

在 `tests/test_csv_repository.py` 的 `test_csv_repository` 中，把基金档案测试数据改为两只基金，并增加筛选断言：

```python
_write_csv(
    tmp_path / "fund_profiles.csv",
    "fund_code,fund_name,short_name,fund_type,risk_level,manager,inception_date\n"
    "001234,示例基金A,示例基金A,混合型,R3,张三,2020-03-18\n"
    "005678,示例基金B,示例基金B,股票型,R4,李四,2021-06-01\n",
)
```

在测试末尾增加：

```python
assert [f["fund_code"] for f in repo.list_funds(3)] == ["001234"]
assert len(repo.list_funds(None)) == 2
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_csv_repository.py -v`

Expected: FAIL（`CsvFundDataRepository` 没有 `list_funds`）。

- [ ] **Step 3: 实现接口与 CSV 方法**

在 `FundDataRepository` Protocol 中增加：

```python
    def list_funds(self, max_risk: int | None = None) -> list[dict]: ...
```

在 `CsvFundDataRepository` 中增加：

```python
    def list_funds(self, max_risk: int | None = None) -> list[dict]:
        """列出基金，可按最高风险等级过滤。"""
        rows = self.profiles.copy()
        if max_risk is not None:
            risk_numbers = (
                rows["risk_level"].astype(str).str.extract(r"(\d+)")[0].astype(int)
            )
            rows = rows[risk_numbers <= max_risk]
        return [
            {
                "fund_code": row.fund_code,
                "fund_name": row.fund_name,
                "short_name": row.short_name,
                "fund_type": row.fund_type,
                "risk_level": row.risk_level,
            }
            for row in rows.itertuples()
        ]
```

- [ ] **Step 4: 增加两只低风险 mock 基金**

在 `fund_profiles.csv` 追加：

```csv
003456,示例稳健短债债券型证券投资基金,示例基金C,债券型,R2,王五,2019-09-12
006789,示例现金管理货币市场基金,示例基金D,货币型,R1,赵六,2018-05-20
```

在 `nav_history.csv` 追加：

```csv
003456,2025-11-20,1.0000,1.0000
003456,2025-12-19,1.0020,1.0020
003456,2026-01-20,1.0040,1.0040
003456,2026-02-20,1.0060,1.0060
003456,2026-03-20,1.0080,1.0080
003456,2026-04-20,1.0105,1.0105
003456,2026-05-20,1.0125,1.0125
003456,2026-06-19,1.0150,1.0150
003456,2026-07-20,1.0175,1.0175
003456,2026-08-20,1.0200,1.0200
003456,2026-09-18,1.0230,1.0230
003456,2026-10-20,1.0260,1.0260
003456,2026-11-20,1.0295,1.0295
006789,2025-11-20,1.0000,1.0000
006789,2025-12-19,1.0015,1.0015
006789,2026-01-20,1.0030,1.0030
006789,2026-02-20,1.0045,1.0045
006789,2026-03-20,1.0060,1.0060
006789,2026-04-20,1.0078,1.0078
006789,2026-05-20,1.0094,1.0094
006789,2026-06-19,1.0110,1.0110
006789,2026-07-20,1.0128,1.0128
006789,2026-08-20,1.0144,1.0144
006789,2026-09-18,1.0160,1.0160
006789,2026-10-20,1.0176,1.0176
006789,2026-11-20,1.0192,1.0192
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_csv_repository.py -v`

Expected: 1 passed。

- [ ] **Step 6: 提交**

```bash
git add data/market src/fund_agent/domains/analytics/repository.py src/fund_agent/domains/analytics/csv_repository.py tests/test_csv_repository.py
git commit -m "feat(advisory): 增加低风险基金与候选基金筛选"
```

## Task 2: 风险模型与配置规则

**Files:**
- Create: `src/fund_agent/domains/advisory/__init__.py`
- Create: `src/fund_agent/domains/advisory/models.py`
- Create: `src/fund_agent/domains/advisory/allocation.py`
- Test: `tests/test_allocation.py`

**Interfaces:**
- Produces: `RiskProfile`、`AllocationItem`、`build_allocation(risk_tolerance, horizon_months, eligible_funds, amount=None) -> list[AllocationItem]`。

- [ ] **Step 1: 写失败测试**

```python
import pytest

from fund_agent.domains.advisory.allocation import build_allocation


def _funds():
    return [
        {"fund_code": "006789", "short_name": "示例基金D", "fund_type": "货币型", "risk_level": "R1"},
        {"fund_code": "003456", "short_name": "示例基金C", "fund_type": "债券型", "risk_level": "R2"},
        {"fund_code": "001234", "short_name": "示例基金A", "fund_type": "混合型", "risk_level": "R3"},
        {"fund_code": "005678", "short_name": "示例基金B", "fund_type": "股票型", "risk_level": "R4"},
    ]


def test_r3_allocation_sums_to_100():
    items = build_allocation(3, 12, _funds(), amount=50000)
    weights = {item.fund_code: item.weight_pct for item in items}
    assert weights == {"003456": 40.0, "001234": 60.0}
    assert sum(weights.values()) == 100.0
    assert {item.fund_code: item.amount for item in items} == {
        "003456": 20000.0,
        "001234": 30000.0,
    }


def test_short_horizon_reduces_risk():
    items = build_allocation(4, 6, _funds())
    weights = {item.fund_code: item.weight_pct for item in items}
    assert weights == {"003456": 30.0, "001234": 30.0, "005678": 40.0}
    assert sum(weights.values()) == 100.0


def test_long_horizon_increases_equity():
    items = build_allocation(4, 48, _funds())
    weights = {item.fund_code: item.weight_pct for item in items}
    assert weights == {"003456": 15.0, "001234": 30.0, "005678": 55.0}
    assert sum(weights.values()) == 100.0


def test_invalid_risk_rejected():
    with pytest.raises(ValueError, match="unsupported_risk"):
        build_allocation(0, 12, _funds())
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_allocation.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现模型**

`src/fund_agent/domains/advisory/__init__.py` 为空文件。

`models.py`：

```python
"""配置建议的数据模型。"""

from pydantic import BaseModel, Field


class RiskProfile(BaseModel):
    risk_tolerance: int | None = Field(
        default=None, ge=1, le=5, description="风险承受能力，1-5，对应 R1-R5"
    )
    horizon_months: int | None = Field(
        default=None, ge=1, description="投资期限（月）"
    )
    amount: float | None = Field(
        default=None, ge=0, description="计划投资金额（元）"
    )
    goal: str | None = Field(default=None, description="投资目标")


class AllocationItem(BaseModel):
    fund_code: str
    short_name: str
    fund_type: str
    risk_level: str
    weight_pct: float
    amount: float | None = None
```

- [ ] **Step 4: 实现配置规则**

`allocation.py`：

```python
"""确定性的基金配置比例规则。"""

from fund_agent.domains.advisory.models import AllocationItem

BASE_WEIGHTS = {
    1: {"006789": 100.0},
    2: {"006789": 30.0, "003456": 70.0},
    3: {"003456": 40.0, "001234": 60.0},
    4: {"003456": 20.0, "001234": 30.0, "005678": 50.0},
    5: {"003456": 10.0, "001234": 20.0, "005678": 70.0},
}


def build_allocation(
    risk_tolerance: int,
    horizon_months: int,
    eligible_funds: list[dict],
    amount: float | None = None,
) -> list[AllocationItem]:
    """按风险等级和期限生成配置比例。"""
    if risk_tolerance not in BASE_WEIGHTS:
        raise ValueError("unsupported_risk")
    if horizon_months < 1:
        raise ValueError("invalid_horizon")

    fund_map = {fund["fund_code"]: fund for fund in eligible_funds}
    weights = {
        code: weight
        for code, weight in BASE_WEIGHTS[risk_tolerance].items()
        if code in fund_map
    }
    if not weights:
        raise ValueError("no_eligible_funds")

    if horizon_months < 12:
        source = "005678" if "005678" in weights else ("001234" if "001234" in weights else None)
        if source and "003456" in weights and weights[source] >= 10:
            weights[source] -= 10
            weights["003456"] += 10
    elif horizon_months >= 36 and "003456" in weights and weights["003456"] >= 5:
        target = "005678" if "005678" in weights else ("001234" if "001234" in weights else None)
        if target:
            weights["003456"] -= 5
            weights[target] += 5

    total = sum(weights.values())
    normalized = {code: round(weight / total * 100, 1) for code, weight in weights.items()}
    difference = round(100 - sum(normalized.values()), 1)
    first_code = next(iter(normalized))
    normalized[first_code] = round(normalized[first_code] + difference, 1)

    result = []
    for code, weight in normalized.items():
        fund = fund_map[code]
        result.append(
            AllocationItem(
                fund_code=code,
                short_name=fund["short_name"],
                fund_type=fund["fund_type"],
                risk_level=fund["risk_level"],
                weight_pct=weight,
                amount=round(amount * weight / 100, 2) if amount is not None else None,
            )
        )
    return result
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_allocation.py -v`

Expected: 4 passed。

- [ ] **Step 6: 提交**

```bash
git add src/fund_agent/domains/advisory tests/test_allocation.py
git commit -m "feat(advisory): 添加风险模型与配置规则"
```

## Task 3: LangGraph 多轮状态图

**Files:**
- Create: `src/fund_agent/domains/advisory/graph.py`
- Test: `tests/test_advisory_graph.py`

**Interfaces:**
- Produces:
  - `AdvisoryState`
  - `build_advisory_graph(profile_parser, explainer, repo, checkpointer)`
  - `build_default_advisory_graph(llm, repo, checkpointer)`

- [ ] **Step 1: 写失败测试**

```python
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from fund_agent.domains.advisory.graph import build_advisory_graph
from fund_agent.domains.advisory.models import RiskProfile


class FakeRepo:
    def list_funds(self, max_risk=None):
        return [
            {"fund_code": "003456", "short_name": "示例基金C", "fund_type": "债券型", "risk_level": "R2"},
            {"fund_code": "001234", "short_name": "示例基金A", "fund_type": "混合型", "risk_level": "R3"},
        ]


class FakeParser:
    def __init__(self):
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        if self.calls == 1:
            return RiskProfile()
        return RiskProfile(risk_tolerance=3, horizon_months=12, amount=50000)


def fake_explainer(payload):
    return "建议配置见上表。"


def test_graph_collects_profile_over_two_turns():
    graph = build_advisory_graph(
        FakeParser(), fake_explainer, FakeRepo(), MemorySaver()
    )
    config = {"configurable": {"thread_id": "test-thread"}}

    first = graph.invoke(
        {"messages": [HumanMessage(content="我想做基金配置")]},
        config,
    )
    assert "风险承受能力" in first["messages"][-1].content
    assert not first.get("final_answer")

    second = graph.invoke(
        {"messages": [HumanMessage(content="R3，1年，5万")]},
        config,
    )
    assert "不构成投资建议" in second["final_answer"]
    assert sum(item["weight_pct"] for item in second["allocation"]) == 100
    assert {item["fund_code"] for item in second["allocation"]} == {"003456", "001234"}
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_advisory_graph.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现图**

```python
"""LangGraph 配置建议工作流。"""

import json
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from fund_agent.domains.advisory.allocation import build_allocation
from fund_agent.domains.advisory.models import RiskProfile

DISCLAIMER = "本结果仅为教学演示，不构成投资建议。"


class AdvisoryState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    risk_tolerance: int | None
    horizon_months: int | None
    amount: float | None
    goal: str | None
    missing_fields: list[str]
    eligible_funds: list[dict]
    allocation: list[dict]
    final_answer: str


def build_advisory_graph(
    profile_parser: Callable[[list[AnyMessage]], RiskProfile],
    explainer: Callable[[dict], str],
    repo,
    checkpointer,
):
    """构造并编译配置建议状态图。"""

    def parse_profile(state: AdvisoryState) -> dict:
        try:
            profile = profile_parser(state.get("messages", []))
        except Exception:
            return {
                "missing_fields": ["risk_tolerance", "horizon_months"],
                "messages": [
                    AIMessage(
                        content="暂时无法识别风险信息，请按「R3、12 个月、5 万元」这样的格式提供。"
                    )
                ],
            }

        updates = {}
        for field in ("risk_tolerance", "horizon_months", "amount", "goal"):
            value = getattr(profile, field)
            if value is not None:
                updates[field] = value
        merged = {**state, **updates}
        missing = [
            field
            for field in ("risk_tolerance", "horizon_months")
            if merged.get(field) is None
        ]
        return {**updates, "missing_fields": missing}

    def route_after_parse(state: AdvisoryState) -> str:
        return "clarify" if state.get("missing_fields") else "select"

    def ask_clarification(state: AdvisoryState) -> dict:
        labels = {
            "risk_tolerance": "风险承受能力（R1-R5）",
            "horizon_months": "投资期限（多少个月）",
        }
        missing = state.get("missing_fields") or ["risk_tolerance", "horizon_months"]
        question = "请补充：" + "、".join(labels[field] for field in missing) + "。"
        return {"messages": [AIMessage(content=question)]}

    def select_funds(state: AdvisoryState) -> dict:
        try:
            funds = repo.list_funds(max_risk=int(state["risk_tolerance"]))
        except Exception:
            funds = []
        return {"eligible_funds": funds}

    def route_after_select(state: AdvisoryState) -> str:
        return "build" if state.get("eligible_funds") else "error"

    def report_no_funds(state: AdvisoryState) -> dict:
        return {
            "final_answer": "当前风险等级下没有可配置的 mock 基金。",
            "messages": [AIMessage(content="当前风险等级下没有可配置的 mock 基金。")],
        }

    def build_allocation_node(state: AdvisoryState) -> dict:
        items = build_allocation(
            int(state["risk_tolerance"]),
            int(state["horizon_months"]),
            state.get("eligible_funds", []),
            state.get("amount"),
        )
        return {"allocation": [item.model_dump() for item in items]}

    def explain(state: AdvisoryState) -> dict:
        payload = {
            "risk_tolerance": state["risk_tolerance"],
            "horizon_months": state["horizon_months"],
            "amount": state.get("amount"),
            "goal": state.get("goal"),
            "eligible_funds": state.get("eligible_funds", []),
            "allocation": state.get("allocation", []),
            "disclaimer": DISCLAIMER,
        }
        answer = explainer(payload)
        if DISCLAIMER not in answer:
            answer = answer.rstrip() + "\n\n" + DISCLAIMER
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    builder = StateGraph(AdvisoryState)
    builder.add_node("parse_profile", parse_profile)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("select_funds", select_funds)
    builder.add_node("report_no_funds", report_no_funds)
    builder.add_node("build_allocation", build_allocation_node)
    builder.add_node("explain", explain)

    builder.add_edge(START, "parse_profile")
    builder.add_conditional_edges(
        "parse_profile",
        route_after_parse,
        {"clarify": "ask_clarification", "select": "select_funds"},
    )
    builder.add_edge("ask_clarification", END)
    builder.add_conditional_edges(
        "select_funds",
        route_after_select,
        {"build": "build_allocation", "error": "report_no_funds"},
    )
    builder.add_edge("report_no_funds", END)
    builder.add_edge("build_allocation", "explain")
    builder.add_edge("explain", END)
    return builder.compile(checkpointer=checkpointer)


def build_default_advisory_graph(llm, repo, checkpointer):
    """用真实模型构造默认图。"""
    # DeepSeek 不支持默认 response_format，使用 function calling 做结构化输出。
    profile_llm = llm.with_structured_output(
        RiskProfile, method="function_calling"
    )
    profile_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "从对话中提取风险承受能力、投资期限（月）、金额和投资目标。"
                "风险承受能力映射为 1-5，对应 R1-R5；未知字段返回 null。",
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def profile_parser(messages):
        return profile_llm.invoke(profile_prompt.invoke({"messages": messages}))

    def explainer(payload: dict) -> str:
        response = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "你是基金配置说明助手。请基于给定风险信息、候选基金和配置比例生成简洁说明，"
                        "不要编造数据，必须保留免责声明。"
                    )
                ),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        return response.content

    return build_advisory_graph(profile_parser, explainer, repo, checkpointer)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_advisory_graph.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/advisory/graph.py tests/test_advisory_graph.py
git commit -m "feat(advisory): 添加LangGraph多轮配置流程"
```

## Task 4: 多轮配置 CLI

**Files:**
- Create: `src/fund_agent/advisor_cli.py`
- Modify: `pyproject.toml`
- Modify: `README.md`

**Interfaces:**
- Produces: 命令行入口 `fund-agent-advisor`，支持交互式多轮和 `--question` 单次执行。

- [ ] **Step 1: 实现 CLI**

```python
"""基金配置建议命令行入口。"""

import argparse
import uuid

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from fund_agent.config import PROJECT_ROOT, get_settings, resolve_project_path
from fund_agent.core.llm import build_llm
from fund_agent.domains.advisory.graph import build_default_advisory_graph
from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository

console = Console()


def print_allocation(allocation: list[dict]) -> None:
    table = Table(title="参考配置")
    table.add_column("基金")
    table.add_column("类型")
    table.add_column("风险")
    table.add_column("比例")
    table.add_column("金额")
    for item in allocation:
        amount = f"{item['amount']:.2f}" if item.get("amount") is not None else "-"
        table.add_row(
            f"{item['short_name']}({item['fund_code']})",
            item["fund_type"],
            item["risk_level"],
            f"{item['weight_pct']:.1f}%",
            amount,
        )
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", help="只处理一次后退出")
    args = parser.parse_args()

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    settings = get_settings()
    if not settings.deepseek_api_key:
        console.print("[red]请先在 .env 中配置 DEEPSEEK_API_KEY[/red]")
        raise SystemExit(1)

    repo = CsvFundDataRepository(resolve_project_path(settings.market_data_dir))
    graph = build_default_advisory_graph(build_llm(settings), repo, MemorySaver())
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    def run_turn(text: str) -> dict:
        state = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
        console.print(f"[bold green]助手[/bold green]：{state['messages'][-1].content}")
        if state.get("allocation"):
            print_allocation(state["allocation"])
        return state

    if args.question:
        run_turn(args.question)
        return

    console.print("[green]基金配置助手已启动，输入 exit 退出[/green]")
    while True:
        question = console.input("[bold cyan]你[/bold cyan]：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        try:
            run_turn(question)
        except Exception as exc:
            console.print(f"[red]调用失败：{exc}[/red]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 增加入口**

在 `pyproject.toml` 的 `[project.scripts]` 中增加：

```toml
fund-agent-advisor = "fund_agent.advisor_cli:main"
```

Run: `.venv\Scripts\python -m pip install -e ".[dev]"`

- [ ] **Step 3: 更新 README**

增加：

````markdown
## 阶段 3：基金配置建议（LangGraph）

```powershell
.venv\Scripts\fund-agent-advisor
```

多轮示例：

```text
你：我想做基金配置
助手：请补充风险承受能力和投资期限
你：R3，12个月，5万
助手：给出配置比例、解释和免责声明
```
````

- [ ] **Step 4: 提交**

```bash
git add src/fund_agent/advisor_cli.py pyproject.toml README.md
git commit -m "feat(advisory): 添加多轮基金配置CLI"
```

## Task 5: 全量测试与真实多轮冒烟

**Files:**
- Modify: `README.md`（如实际启动方式有差异则校正）

- [ ] **Step 1: 运行全量测试**

Run: `.venv\Scripts\python -m pytest -q`

Expected: 全部通过。

- [ ] **Step 2: 真实多轮冒烟**

Run:

```powershell
.venv\Scripts\fund-agent-advisor --questions "我想做基金配置" "R3，12个月，5万"
```

Expected:

- 第一轮输出追问；
- 第二轮输出 R3 配置表，包含示例基金C和示例基金A；
- 配置比例合计 100%；
- 输出免责声明。

- [ ] **Step 3: 只给一句话的冒烟**

Run:

```powershell
.venv\Scripts\fund-agent-advisor --question "我风险承受能力R4，投资期限24个月，金额50000元，给我一个配置建议"
```

Expected: 直接输出配置表与解释。

- [ ] **Step 4: 提交收尾**

```bash
git add README.md
git commit -m "test: 阶段3 全量测试与多轮配置验证"
```

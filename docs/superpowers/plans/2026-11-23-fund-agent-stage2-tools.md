# 阶段2：基金持仓与业绩分析（工具调用）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在阶段 1 的 RAG 问答之上，增加基金档案、净值、收益率和持仓的查询工具，让模型通过 function calling 自己决定查什么、算什么。

**Architecture:** 新增 analytics 业务域；Repository 负责 CSV 数据访问，metrics 负责纯计算，tools 把能力包装成 LangChain Tool，agent 用显式循环完成「模型 -> tool_calls -> 执行 -> ToolMessage -> 最终回答」。

**Tech Stack:** Python 3.14、LangChain 1.x、langchain-openai、pandas、pydantic、pytest、rich、DeepSeek。

**Spec:** `../specs/2026-11-23-fund-agent-stage2-tools-design.md`

## Global Constraints

- 从 `codex/fund-agent-stage1` 拉出 `codex/fund-agent-stage2` 开发。
- 只使用本地 mock 数据，不接真实行情或内部系统。
- 数字计算必须由 Python/pandas 完成，模型只负责解释。
- 本阶段不加入对话记忆，不引入 LangGraph。
- 工具调用循环最多 6 轮。
- 保留阶段 1 的全部功能与测试。
- 所有代码继续使用中文注释，方便 Java 程序员对照学习。

---

## Task 1: Mock 市场数据与配置

**Files:**
- Create: `data/market/fund_profiles.csv`
- Create: `data/market/nav_history.csv`
- Create: `data/market/holdings.csv`
- Modify: `pyproject.toml`
- Modify: `src/fund_agent/config.py`
- Modify: `.env.example`
- Modify: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings.market_data_dir: str`，默认 `data/market`。

- [ ] **Step 1: 写失败测试**

在 `tests/test_config.py` 的 `test_defaults` 中增加：

```python
assert settings.market_data_dir == "data/market"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`

Expected: FAIL（`Settings` 没有 `market_data_dir`）。

- [ ] **Step 3: 修改配置与依赖**

在 `pyproject.toml` 的 `dependencies` 中增加：

```toml
  "pandas>=2.2",
  "pydantic>=2.7",
```

在 `Settings` 中增加：

```python
    # 阶段 2 的 mock 市场数据目录。
    market_data_dir: str = "data/market"
```

在 `.env.example` 中增加：

```dotenv
MARKET_DATA_DIR=data/market
```

安装新增依赖：

Run: `.venv\Scripts\python -m pip install -e ".[dev]"`

- [ ] **Step 4: 写 mock 数据**

`data/market/fund_profiles.csv`：

```csv
fund_code,fund_name,short_name,fund_type,risk_level,manager,inception_date
001234,示例稳健增利混合型证券投资基金,示例基金A,混合型,R3,张三,2020-03-18
005678,示例科技成长股票型证券投资基金,示例基金B,股票型,R4,李四,2021-06-01
```

`data/market/nav_history.csv`：

```csv
fund_code,trade_date,nav,accumulated_nav
001234,2025-11-20,1.0000,1.0000
001234,2025-12-19,1.0060,1.0060
001234,2026-01-20,1.0125,1.0125
001234,2026-02-20,1.0100,1.0100
001234,2026-03-20,1.0180,1.0180
001234,2026-04-20,1.0225,1.0225
001234,2026-05-20,1.0200,1.0200
001234,2026-06-19,1.0290,1.0290
001234,2026-07-20,1.0350,1.0350
001234,2026-08-20,1.0310,1.0310
001234,2026-09-18,1.0420,1.0420
001234,2026-10-20,1.0480,1.0480
001234,2026-11-20,1.0550,1.0550
005678,2025-11-20,1.0000,1.0000
005678,2025-12-19,1.0250,1.0250
005678,2026-01-20,1.0600,1.0600
005678,2026-02-20,0.9800,0.9800
005678,2026-03-20,1.0400,1.0400
005678,2026-04-20,1.1200,1.1200
005678,2026-05-20,1.0800,1.0800
005678,2026-06-19,1.1500,1.1500
005678,2026-07-20,1.2100,1.2100
005678,2026-08-20,1.1800,1.1800
005678,2026-09-18,1.3000,1.3000
005678,2026-10-20,1.2400,1.2400
005678,2026-11-20,1.3800,1.3800
```

`data/market/holdings.csv`：

```csv
fund_code,report_date,rank,stock_code,stock_name,weight_pct,industry
001234,2026-06-30,1,600519,贵州茅台,4.0,食品饮料
001234,2026-06-30,2,300750,宁德时代,3.5,新能源
001234,2026-06-30,3,601318,中国平安,3.0,金融
001234,2026-06-30,4,000858,五粮液,2.6,食品饮料
001234,2026-06-30,5,600036,招商银行,2.4,金融
001234,2026-09-30,1,600519,贵州茅台,4.2,食品饮料
001234,2026-09-30,2,300750,宁德时代,3.8,新能源
001234,2026-09-30,3,601318,中国平安,3.1,金融
001234,2026-09-30,4,000858,五粮液,2.7,食品饮料
001234,2026-09-30,5,600036,招商银行,2.5,金融
005678,2026-06-30,1,688981,中芯国际,8.1,半导体
005678,2026-06-30,2,002371,北方华创,7.6,半导体
005678,2026-06-30,3,300308,中际旭创,6.3,通信
005678,2026-06-30,4,603501,韦尔股份,5.1,半导体
005678,2026-06-30,5,300502,新易盛,4.6,通信
005678,2026-09-30,1,688981,中芯国际,8.5,半导体
005678,2026-09-30,2,002371,北方华创,7.9,半导体
005678,2026-09-30,3,300308,中际旭创,6.8,通信
005678,2026-09-30,4,603501,韦尔股份,5.4,半导体
005678,2026-09-30,5,300502,新易盛,4.9,通信
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`

Expected: 2 passed。

- [ ] **Step 6: 提交**

```bash
git add data/market pyproject.toml src/fund_agent/config.py .env.example tests/test_config.py
git commit -m "feat(analytics): 添加阶段2 mock市场数据与配置"
```

## Task 2: 收益率与最大回撤计算

**Files:**
- Create: `src/fund_agent/domains/analytics/__init__.py`
- Create: `src/fund_agent/domains/analytics/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `calculate_performance(nav_rows: list[dict]) -> dict`。
- 输入每个元素形如 `{"trade_date": "2026-08-20", "nav": 1.18}`。
- 输出含 `period_return_pct`、`max_drawdown_pct`、`days`。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.domains.analytics.metrics import calculate_performance


def test_calculate_performance():
    rows = [
        {"trade_date": "2026-01-01", "nav": 1.00},
        {"trade_date": "2026-02-01", "nav": 1.10},
        {"trade_date": "2026-03-01", "nav": 1.05},
        {"trade_date": "2026-04-01", "nav": 1.20},
    ]
    result = calculate_performance(rows)
    assert result["period_return_pct"] == 20.0
    assert result["max_drawdown_pct"] == -4.5455
    assert result["days"] == 90


def test_calculate_performance_needs_two_rows():
    result = calculate_performance([{"trade_date": "2026-01-01", "nav": 1.0}])
    assert result["error"] == "insufficient_nav_data"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_metrics.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

`src/fund_agent/domains/analytics/__init__.py` 为空文件。

`src/fund_agent/domains/analytics/metrics.py`：

```python
"""基金业绩指标计算。

这里全部是纯函数：输入净值数据，输出计算结果。
计算不交给大模型，避免数字幻觉。
"""

from datetime import date


def calculate_performance(nav_rows: list[dict]) -> dict:
    """计算区间收益率、最大回撤和区间天数。"""
    if len(nav_rows) < 2:
        return {"error": "insufficient_nav_data"}

    rows = sorted(nav_rows, key=lambda row: row["trade_date"])
    start_row = rows[0]
    end_row = rows[-1]
    start_nav = float(start_row["nav"])
    end_nav = float(end_row["nav"])
    if start_nav <= 0:
        return {"error": "invalid_nav_data"}

    peak = start_nav
    max_drawdown = 0.0
    for row in rows:
        nav = float(row["nav"])
        peak = max(peak, nav)
        drawdown = (nav / peak - 1) * 100
        max_drawdown = min(max_drawdown, drawdown)

    start_date = date.fromisoformat(start_row["trade_date"])
    end_date = date.fromisoformat(end_row["trade_date"])
    return {
        "start_date": start_row["trade_date"],
        "end_date": end_row["trade_date"],
        "start_nav": start_nav,
        "end_nav": end_nav,
        "period_return_pct": round((end_nav / start_nav - 1) * 100, 4),
        "max_drawdown_pct": round(max_drawdown, 4),
        "days": (end_date - start_date).days,
    }
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_metrics.py -v`

Expected: 2 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/analytics tests/test_metrics.py
git commit -m "feat(analytics): 添加收益率与最大回撤计算"
```

## Task 3: 数据访问接口与 CSV 实现

**Files:**
- Create: `src/fund_agent/domains/analytics/repository.py`
- Create: `src/fund_agent/domains/analytics/csv_repository.py`
- Test: `tests/test_csv_repository.py`

**Interfaces:**
- Produces: `FundDataRepository` Protocol 与 `CsvFundDataRepository(data_dir)`。
- 方法签名：

```python
get_fund_profile(fund_code: str) -> dict | None
find_funds(keyword: str) -> list[dict]
get_nav_history(fund_code: str, start_date: str, end_date: str) -> list[dict]
get_top_holdings(fund_code: str, report_date: str | None = None, top_n: int = 10) -> list[dict]
```

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository


def _write_csv(path, text):
    path.write_text(text, encoding="utf-8")


def test_csv_repository(tmp_path):
    _write_csv(
        tmp_path / "fund_profiles.csv",
        "fund_code,fund_name,short_name,fund_type,risk_level,manager,inception_date\n"
        "001234,示例基金A,示例基金A,混合型,R3,张三,2020-03-18\n",
    )
    _write_csv(
        tmp_path / "nav_history.csv",
        "fund_code,trade_date,nav,accumulated_nav\n"
        "001234,2026-08-20,1.18,1.18\n"
        "001234,2026-09-18,1.30,1.30\n"
        "001234,2026-11-20,1.38,1.38\n",
    )
    _write_csv(
        tmp_path / "holdings.csv",
        "fund_code,report_date,rank,stock_code,stock_name,weight_pct,industry\n"
        "001234,2026-06-30,1,600519,贵州茅台,4.0,食品饮料\n"
        "001234,2026-09-30,1,600519,贵州茅台,4.2,食品饮料\n"
        "001234,2026-09-30,2,300750,宁德时代,3.8,新能源\n",
    )

    repo = CsvFundDataRepository(tmp_path)
    assert repo.get_fund_profile("001234")["fund_name"] == "示例基金A"
    assert repo.get_fund_profile("999999") is None
    assert repo.find_funds("示例基金A")[0]["fund_code"] == "001234"
    nav = repo.get_nav_history("001234", "2026-09-01", "2026-11-30")
    assert [row["nav"] for row in nav] == [1.3, 1.38]
    holdings = repo.get_top_holdings("001234", None, 1)
    assert holdings[0]["report_date"] == "2026-09-30"
    assert holdings[0]["stock_name"] == "贵州茅台"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_csv_repository.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

`repository.py`：

```python
"""基金数据访问接口。"""

from typing import Protocol


class FundDataRepository(Protocol):
    def get_fund_profile(self, fund_code: str) -> dict | None: ...

    def find_funds(self, keyword: str) -> list[dict]: ...

    def get_nav_history(
        self, fund_code: str, start_date: str, end_date: str
    ) -> list[dict]: ...

    def get_top_holdings(
        self, fund_code: str, report_date: str | None = None, top_n: int = 10
    ) -> list[dict]: ...
```

`csv_repository.py`：

```python
"""基于 CSV + pandas 的数据访问实现，用于 mock 数据。"""

from pathlib import Path

import pandas as pd


class CsvFundDataRepository:
    def __init__(self, data_dir: str | Path):
        root = Path(data_dir)
        self.profiles = pd.read_csv(root / "fund_profiles.csv", dtype={"fund_code": str})
        self.nav = pd.read_csv(root / "nav_history.csv", dtype={"fund_code": str})
        self.holdings = pd.read_csv(
            root / "holdings.csv", dtype={"fund_code": str, "stock_code": str}
        )
        self.nav["trade_date"] = pd.to_datetime(self.nav["trade_date"])
        self.holdings["report_date"] = pd.to_datetime(self.holdings["report_date"])

    def get_fund_profile(self, fund_code: str) -> dict | None:
        rows = self.profiles[self.profiles["fund_code"] == fund_code]
        if rows.empty:
            return None
        row = rows.iloc[0].to_dict()
        for key in ("inception_date",):
            if key in row:
                row[key] = str(row[key])
        return row

    def find_funds(self, keyword: str) -> list[dict]:
        kw = keyword.strip()
        mask = (
            self.profiles["fund_code"].astype(str).str.contains(kw, case=False, regex=False)
            | self.profiles["fund_name"].str.contains(kw, case=False, regex=False)
            | self.profiles["short_name"].str.contains(kw, case=False, regex=False)
        )
        rows = self.profiles[mask]
        return [
            {
                "fund_code": row.fund_code,
                "fund_name": row.fund_name,
                "short_name": row.short_name,
            }
            for row in rows.itertuples()
        ]

    def get_nav_history(
        self, fund_code: str, start_date: str, end_date: str
    ) -> list[dict]:
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        rows = self.nav[
            (self.nav["fund_code"] == fund_code)
            & (self.nav["trade_date"] >= start)
            & (self.nav["trade_date"] <= end)
        ].sort_values("trade_date")
        return [
            {
                "trade_date": row.trade_date.strftime("%Y-%m-%d"),
                "nav": float(row.nav),
                "accumulated_nav": float(row.accumulated_nav),
            }
            for row in rows.itertuples()
        ]

    def get_top_holdings(
        self, fund_code: str, report_date: str | None = None, top_n: int = 10
    ) -> list[dict]:
        rows = self.holdings[self.holdings["fund_code"] == fund_code]
        if rows.empty:
            return []
        chosen = pd.to_datetime(report_date) if report_date else rows["report_date"].max()
        rows = rows[rows["report_date"] == chosen].sort_values("rank").head(top_n)
        return [
            {
                "report_date": row.report_date.strftime("%Y-%m-%d"),
                "rank": int(row.rank),
                "stock_code": row.stock_code,
                "stock_name": row.stock_name,
                "weight_pct": float(row.weight_pct),
                "industry": row.industry,
            }
            for row in rows.itertuples()
        ]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_csv_repository.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/analytics/repository.py src/fund_agent/domains/analytics/csv_repository.py tests/test_csv_repository.py
git commit -m "feat(analytics): 添加基金数据Repository与CSV实现"
```

## Task 4: LangChain 工具定义

**Files:**
- Create: `src/fund_agent/domains/analytics/tools.py`
- Test: `tests/test_analytics_tools.py`

**Interfaces:**
- Produces: `build_tools(repo: FundDataRepository) -> list[BaseTool]`。
- 工具名：`get_fund_profile`、`get_nav_history`、`calculate_period_return`、`get_top_holdings`。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.domains.analytics.tools import build_tools


class FakeRepo:
    def get_fund_profile(self, fund_code):
        if fund_code != "001234":
            return None
        return {"fund_code": "001234", "fund_name": "示例基金A", "risk_level": "R3"}

    def find_funds(self, keyword):
        if keyword in {"001234", "示例基金A"}:
            return [{"fund_code": "001234", "fund_name": "示例基金A", "short_name": "示例基金A"}]
        return []

    def get_nav_history(self, fund_code, start_date, end_date):
        return [
            {"trade_date": "2026-08-20", "nav": 1.18},
            {"trade_date": "2026-11-20", "nav": 1.38},
        ]

    def get_top_holdings(self, fund_code, report_date=None, top_n=10):
        return [
            {
                "report_date": "2026-09-30",
                "rank": 1,
                "stock_code": "600519",
                "stock_name": "贵州茅台",
                "weight_pct": 4.2,
                "industry": "食品饮料",
            }
        ]


def test_build_tools_and_invoke():
    tools = {tool.name: tool for tool in build_tools(FakeRepo())}
    assert set(tools) == {
        "get_fund_profile",
        "get_nav_history",
        "calculate_period_return",
        "get_top_holdings",
    }

    profile = tools["get_fund_profile"].invoke({"fund_code": "001234"})
    assert profile["fund_name"] == "示例基金A"

    performance = tools["calculate_period_return"].invoke(
        {"fund_code": "001234", "start_date": "2026-08-20", "end_date": "2026-11-20"}
    )
    assert performance["period_return_pct"] == 16.9492

    holdings = tools["get_top_holdings"].invoke(
        {"fund_code": "001234", "report_date": None, "top_n": 10}
    )
    assert holdings["total_weight_pct"] == 4.2


def test_tool_error_for_unknown_fund():
    tools = {tool.name: tool for tool in build_tools(FakeRepo())}
    result = tools["get_fund_profile"].invoke({"fund_code": "999999"})
    assert result["error"] == "fund_not_found"


def test_tool_resolves_fund_name():
    tools = {tool.name: tool for tool in build_tools(FakeRepo())}
    result = tools["calculate_period_return"].invoke(
        {"fund_code": "示例基金A", "start_date": "2026-08-20", "end_date": "2026-11-20"}
    )
    assert result["fund_code"] == "001234"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_analytics_tools.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

```python
"""把基金数据能力包装成 LangChain Tool。"""

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from fund_agent.domains.analytics.metrics import calculate_performance
from fund_agent.domains.analytics.repository import FundDataRepository


class FundCodeArgs(BaseModel):
    fund_code: str = Field(description="基金代码或名称，例如 005678 或 示例基金B")


class DateRangeArgs(FundCodeArgs):
    start_date: str = Field(description="开始日期，格式 YYYY-MM-DD")
    end_date: str = Field(description="结束日期，格式 YYYY-MM-DD")


class HoldingsArgs(FundCodeArgs):
    report_date: str | None = Field(
        default=None, description="报告期 YYYY-MM-DD；不传则使用最新一期"
    )
    top_n: int = Field(default=10, ge=1, le=10, description="返回前 N 大持仓")


def build_tools(repo: FundDataRepository) -> list[BaseTool]:
    def resolve_code(query: str) -> tuple[str | None, str, list[dict]]:
        query = query.strip()
        if repo.get_fund_profile(query) is not None:
            return query, "", []
        matches = repo.find_funds(query)
        if len(matches) == 1:
            return matches[0]["fund_code"], "", matches
        if len(matches) > 1:
            return None, "ambiguous_fund", matches
        return None, "fund_not_found", []

    @tool("get_fund_profile", args_schema=FundCodeArgs)
    def get_fund_profile(fund_code: str) -> dict:
        """查询基金基本信息，包括类型、风险等级和基金经理。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        profile = repo.get_fund_profile(fund_code)
        if profile is None:
            return {"error": "fund_not_found", "fund_code": fund_code}
        return profile

    @tool("get_nav_history", args_schema=DateRangeArgs)
    def get_nav_history(fund_code: str, start_date: str, end_date: str) -> dict:
        """查询基金在指定日期区间内的历史净值。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        rows = repo.get_nav_history(fund_code, start_date, end_date)
        if not rows:
            return {
                "error": "no_nav_data",
                "fund_code": fund_code,
                "start_date": start_date,
                "end_date": end_date,
            }
        return {
            "fund_code": fund_code,
            "start_date": start_date,
            "end_date": end_date,
            "nav": rows,
        }

    @tool("calculate_period_return", args_schema=DateRangeArgs)
    def calculate_period_return(
        fund_code: str, start_date: str, end_date: str
    ) -> dict:
        """计算基金指定区间的收益率与最大回撤，回答收益类问题优先使用本工具。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        rows = repo.get_nav_history(fund_code, start_date, end_date)
        result = calculate_performance(rows)
        result["fund_code"] = fund_code
        return result

    @tool("get_top_holdings", args_schema=HoldingsArgs)
    def get_top_holdings(
        fund_code: str, report_date: str | None = None, top_n: int = 10
    ) -> dict:
        """查询基金指定报告期的前 N 大持仓，并汇总这些持仓的权重合计。"""
        fund_code, error, candidates = resolve_code(fund_code)
        if fund_code is None:
            return {"error": error, "candidates": candidates}
        rows = repo.get_top_holdings(fund_code, report_date, top_n)
        if not rows:
            return {"error": "no_holdings_data", "fund_code": fund_code}
        total = round(sum(row["weight_pct"] for row in rows), 2)
        return {
            "fund_code": fund_code,
            "report_date": rows[0]["report_date"],
            "holdings": rows,
            "total_weight_pct": total,
        }

    return [
        get_fund_profile,
        get_nav_history,
        calculate_period_return,
        get_top_holdings,
    ]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_analytics_tools.py -v`

Expected: 3 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/analytics/tools.py tests/test_analytics_tools.py
git commit -m "feat(analytics): 添加基金查询与收益计算工具"
```

## Task 5: 工具调用 Agent 循环

**Files:**
- Create: `src/fund_agent/domains/analytics/agent.py`
- Test: `tests/test_agent_loop.py`

**Interfaces:**
- Produces: `AgentResult(answer: str, tool_events: list[dict])`、`run_tool_agent(llm, tools, question, max_steps=6) -> AgentResult`。

- [ ] **Step 1: 写失败测试**

```python
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from fund_agent.domains.analytics.agent import run_tool_agent


@tool("get_fund_profile")
def fake_profile(fund_code: str) -> dict:
    """查询基金基本信息。"""
    return {"fund_code": fund_code, "fund_name": "示例基金A"}


class FakeToolCallingLLM:
    def __init__(self, responses):
        self._responses = iter(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self._responses)


def test_run_tool_agent_executes_tool():
    first = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_fund_profile",
                "args": {"fund_code": "001234"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )
    second = AIMessage(content="示例基金A是一只混合型基金。")
    llm = FakeToolCallingLLM([first, second])

    result = run_tool_agent(llm, [fake_profile], "示例基金A是什么类型？")

    assert result.answer == "示例基金A是一只混合型基金。"
    assert result.tool_events[0]["tool"] == "get_fund_profile"
    assert result.tool_events[0]["result"]["fund_name"] == "示例基金A"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python -m pytest tests/test_agent_loop.py -v`

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

```python
"""显式的工具调用 Agent 循环。"""

import json
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

SYSTEM_PROMPT = (
    "你是一名基金数据分析助手。回答涉及数字的问题时，必须先调用工具获取或计算数据，"
    "不得自行编造收益率、净值或持仓。回答要简洁，并说明数据区间和报告期。"
)


@dataclass
class AgentResult:
    answer: str
    tool_events: list[dict] = field(default_factory=list)


def _execute_tool(tool_obj, args: dict) -> dict:
    try:
        result = tool_obj.invoke(args)
    except Exception as exc:
        return {"error": "tool_execution_failed", "message": str(exc)}
    return result


def run_tool_agent(llm, tools, question: str, max_steps: int = 6) -> AgentResult:
    """执行「模型 -> 工具 -> 模型」循环，直到模型给出最终回答。"""
    tool_map = {tool.name: tool for tool in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]
    events: list[dict] = []

    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        if not getattr(response, "tool_calls", None):
            return AgentResult(answer=str(response.content), tool_events=events)

        for call in response.tool_calls:
            name = call["name"]
            args = call.get("args", {})
            tool_obj = tool_map.get(name)
            if tool_obj is None:
                result = {"error": "unknown_tool", "tool": name}
            else:
                result = _execute_tool(tool_obj, args)
            events.append({"tool": name, "args": args, "result": result})
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=call["id"],
                )
            )

    return AgentResult(
        answer="达到最大工具调用次数，未能完成回答。",
        tool_events=events,
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv\Scripts\python -m pytest tests/test_agent_loop.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/analytics/agent.py tests/test_agent_loop.py
git commit -m "feat(analytics): 添加工具调用Agent循环"
```

## Task 6: 分析助手 CLI 与入口

**Files:**
- Create: `src/fund_agent/analyst_cli.py`
- Modify: `pyproject.toml`
- Modify: `README.md`

**Interfaces:**
- Consumes: `CsvFundDataRepository`、`build_tools`、`run_tool_agent`、`build_llm`。
- Produces: 命令行入口 `fund-agent-analyst`，支持 `--question` 单次执行。

- [ ] **Step 1: 实现 CLI**

```python
"""基金分析助手命令行入口。"""

import argparse
import json

from dotenv import load_dotenv
from rich.console import Console

from fund_agent.config import get_settings
from fund_agent.core.llm import build_llm
from fund_agent.domains.analytics.agent import run_tool_agent
from fund_agent.domains.analytics.csv_repository import CsvFundDataRepository
from fund_agent.domains.analytics.tools import build_tools

console = Console()


def answer_question(question: str, llm, tools) -> None:
    result = run_tool_agent(llm, tools, question)
    for event in result.tool_events:
        args = json.dumps(event["args"], ensure_ascii=False)
        console.print(f"[dim][tool] {event['tool']}({args})[/dim]")
    console.print(f"[bold green]助手[/bold green]：{result.answer}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", help="只问一次后退出")
    args = parser.parse_args()

    load_dotenv()
    settings = get_settings()
    if not settings.deepseek_api_key:
        console.print("[red]请先在 .env 中配置 DEEPSEEK_API_KEY[/red]")
        raise SystemExit(1)

    repo = CsvFundDataRepository(settings.market_data_dir)
    tools = build_tools(repo)
    llm = build_llm(settings)

    if args.question:
        answer_question(args.question, llm, tools)
        return

    console.print("[green]基金分析助手已启动，输入 exit 退出[/green]")
    while True:
        question = console.input("[bold cyan]你[/bold cyan]：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        try:
            answer_question(question, llm, tools)
        except Exception as exc:
            console.print(f"[red]调用失败：{exc}[/red]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 增加命令行入口**

在 `pyproject.toml` 的 `[project.scripts]` 中增加：

```toml
fund-agent-analyst = "fund_agent.analyst_cli:main"
```

- [ ] **Step 3: 重新安装可编辑包**

Run: `.venv\Scripts\python -m pip install -e ".[dev]"`

- [ ] **Step 4: 更新 README**

在 README 中增加：

````markdown
## 阶段 2：基金分析助手（工具调用）

```powershell
.venv\Scripts\fund-agent-analyst
```

单次提问：

```powershell
.venv\Scripts\fund-agent-analyst --question "示例基金B从2026-08-20到2026-11-20的收益率和最大回撤是多少？"
```
````

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/analyst_cli.py pyproject.toml README.md
git commit -m "feat(analytics): 添加基金分析助手CLI"
```

## Task 7: 全量测试与真实冒烟

**Files:**
- Modify: `README.md`（如有启动步骤差异则校正）

- [ ] **Step 1: 运行全量测试**

Run: `.venv\Scripts\python -m pytest -q`

Expected: 全部通过。

- [ ] **Step 2: 真实工具调用冒烟**

Run:

```powershell
.venv\Scripts\fund-agent-analyst --question "示例基金B从2026-08-20到2026-11-20的收益率和最大回撤是多少？"
```

Expected:

- 输出至少一次 `[tool] calculate_period_return(...)`；
- 回答包含约 `16.95%` 的区间收益率和约 `-4.62%` 的最大回撤；
- 不出现模型凭空编造的数字。

- [ ] **Step 3: 检查持仓工具**

Run:

```powershell
.venv\Scripts\fund-agent-analyst --question "示例基金B 2026-09-30 的前五大持仓是什么？合计权重多少？"
```

Expected: 调用 `get_top_holdings`，回答包含中芯国际、北方华创等持仓，并给出合计权重 `33.5%`。

- [ ] **Step 4: 提交收尾**

```bash
git add README.md
git commit -m "test: 阶段2 全量测试与真实工具调用验证"
```

# 阶段4C：对比、推荐与销售话术实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 4A 的对比/推荐/销售话术占位分支替换成真实业务服务，完成面试版私募 AI 专家的三条核心业务线。

**Architecture:** 对比服务解析多个产品并并行查询产品要素和业绩；推荐服务基于已提取客户画像做风险匹配和候选排序；销售话术服务用产品事实加 LLM 生成合规话术。三个服务都返回 direct answer、来源和工具轨迹，接回 LangGraph 和 FastAPI。

**Tech Stack:** Python 3.14、LangGraph、LangChain、pandas、FastAPI、DeepSeek、pytest。

**Spec:** `../specs/2026-11-30-fund-agent-stage4-sales-assistant-design.md`

## Global Constraints

- 保留 4A 澄清恢复和 4B 单产品查询。
- 对比至少需要两个产品，不足时直接追问。
- 推荐必须先做硬性字段检查，风险匹配优先于收益。
- 初步推荐不得写成核心推荐。
- 销售话术不得承诺收益，不得使用保本、稳赚、无风险。
- 所有产品事实和收益来自本地 mock 数据。

---

## Task 1: 多产品对比服务

**Files:**
- Create: `src/fund_agent/domains/sales/compare.py`
- Test: `tests/test_sales_compare.py`

**Interfaces:**
- Produces: `CompareQuery`、`build_compare_query_parser(llm)`、`CompareService.handle_compare(state)`。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.domains.sales.compare import CompareQuery, CompareService
from fund_agent.domains.sales.repository import SalesProductRepository


def test_compare_two_products():
    service = CompareService(
        SalesProductRepository("data/market"),
        lambda *args, **kwargs: [],
        lambda messages: CompareQuery(
            product_names=["方德稳健增利一号", "方德科技成长二号"]
        ),
    )
    result = service.handle_compare({"messages": []})
    answer = result["branch_result"]
    assert "方德稳健增利一号" in answer
    assert "方德科技成长二号" in answer
    assert "8.2" in answer
    assert "18.5" in answer
    assert result["answer_instruction"] == "direct"
```

- [ ] **Step 2: 实现**

```python
"""多产品对比服务。"""

from concurrent.futures import ThreadPoolExecutor

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel


class CompareQuery(BaseModel):
    product_names: list[str] = []


def build_compare_query_parser(llm):
    structured = llm.with_structured_output(
        CompareQuery, method="function_calling"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "从用户问题中提取要对比的产品名称列表。至少提取两个产品；没有就返回空列表。",
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def parse_query(messages):
        return structured.invoke(prompt.invoke({"messages": messages}))

    return parse_query


class CompareService:
    def __init__(self, product_repo, knowledge_retriever, query_parser):
        self.product_repo = product_repo
        self.knowledge_retriever = knowledge_retriever
        self.query_parser = query_parser

    def _load_product(self, name):
        product = self.product_repo.find_by_name(name)
        if not product:
            return {"name": name, "error": "product_not_found"}
        code = product["fund_code"]
        return {
            "name": product["display_name"],
            "code": code,
            "elements": self.product_repo.get_product_elements(code),
            "performance": self.product_repo.get_performance(code),
        }

    def handle_compare(self, state):
        query = self.query_parser(state.get("messages", []))
        names = query.product_names
        if len(names) < 2:
            return {
                "branch_result": "请提供至少两个产品名称，我再帮您做对比。",
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [],
            }

        with ThreadPoolExecutor(max_workers=3) as pool:
            items = list(pool.map(self._load_product, names))

        rows = []
        for item in items:
            if item.get("error"):
                rows.append(f"| {item['name']} | - | 未找到 | - | - | - |")
                continue
            element = item["elements"]
            performance = item["performance"]
            rows.append(
                f"| {item['name']} | {item['code']} | {element['risk_level']} | "
                f"{performance['one_year_return_pct']:.1f}% | "
                f"{performance['max_drawdown_pct']:.1f}% | "
                f"{float(element['min_investment']):,.0f} |"
            )

        table = (
            "| 产品 | 代码 | 风险 | 近一年收益 | 最大回撤 | 起投额 |\n"
            "|---|---|---|---:|---:|---:|\n"
            + "\n".join(rows)
        )
        valid = [item for item in items if not item.get("error")]
        conclusion = ""
        if len(valid) >= 2:
            best_return = max(valid, key=lambda x: x["performance"]["one_year_return_pct"])
            lowest_dd = max(valid, key=lambda x: x["performance"]["max_drawdown_pct"])
            conclusion = (
                f"\n\n近一年收益较高的是{best_return['name']}，"
                f"回撤相对较小的是{lowest_dd['name']}；高收益通常伴随更高波动。"
            )

        docs = []
        for item in valid:
            docs.extend(
                self.knowledge_retriever(
                    state["messages"][-1].content, fund_code=item["code"], k=2
                )
            )
        sources = []
        seen = set()
        for doc in docs:
            key = (doc.metadata.get("title"), doc.metadata.get("source_type"))
            if key not in seen:
                seen.add(key)
                sources.append(
                    {"title": key[0], "source_type": key[1]}
                )

        answer = table + conclusion + "\n\n说明：本对比基于本地 mock 数据，不构成投资建议。"
        return {
            "branch_result": answer,
            "answer_instruction": "direct",
            "sources": sources,
            "tool_events": [
                {"tool": "compare_products", "args": {"product_names": names}}
            ],
        }
```

- [ ] **Step 3: 运行测试**

Run: `.venv\Scripts\python -m pytest tests/test_sales_compare.py -v`

Expected: 1 passed。

- [ ] **Step 4: 提交**

```bash
git add src/fund_agent/domains/sales/compare.py tests/test_sales_compare.py
git commit -m "feat(sales): 添加多产品对比服务"
```

## Task 2: 产品推荐服务

**Files:**
- Create: `src/fund_agent/domains/sales/recommend.py`
- Test: `tests/test_sales_recommend.py`

**Interfaces:**
- Produces: `RecommendService.handle_recommend(state) -> dict`。

- [ ] **Step 1: 写失败测试**

```python
from fund_agent.domains.sales.recommend import RecommendService
from fund_agent.domains.sales.repository import SalesProductRepository


def test_medium_risk_recommendation():
    service = RecommendService(
        SalesProductRepository("data/market"),
        lambda *args, **kwargs: [],
    )
    result = service.handle_recommend(
        {
            "current_client_profile": {
                "investment_amount": 1000000,
                "risk_preference": "中等风险",
                "investment_horizon_months": 12,
            }
        }
    )
    answer = result["branch_result"]
    assert "初步候选" in answer
    assert "方德科技成长二号" not in answer
    assert result["answer_instruction"] == "direct"
```

- [ ] **Step 2: 实现**

```python
"""基于规则的产品推荐服务。"""

RISK_LIMITS = [
    ("保守", 2),
    ("低风险", 2),
    ("稳健", 3),
    ("中等", 3),
    ("进取", 4),
    ("高风险", 4),
    ("激进", 5),
]


class RecommendService:
    def __init__(self, product_repo, knowledge_retriever):
        self.product_repo = product_repo
        self.knowledge_retriever = knowledge_retriever

    def _risk_limit(self, preference):
        text = preference or ""
        for key, limit in RISK_LIMITS:
            if key in text:
                return limit
        return 3

    def handle_recommend(self, state):
        profile = state.get("current_client_profile") or {}
        limit = self._risk_limit(profile.get("risk_preference"))
        items = self.product_repo.list_products(
            max_drawdown=profile.get("max_drawdown"),
        )
        items = [
            item
            for item in items
            if int(str(item["risk_level"]).replace("R", "")) <= limit
        ]
        items.sort(
            key=lambda item: (
                item["one_year_return_pct"]
                + item["max_drawdown_pct"] * 0.5
            ),
            reverse=True,
        )
        selected = items[:3]
        preliminary = any(
            profile.get(field) is None
            for field in ("max_drawdown", "liquidity_need", "target_return")
        )
        level = "初步候选" if preliminary else "核心推荐"
        rows = [
            f"| {item['display_name']} | {item['risk_level']} | "
            f"{item['one_year_return_pct']:.1f}% | "
            f"{item['max_drawdown_pct']:.1f}% | "
            f"{float(item['min_investment']):,.0f} |"
            for item in selected
        ]
        table = (
            "| 产品 | 风险 | 近一年收益 | 最大回撤 | 起投额 |\n"
            "|---|---|---:|---:|---:|\n"
            + "\n".join(rows)
        )
        missing = []
        if preliminary:
            missing_text = "、".join(
                label
                for field, label in [
                    ("max_drawdown", "最大回撤承受能力"),
                    ("liquidity_need", "流动性要求"),
                    ("target_return", "收益目标"),
                ]
                if profile.get(field) is None
            )
            missing.append(f"当前为{level}，仍需确认：{missing_text}。")
        answer = (
            f"根据投资金额、风险偏好和期限，给出以下{level}：\n\n"
            + table
            + ("\n\n" + "\n".join(missing) if missing else "")
            + "\n\n说明：风险匹配优先于收益，不构成投资建议。"
        )
        return {
            "branch_result": answer,
            "answer_instruction": "direct",
            "sources": [],
            "tool_events": [{"tool": "get_product_list", "args": {"risk_limit": limit}}],
        }
```

- [ ] **Step 3: 运行测试**

Run: `.venv\Scripts\python -m pytest tests/test_sales_recommend.py -v`

Expected: 1 passed。

- [ ] **Step 4: 提交**

```bash
git add src/fund_agent/domains/sales/recommend.py tests/test_sales_recommend.py
git commit -m "feat(sales): 添加规则化产品推荐服务"
```

## Task 3: 销售话术服务

**Files:**
- Create: `src/fund_agent/domains/sales/sales_talk.py`
- Test: `tests/test_sales_talk.py`

**Interfaces:**
- Produces: `SalesTalkService.handle_sales(state) -> dict`。

- [ ] **Step 1: 实现服务**

服务解析产品名，读取产品要素、业绩和产品/尽调知识，然后用严格合规提示词让模型生成销售话术。模型失败时使用确定性模板兜底。

- [ ] **Step 2: 测试**

使用 Fake LLM 返回 `AIMessage(content="这是合规话术")`，断言回答包含产品名称、风险提示和免责声明。

- [ ] **Step 3: 提交**

```bash
git add src/fund_agent/domains/sales/sales_talk.py tests/test_sales_talk.py
git commit -m "feat(sales): 添加合规销售话术服务"
```

## Task 4: 接回 LangGraph 和 API

**Files:**
- Modify: `src/fund_agent/domains/sales/graph.py`
- Modify: `src/fund_agent/domains/sales/api.py`
- Modify: `tests/test_sales_graph.py`
- Modify: `tests/test_sales_api.py`

- [ ] **Step 1: 图增加三个 handler**

签名：

```python
def build_sales_graph(
    classifier,
    profile_parser,
    checkpointer,
    single_handler=None,
    compare_handler=None,
    recommend_handler=None,
    sales_handler=None,
):
```

`handle_compare`、`handle_sales` 有 handler 时直接返回；
`handle_recommend` 在 missing 为空时调用 `recommend_handler(state)` 并合并结果。

- [ ] **Step 2: API 注入真实服务**

创建 `CompareService`、`RecommendService`、`SalesTalkService`，传给默认图。

- [ ] **Step 3: 测试图注入**

Fake handler 返回 direct answer，断言最终回答等于 handler 结果。

- [ ] **Step 4: 提交**

```bash
git add src/fund_agent/domains/sales/graph.py src/fund_agent/domains/sales/api.py tests/test_sales_graph.py tests/test_sales_api.py
git commit -m "feat(sales): 接入对比推荐与销售话术"
```

## Task 5: 真实冒烟与收尾

- [ ] 全量测试：`.venv\Scripts\python -m pytest -q`
- [ ] 对比：两个产品查询成功，输出对比表
- [ ] 推荐：先澄清，再输出风险匹配的候选
- [ ] 销售话术：输出亮点、风险边界和合规提示
- [ ] 更新 README 并提交

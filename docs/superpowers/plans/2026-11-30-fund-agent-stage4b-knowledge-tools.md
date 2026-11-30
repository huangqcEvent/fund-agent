# 阶段4B：产品知识库与单产品查询实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 4A 状态机基础上接入产品数据、销售知识库和产品工具，完成单产品/公司查询分支。

**Architecture:** 新增 `SalesProductRepository` 读取产品要素和业绩，新增 `sales_knowledge` PGVector 集合按 `source_type` 区分产品/管理人/尽调资料，单产品服务负责解析产品名、查代码、查要素、查业绩、检索知识并组装带来源的回答。

**Tech Stack:** Python 3.14、LangChain、LangGraph、langchain-postgres、pandas、FastAPI、DeepSeek、pytest。

**Spec:** `../specs/2026-11-30-fund-agent-stage4-sales-assistant-design.md`

## Global Constraints

- 4A 的 6 类意图、状态和澄清恢复必须保持可用。
- 只使用 mock 产品数据，不接真实交易系统。
- 数字和产品事实必须来自本地数据/工具，不得由模型编造。
- 回答必须带数据日期和知识来源。
- 保留阶段 1-3 的全部测试。

---

## Task 1: 产品数据与 Repository

**Files:**
- Create: `data/market/product_elements.csv`
- Create: `data/market/product_performance.csv`
- Create: `src/fund_agent/domains/sales/repository.py`
- Test: `tests/test_sales_repository.py`

**Interfaces:**
- Produces: `SalesProductRepository`，方法：

```python
find_by_name(name: str) -> dict | None
get_product_elements(fund_code: str) -> dict | None
get_performance(fund_code: str) -> dict | None
list_products(company=None, strategy=None, max_drawdown=None, min_one_year_return=None) -> list[dict]
```

- [ ] **Step 1: 写产品 CSV**

`product_elements.csv`：

```csv
fund_code,display_name,company,strategy,risk_level,min_investment,lockup_days,open_days,management_fee_pct,redemption_rule,warning_line_pct,stop_line_pct,is_main
001234,方德稳健增利一号,方德资产,多资产复合,R3,1000000,90,每季度开放,1.0,持有不满90天赎回费1%,95,90,1
005678,方德科技成长二号,方德资产,主观股票多头,R4,1000000,180,每月开放,1.5,持有不满180天赎回费1.5%,85,80,1
003456,方德稳健短债,方德资产,债券策略,R2,100000,0,每日开放,0.3,无锁定期,0,0,0
006789,方德现金管理,方德资产,货币策略,R1,10000,0,每日开放,0.1,无锁定期,0,0,0
```

`product_performance.csv`：

```csv
fund_code,nav_date,nav,adjusted_nav,one_week_return_pct,one_month_return_pct,three_month_return_pct,six_month_return_pct,one_year_return_pct,since_inception_return_pct,max_drawdown_pct,sharpe,calmar,volatility_pct
001234,2026-11-20,1.0550,1.0550,0.7,1.2,2.3,3.8,8.2,5.5,-3.5,1.10,1.85,4.2
005678,2026-11-20,1.3800,1.3800,2.1,4.8,9.5,15.2,18.5,38.0,-12.0,0.95,1.54,18.0
003456,2026-11-20,1.0295,1.0295,0.1,0.4,0.9,1.8,4.1,2.95,-0.8,1.40,3.69,1.2
006789,2026-11-20,1.0192,1.0192,0.03,0.13,0.4,0.8,2.0,1.92,-0.1,2.0,10.0,0.2
```

- [ ] **Step 2: 写失败测试**

```python
from fund_agent.domains.sales.repository import SalesProductRepository


def test_sales_product_repository():
    repo = SalesProductRepository("data/market")
    item = repo.find_by_name("方德稳健增利一号")
    assert item["fund_code"] == "001234"
    assert repo.get_product_elements("001234")["min_investment"] == 1000000
    assert repo.get_performance("005678")["one_year_return_pct"] == 18.5
    assert [x["fund_code"] for x in repo.list_products(company="方德资产")] == [
        "001234", "005678", "003456", "006789"
    ]
```

- [ ] **Step 3: 实现 Repository**

```python
"""销售产品要素与业绩数据访问。"""

from pathlib import Path

import pandas as pd


class SalesProductRepository:
    def __init__(self, data_dir: str | Path):
        root = Path(data_dir)
        self.elements = pd.read_csv(root / "product_elements.csv", dtype={"fund_code": str})
        self.performance = pd.read_csv(root / "product_performance.csv", dtype={"fund_code": str})

    def find_by_name(self, name: str) -> dict | None:
        rows = self.elements[
            (self.elements["display_name"] == name)
            | (self.elements["fund_code"] == name)
        ]
        return rows.iloc[0].to_dict() if not rows.empty else None

    def get_product_elements(self, fund_code: str) -> dict | None:
        rows = self.elements[self.elements["fund_code"] == fund_code]
        return rows.iloc[0].to_dict() if not rows.empty else None

    def get_performance(self, fund_code: str) -> dict | None:
        rows = self.performance[self.performance["fund_code"] == fund_code]
        return rows.iloc[0].to_dict() if not rows.empty else None

    def list_products(
        self,
        company: str | None = None,
        strategy: str | None = None,
        max_drawdown: float | None = None,
        min_one_year_return: float | None = None,
    ) -> list[dict]:
        merged = self.elements.merge(self.performance, on="fund_code", how="left")
        if company:
            merged = merged[merged["company"] == company]
        if strategy:
            merged = merged[merged["strategy"].str.contains(strategy, regex=False)]
        if max_drawdown is not None:
            merged = merged[merged["max_drawdown_pct"] >= -abs(max_drawdown)]
        if min_one_year_return is not None:
            merged = merged[merged["one_year_return_pct"] >= min_one_year_return]
        return merged.to_dict(orient="records")
```

- [ ] **Step 4: 运行测试**

Run: `.venv\Scripts\python -m pytest tests/test_sales_repository.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add data/market/product_elements.csv data/market/product_performance.csv src/fund_agent/domains/sales/repository.py tests/test_sales_repository.py
git commit -m "feat(sales): 添加产品要素与业绩数据"
```

## Task 2: 销售知识库

**Files:**
- Create: `data/sales_knowledge/product/001234.md`
- Create: `data/sales_knowledge/product/005678.md`
- Create: `data/sales_knowledge/manager/张三.md`
- Create: `data/sales_knowledge/dd_notes/001234.md`
- Create: `src/fund_agent/domains/sales/knowledge.py`
- Create: `src/fund_agent/sales_ingest.py`
- Test: `tests/test_sales_knowledge.py`

**Interfaces:**
- Produces: `load_sales_documents`、`ingest_sales_knowledge`、`retrieve_sales_knowledge`。

- [ ] **Step 1: 写 Markdown 知识**

`product/001234.md`：

```markdown
# 方德稳健增利一号

基金代码：001234
产品定位：以债券打底、少量权益增强的稳健型产品。
适合客户：风险承受能力 R3 及以上，追求稳健增值、可接受小幅波动的客户。
投资策略：债券与货币市场工具为主，股票仓位不超过 40%。
风险提示：净值会波动，不承诺收益，不保本。
```

`product/005678.md`：

```markdown
# 方德科技成长二号

基金代码：005678
产品定位：科技成长股票型产品。
适合客户：风险承受能力 R4 及以上，能承受较大波动、投资期限较长的客户。
投资策略：聚焦人工智能、半导体、高端制造。
风险提示：股票仓位较高，可能出现较大回撤。
```

`manager/张三.md`：

```markdown
# 张三

所属机构：方德资产
职务：基金经理
简介：12 年证券从业经验，擅长多资产配置与回撤控制。
```

`dd_notes/001234.md`：

```markdown
# 方德稳健增利一号尽调笔记

优点：策略稳健，历史最大回撤较小，适合稳健型客户。
关注点：锁定期 90 天，短期流动性有限。
```

- [ ] **Step 2: 写失败测试**

```python
from pathlib import Path
from fund_agent.domains.sales.knowledge import load_sales_documents


def test_load_sales_documents():
    docs = load_sales_documents("data/sales_knowledge")
    assert len(docs) >= 4
    assert {d.metadata["source_type"] for d in docs} >= {"product", "manager", "dd_notes"}
```

- [ ] **Step 3: 实现知识库**

```python
"""销售知识库加载、入库和检索。"""

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fund_agent.config import get_settings
from fund_agent.core.embeddings import build_embeddings

SOURCE_TYPES = {"product", "manager", "dd_notes"}


def load_sales_documents(data_dir: str | Path) -> list[Document]:
    root = Path(data_dir)
    docs = []
    for path in sorted(root.rglob("*.md")):
        source_type = path.parent.name
        if source_type not in SOURCE_TYPES:
            continue
        metadata = {
            "source": str(path),
            "source_type": source_type,
            "title": path.stem,
        }
        if re.fullmatch(r"\d{6}", path.stem):
            metadata["fund_code"] = path.stem
        docs.append(Document(page_content=path.read_text(encoding="utf-8"), metadata=metadata))
    return docs


def ingest_sales_knowledge(data_dir=None, database_url=None):
    settings = get_settings()
    docs = load_sales_documents(data_dir or "data/sales_knowledge")
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    embeddings = build_embeddings(settings.embedding_model)
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection=database_url or settings.database_url,
        collection_name="sales_knowledge",
        pre_delete_collection=True,
        use_jsonb=True,
    )
    return len(chunks)


def retrieve_sales_knowledge(question, source_type=None, fund_code=None, k=5):
    settings = get_settings()
    embeddings = build_embeddings(settings.embedding_model)
    store = PGVector(
        embeddings=embeddings,
        connection=settings.database_url,
        collection_name="sales_knowledge",
        use_jsonb=True,
    )
    filter_dict = {}
    if source_type:
        filter_dict["source_type"] = source_type
    if fund_code:
        filter_dict["fund_code"] = fund_code
    return store.similarity_search(question, k=k, filter=filter_dict or None)
```

`src/fund_agent/sales_ingest.py`：

```python
from dotenv import load_dotenv
from rich.console import Console
from fund_agent.config import PROJECT_ROOT
from fund_agent.domains.sales.knowledge import ingest_sales_knowledge


def main():
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    count = ingest_sales_knowledge()
    Console().print(f"[green]已入库 {count} 个销售知识块[/green]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试**

Run: `.venv\Scripts\python -m pytest tests/test_sales_knowledge.py -v`

Expected: 1 passed。

- [ ] **Step 5: 提交**

```bash
git add data/sales_knowledge src/fund_agent/domains/sales/knowledge.py src/fund_agent/sales_ingest.py tests/test_sales_knowledge.py
git commit -m "feat(sales): 添加销售知识库与入库脚本"
```

## Task 3: 产品工具与单产品服务

**Files:**
- Create: `src/fund_agent/domains/sales/tools.py`
- Create: `src/fund_agent/domains/sales/single_query.py`
- Modify: `src/fund_agent/domains/sales/graph.py`
- Test: `tests/test_sales_tools.py`
- Test: `tests/test_sales_single_query.py`

**Interfaces:**
- Produces: `build_sales_tools(...)`、`SalesProductService.handle_single(state) -> dict`。

- [ ] **Step 1: 实现工具**

工具包括 `current_time`、`get_fund_code`、`get_product_key_elements`、`get_fund_performance_data`、`get_fund_performance_over_period`、`get_product_list`。实现时用 `@tool` 和 Pydantic 参数模型，返回 JSON 可序列化 dict。

- [ ] **Step 2: 实现单产品服务**

`SalesProductService` 负责：

1. 从用户问题解析 `product_name` 或 `company_name`。
2. 产品名解析基金代码。
3. 查产品要素和基本业绩。
4. 检索产品/尽调知识。
5. 组装确定性事实文本和来源。

- [ ] **Step 3: 接回 4A 图**

`build_sales_graph(..., single_handler=None)`；
`handle_single` 有 handler 时调用它，否则保留 4A 占位；
`compose_answer` 在 `answer_instruction == "direct"` 时直接返回 branch_result。

- [ ] **Step 4: 测试**

产品查询使用假 repo/retriever，断言回答包含管理费、锁定期、近一年收益和来源标题。

- [ ] **Step 5: 提交**

```bash
git add src/fund_agent/domains/sales tests/test_sales_tools.py tests/test_sales_single_query.py
git commit -m "feat(sales): 实现单产品查询与产品工具"
```

## Task 4: API 接入与真实查询

**Files:**
- Modify: `src/fund_agent/domains/sales/api.py`
- Modify: `pyproject.toml`
- Modify: `README.md`

- [ ] **Step 1: API 构建真实单产品服务**

默认图使用 `CsvFundDataRepository`、`SalesProductRepository`、`retrieve_sales_knowledge` 和 `SalesProductService`。

- [ ] **Step 2: 增加知识入库入口**

`fund-agent-sales-ingest = "fund_agent.sales_ingest:main"`。

- [ ] **Step 3: 真实冒烟**

```json
{"session_id":"demo-single","message":"方德稳健增利一号的管理费、锁定期和近一年收益是多少？"}
```

期望回答包含：

- 基金代码 `001234`
- 管理费 `1.0%`
- 锁定期 `90 天`
- 近一年收益 `8.2%`
- 知识来源

- [ ] **Step 4: 提交**

```bash
git add src/fund_agent/domains/sales/api.py pyproject.toml README.md
git commit -m "feat(sales): 接入单产品查询API"
```

"""销售产品要素与业绩数据访问。"""

from pathlib import Path

import pandas as pd


class SalesProductRepository:
    def __init__(self, data_dir: str | Path):
        root = Path(data_dir)
        self.elements = pd.read_csv(
            root / "product_elements.csv", dtype={"fund_code": str}
        )
        self.performance = pd.read_csv(
            root / "product_performance.csv", dtype={"fund_code": str}
        )

    def find_by_name(self, name: str) -> dict | None:
        """按展示名或基金代码查找产品。"""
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
        """按公司、策略、回撤和收益筛选产品。"""
        merged = self.elements.merge(self.performance, on="fund_code", how="left")
        if company:
            merged = merged[merged["company"] == company]
        if strategy:
            merged = merged[
                merged["strategy"].str.contains(strategy, regex=False)
            ]
        if max_drawdown is not None:
            merged = merged[merged["max_drawdown_pct"] >= -abs(max_drawdown)]
        if min_one_year_return is not None:
            merged = merged[
                merged["one_year_return_pct"] >= min_one_year_return
            ]
        return merged.to_dict(orient="records")

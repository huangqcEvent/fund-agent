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
        self.nav_history = pd.read_csv(
            root / "nav_history.csv", dtype={"fund_code": str}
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

    def search_products(self, keyword: str) -> list[dict]:
        """按产品名、公司、经理或策略搜索产品。"""
        merged = self.elements.merge(self.performance, on="fund_code", how="left")
        mask = (
            merged["display_name"].str.contains(keyword, case=False, regex=False)
            | merged["company"].str.contains(keyword, case=False, regex=False)
            | merged["manager_name"].str.contains(keyword, case=False, regex=False)
            | merged["strategy"].str.contains(keyword, case=False, regex=False)
        )
        return merged[mask].to_dict(orient="records")

    def get_nav_history(self, fund_code: str, limit: int = 20) -> list[dict]:
        """返回最近 N 条净值记录，按日期升序。"""
        rows = self.nav_history[
            self.nav_history["fund_code"] == fund_code
        ].copy()
        rows["trade_date"] = pd.to_datetime(rows["trade_date"])
        rows = rows.sort_values("trade_date").tail(limit)
        return [
            {
                "trade_date": row.trade_date.strftime("%Y-%m-%d"),
                "nav": float(row.nav),
                "accumulated_nav": float(row.accumulated_nav),
            }
            for row in rows.itertuples()
        ]

    def get_products_by_manager(self, manager_name: str) -> list[dict]:
        """查询某位经理管理的产品。"""
        merged = self.elements.merge(self.performance, on="fund_code", how="left")
        return merged[
            merged["manager_name"].str.contains(
                manager_name, case=False, regex=False
            )
        ].to_dict(orient="records")

    def get_company_profile(self, company_name: str) -> dict | None:
        """CSV 演示数据没有管理人公司资料。"""
        return None

    def get_manager_profiles(self, manager_name: str) -> list[dict]:
        """CSV 演示数据没有基金经理个人资料。"""
        return []

    def search_fund_documents(
        self,
        fund_code: str,
        keyword: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """CSV 演示数据没有独立文档元数据表。"""
        return []

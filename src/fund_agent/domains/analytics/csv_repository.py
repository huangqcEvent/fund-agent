"""基于 CSV + pandas 的数据访问实现，用于本地 mock 数据。

pandas 的 DataFrame 可以理解为内存中的二维表，
类似 Java 里的 List<Map<String, Object>>，但查询和计算更方便。
"""

from pathlib import Path

import pandas as pd


class CsvFundDataRepository:
    def __init__(self, data_dir: str | Path):
        root = Path(data_dir)
        # dtype 指定基金代码、股票代码为字符串，避免 001234 被解析成 1234。
        self.profiles = pd.read_csv(root / "fund_profiles.csv", dtype={"fund_code": str})
        self.nav = pd.read_csv(root / "nav_history.csv", dtype={"fund_code": str})
        self.holdings = pd.read_csv(
            root / "holdings.csv", dtype={"fund_code": str, "stock_code": str}
        )
        # 日期列统一转成 datetime，方便比较和排序。
        self.nav["trade_date"] = pd.to_datetime(self.nav["trade_date"])
        self.holdings["report_date"] = pd.to_datetime(self.holdings["report_date"])

    def get_fund_profile(self, fund_code: str) -> dict | None:
        rows = self.profiles[self.profiles["fund_code"] == fund_code]
        if rows.empty:
            return None
        row = rows.iloc[0].to_dict()
        # pandas 的日期可能是 Timestamp，这里统一转成字符串，方便工具序列化。
        for key in ("inception_date",):
            if key in row:
                row[key] = str(row[key])
        return row

    def find_funds(self, keyword: str) -> list[dict]:
        """按代码、全名或短名模糊查找基金。"""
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
        # 不传报告期时，默认使用最新一期。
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

"""基金数据访问接口。

Protocol 是 Python 的「结构化接口」：实现类只要方法签名匹配即可，
不强制继承。Java 程序员可以拿它类比一个 interface / Repository 接口。
"""

from typing import Protocol


class FundDataRepository(Protocol):
    def get_fund_profile(self, fund_code: str) -> dict | None: ...

    def find_funds(self, keyword: str) -> list[dict]: ...

    def list_funds(self, max_risk: int | None = None) -> list[dict]: ...

    def get_nav_history(
        self, fund_code: str, start_date: str, end_date: str
    ) -> list[dict]: ...

    def get_top_holdings(
        self, fund_code: str, report_date: str | None = None, top_n: int = 10
    ) -> list[dict]: ...

"""基于规则的产品推荐服务。"""

import re

RISK_LIMITS = [
    ("保守", 2),
    ("低风险", 2),
    ("稳健", 3),
    ("中等", 3),
    ("进取", 4),
    ("高风险", 4),
    ("激进", 5),
]


def risk_level_number(value) -> int | None:
    """把 R1-R5、1-5 转成数字；未披露或非法值返回 None。"""
    text = str(value or "").strip().upper().replace(" ", "")
    match = re.fullmatch(r"R?([1-5])", text)
    return int(match.group(1)) if match else None


def risk_limit_from_preference(preference: str | None) -> int:
    text = str(preference or "")
    direct = re.search(r"R\s*([1-5])", text, flags=re.IGNORECASE)
    if direct:
        return int(direct.group(1))
    for key, limit in RISK_LIMITS:
        if key in text:
            return limit
    return 3


def _safe_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _format_pct(value) -> str:
    number = _safe_float(value)
    return "数据暂缺" if number is None else f"{number:.1f}%"


def _format_amount(value) -> str:
    number = _safe_float(value)
    return "数据暂缺" if number is None else f"{number:,.0f}"


class RecommendService:
    def __init__(self, product_repo, knowledge_retriever):
        self.product_repo = product_repo
        self.knowledge_retriever = knowledge_retriever

    def _risk_limit(self, preference: str | None) -> int:
        return risk_limit_from_preference(preference)

    def handle_recommend(self, state) -> dict:
        profile = state.get("current_client_profile") or {}
        limit = self._risk_limit(profile.get("risk_preference"))
        items = []
        for item in self.product_repo.list_products(
            max_drawdown=profile.get("max_drawdown"),
        ):
            risk = risk_level_number(item.get("risk_level"))
            if risk is not None and risk <= limit:
                items.append(item)
        items.sort(
            key=lambda item: self._score(item),
            reverse=True,
        )
        selected = items[:3]
        preliminary = any(
            profile.get(field) is None
            for field in ("max_drawdown", "liquidity_need", "target_return")
        )
        level = "初步候选" if preliminary else "核心推荐"
        if not selected:
            return {
                "branch_result": (
                    "当前快照缺少可核验的风险等级或业绩数据，"
                    "暂时无法生成产品推荐。请补充产品风险等级和业绩后再试。"
                ),
                "answer_instruction": "direct",
                "sources": [],
                "tool_events": [
                    {"tool": "get_product_list", "args": {"risk_limit": limit}}
                ],
            }

        rows = [
            f"| {item['display_name']} | {item['code'] if 'code' in item else item['fund_code']} | "
            f"{item['risk_level']} | {_format_pct(item.get('one_year_return_pct'))} | "
            f"{_format_pct(item.get('max_drawdown_pct'))} | "
            f"{_format_amount(item.get('min_investment'))} |"
            for item in selected
        ]
        table = (
            "| 产品 | 代码 | 风险 | 近一年收益 | 最大回撤 | 起投额 |\n"
            "|---|---|---|---:|---:|---:|\n"
            + "\n".join(rows)
        )
        notes = []
        if preliminary:
            labels = [
                ("max_drawdown", "最大回撤承受能力"),
                ("liquidity_need", "流动性要求"),
                ("target_return", "收益目标"),
            ]
            missing = "、".join(label for field, label in labels if profile.get(field) is None)
            notes.append(f"当前为{level}，正式推荐前仍需确认：{missing}。")

        docs = []
        for item in selected:
            code = item.get("fund_code") or item.get("code")
            docs.extend(
                self.knowledge_retriever(
                    "产品推荐", fund_code=code, k=1
                )
            )
        sources = []
        seen = set()
        for doc in docs:
            key = (doc.metadata.get("title"), doc.metadata.get("source_type"))
            if key not in seen:
                seen.add(key)
                sources.append({"title": key[0], "source_type": key[1]})

        answer = (
            f"根据投资金额、风险偏好和期限，给出以下{level}：\n\n"
            + table
            + ("\n\n" + "\n".join(notes) if notes else "")
            + "\n\n说明：风险匹配优先于收益，本结果不构成投资建议。"
        )
        return {
            "branch_result": answer,
            "answer_instruction": "direct",
            "sources": sources,
            "tool_events": [
                {"tool": "get_product_list", "args": {"risk_limit": limit}}
            ],
        }

    @staticmethod
    def _score(item: dict) -> tuple[int, float]:
        one_year = _safe_float(item.get("one_year_return_pct"))
        drawdown = _safe_float(item.get("max_drawdown_pct"))
        complete = one_year is not None and drawdown is not None
        score = (
            one_year + drawdown * 0.5
            if complete
            else float("-inf")
        )
        return (1 if complete else 0, score)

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

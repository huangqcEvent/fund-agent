"""配置建议的数据模型。

RiskProfile 是 LangGraph 从多轮对话中提取出的结构化状态；
AllocationItem 是最终展示给用户的配置项。
"""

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

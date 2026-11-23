"""基金业绩指标计算。

这里全部是纯函数：输入净值数据，输出计算结果。
计算不交给大模型，避免数字幻觉。
"""

from datetime import date


def calculate_performance(nav_rows: list[dict]) -> dict:
    """计算区间收益率、最大回撤和区间天数。

    Args:
        nav_rows: 每项至少包含 trade_date（YYYY-MM-DD）和 nav。

    Returns:
        成功时返回收益指标；数据不足时返回 {"error": "insufficient_nav_data"}。
    """
    if len(nav_rows) < 2:
        return {"error": "insufficient_nav_data"}

    # 按日期排序，确保 start/end 与净值序列顺序一致。
    rows = sorted(nav_rows, key=lambda row: row["trade_date"])
    start_row = rows[0]
    end_row = rows[-1]
    start_nav = float(start_row["nav"])
    end_nav = float(end_row["nav"])
    if start_nav <= 0:
        return {"error": "invalid_nav_data"}

    # 最大回撤：从历史最高点回落到当前点的最大跌幅。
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

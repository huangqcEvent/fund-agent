"""销售助手 checkpointer 工厂测试。"""

from fund_agent.domains.sales.checkpoint import sales_checkpointer


def test_checkpointer_factory():
    with sales_checkpointer() as (saver, mode):
        assert saver is not None
        assert mode in {"postgres", "memory"}

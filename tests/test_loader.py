"""文档加载器的单元测试。"""

from fund_agent.domains.qa.loader import load_fund_documents


def test_load_fund_documents(tmp_path):
    """应只读取 .md/.txt 文件，并携带 source 与 name 元数据。"""
    (tmp_path / "a.md").write_text("# 基金A\n风险等级 R3", encoding="utf-8")
    (tmp_path / "b.txt").write_text("基金B 净值 1.2", encoding="utf-8")
    # 非支持类型应被忽略。
    (tmp_path / "ignore.csv").write_text("x,y", encoding="utf-8")

    docs = load_fund_documents(tmp_path)

    assert len(docs) == 2
    assert {d.metadata["name"] for d in docs} == {"a", "b"}
    assert all(d.metadata["source"].endswith((".md", ".txt")) for d in docs)

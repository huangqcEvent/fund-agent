"""入库模块的单元测试。

测试不连接真实 PostgreSQL，而是替换 PGVector 的 from_documents 方法，
验证分块逻辑与调用参数，保证离线、快速、可复现。
"""

from langchain_core.documents import Document

from fund_agent.domains.qa.ingest import build_vectorstore, split_documents


def test_split_documents_preserves_metadata():
    """分块后应产生多块，且保留原始元数据（如文件名）。"""
    doc = Document(page_content="这是基金文档内容。" * 60, metadata={"name": "示例基金A"})
    chunks = split_documents([doc], chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["name"] == "示例基金A" for c in chunks)


def test_build_vectorstore(monkeypatch):
    """写入向量库时应把连接串与集合名传给 PGVector。"""
    captured = {}

    def fake_from_documents(documents, embedding, connection, collection_name, **kwargs):
        captured["documents"] = documents
        captured["connection"] = connection
        captured["collection_name"] = collection_name
        return "fake-store"

    monkeypatch.setattr(
        "fund_agent.domains.qa.ingest.PGVector.from_documents",
        fake_from_documents,
    )
    chunks = [Document(page_content="x")]
    store = build_vectorstore(chunks, "fake-emb", "fake-url", "fake-collection")

    assert store == "fake-store"
    assert captured["connection"] == "fake-url"
    assert captured["collection_name"] == "fake-collection"

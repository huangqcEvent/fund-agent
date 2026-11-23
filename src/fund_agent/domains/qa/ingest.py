"""入库脚本。

把基金文档切分后写入 PostgreSQL + pgvector 向量库。
"""

from pathlib import Path

from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fund_agent.config import get_settings, resolve_project_path
from fund_agent.core.embeddings import build_embeddings
from fund_agent.domains.qa.loader import load_fund_documents


def split_documents(docs, chunk_size: int = 800, chunk_overlap: int = 100):
    """把长文档切成适合检索的小块，块间保留 overlap 避免语义断裂。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # 中文优先按换行、句号、逗号等边界切分。
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(
    chunks, embeddings, database_url: str, collection_name: str
) -> PGVector:
    """把文档块写入 PGVector，返回向量库实例。"""
    return PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection=database_url,
        collection_name=collection_name,
        use_jsonb=True,
    )


def ingest(
    data_dir: str | None = None,
    database_url: str | None = None,
    collection_name: str | None = None,
) -> tuple[int, str]:
    """完整入库流程：加载 -> 切分 -> 写入向量库，返回（块数, 集合名）。"""
    settings = get_settings()
    data_dir = resolve_project_path(data_dir or settings.data_dir)
    database_url = database_url or settings.database_url
    collection_name = collection_name or settings.pg_collection_name

    embeddings = build_embeddings(settings.embedding_model)
    docs = load_fund_documents(data_dir)
    chunks = split_documents(docs)
    build_vectorstore(chunks, embeddings, database_url, collection_name)
    return len(chunks), collection_name

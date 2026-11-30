"""销售知识库加载、入库和检索。"""

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fund_agent.config import get_settings, resolve_project_path
from fund_agent.core.embeddings import build_embeddings

SOURCE_TYPES = {"product", "manager", "dd_notes"}
COLLECTION_NAME = "sales_knowledge"


def load_sales_documents(data_dir: str | Path) -> list[Document]:
    """读取销售知识 Markdown，并按目录写入来源类型。"""
    root = Path(data_dir)
    docs = []
    for path in sorted(root.rglob("*.md")):
        source_type = path.parent.name
        if source_type not in SOURCE_TYPES:
            continue
        metadata = {
            "source": str(path),
            "source_type": source_type,
            "title": path.stem,
        }
        if re.fullmatch(r"\d{6}", path.stem):
            metadata["fund_code"] = path.stem
        docs.append(
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata=metadata,
            )
        )
    return docs


def ingest_sales_knowledge(data_dir=None, database_url=None) -> int:
    """重建 sales_knowledge 集合，返回入库块数。"""
    settings = get_settings()
    root = resolve_project_path(data_dir or "data/sales_knowledge")
    docs = load_sales_documents(root)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    embeddings = build_embeddings(settings.embedding_model)
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection=database_url or settings.database_url,
        collection_name=COLLECTION_NAME,
        pre_delete_collection=True,
        use_jsonb=True,
    )
    return len(chunks)


def retrieve_sales_knowledge(
    question: str,
    source_type: str | None = None,
    fund_code: str | None = None,
    k: int = 5,
) -> list[Document]:
    """按语义检索销售知识，可过滤资料类型和基金代码。"""
    settings = get_settings()
    embeddings = build_embeddings(settings.embedding_model)
    store = PGVector(
        embeddings=embeddings,
        connection=settings.database_url,
        collection_name=COLLECTION_NAME,
        use_jsonb=True,
    )
    filter_dict = {}
    if source_type:
        filter_dict["source_type"] = source_type
    if fund_code:
        filter_dict["fund_code"] = fund_code
    return store.similarity_search(question, k=k, filter=filter_dict or None)

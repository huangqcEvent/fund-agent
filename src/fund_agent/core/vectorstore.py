"""向量库封装。

使用 PostgreSQL 的 pgvector 扩展作为向量存储，通过 LangChain 的 PGVector 访问。
Java 程序员可以把它理解为：一个针对向量列的 DAO，底层是 PostgreSQL 表。

pgvector 是 PostgreSQL 的一个扩展，新增 vector 类型与相似度检索能力；
相比内存/本地文件向量库，它更贴近企业级后端技术栈，便于和业务数据共存。
"""

from langchain_postgres import PGVector


def load_vectorstore(embeddings, database_url: str, collection_name: str) -> PGVector:
    """连接一个已存在的 PGVector 集合，用于查询检索。"""
    return PGVector(
        embeddings=embeddings,
        connection=database_url,
        collection_name=collection_name,
        # 元数据用 jsonb 存储，后续过滤与调试更方便。
        use_jsonb=True,
    )

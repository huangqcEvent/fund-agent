"""基金文档加载器。

负责把磁盘上的 .md / .txt 文件读成 LangChain 的 Document 对象。
Java 程序员可以把它理解为：遍历目录读取文件，并包装成领域对象返回，
类似 Java 里用 Files.walk + BufferedReader 读取后映射为 DTO。
"""

from pathlib import Path

from langchain_core.documents import Document

# 目前只支持 Markdown 和纯文本，后续可扩展 PDF、DOCX 等。
SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_fund_documents(data_dir: str | Path) -> list[Document]:
    """递归读取目录下的基金文档。

    Args:
        data_dir: 基金文档所在目录。

    Returns:
        Document 列表。每个 Document 携带两段元数据：
        - source: 文件完整路径
        - name: 不含扩展名的文件名，用于回答时标注来源
    """
    root = Path(data_dir)
    documents: list[Document] = []

    # rglob("*") 等价于 Java 里递归遍历目录树，sorted 保证顺序稳定。
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        # 以 UTF-8 读取全文；encoding 显式声明，避免 Windows 默认编码带来乱码。
        text = path.read_text(encoding="utf-8")
        documents.append(
            Document(
                page_content=text,
                metadata={"source": str(path), "name": path.stem},
            )
        )
    return documents

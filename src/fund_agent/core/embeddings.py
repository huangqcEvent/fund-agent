"""本地向量化（Embedding）封装。

向量化的作用是把文本变成一组浮点数向量，语义相近的文本在向量空间里距离更近。
Java 程序员可以把它类比为：把对象序列化成可用于相似度计算的数字指纹。

这里选用 fastembed：它用 ONNX 在本地 CPU 上跑 BGE 中文小模型，
不需要安装 PyTorch，也无需调用外部 embedding API，适合入门与离线演示。
"""

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


class FastEmbedEmbeddings(Embeddings):
    """实现 LangChain Embeddings 接口的本地向量化类。

    LangChain 只关心两个方法：批量向量化文档、向量化单条查询。
    实现这个接口后，向量库（Chroma）就能直接消费它。
    """

    def __init__(self, model_name: str):
        self._model_name = model_name
        # fastembed 在首次构造时下载模型到本地缓存，需要联网。
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts):
        """批量向量化文档，返回 list[list[float]]。"""
        # list() 把生成器转成普通列表，tolist() 把 numpy 数组转成 Python 列表。
        return [vector.tolist() for vector in self._model.embed(list(texts))]

    def embed_query(self, text):
        """向量化单条查询，返回 list[float]。"""
        # embed 接收的是可迭代对象，所以把单条文本包成列表再取第一个结果。
        return list(self._model.embed([text]))[0].tolist()


def build_embeddings(model_name: str) -> FastEmbedEmbeddings:
    """根据模型名构造向量化实例。"""
    return FastEmbedEmbeddings(model_name=model_name)

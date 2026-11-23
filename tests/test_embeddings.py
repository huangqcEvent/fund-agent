"""向量化封装的单元测试。

测试用假模型替换 fastembed 的真实 TextEmbedding，
避免依赖网络下载，保证测试离线、快速、可复现。
"""

import numpy as np

from fund_agent.core.embeddings import FastEmbedEmbeddings, build_embeddings


class FakeModel:
    """返回固定 5 维向量的假模型，模拟 fastembed 返回 numpy 数组的行为。"""

    def embed(self, texts):
        return np.array([[0.1] * 5 for _ in texts])


def test_embed_documents_shape(monkeypatch):
    """批量向量化应返回与输入等长、维度一致的向量列表。"""
    monkeypatch.setattr(
        "fund_agent.core.embeddings.TextEmbedding",
        lambda model_name: FakeModel(),
    )
    embeddings = FastEmbedEmbeddings("fake-model")
    vectors = embeddings.embed_documents(["a", "b"])
    assert len(vectors) == 2
    assert all(len(v) == 5 for v in vectors)


def test_embed_query(monkeypatch):
    """单条查询向量化应返回单个向量。"""
    monkeypatch.setattr(
        "fund_agent.core.embeddings.TextEmbedding",
        lambda model_name: FakeModel(),
    )
    embeddings = build_embeddings("fake-model")
    assert len(embeddings.embed_query("问题")) == 5

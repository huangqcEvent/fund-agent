"""RAG 问答链的单元测试。"""

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from fund_agent.domains.qa.chain import build_qa_chain, format_docs


class FakeRetriever:
    """假检索器：无论问什么都返回同一条示例文档。"""

    def __call__(self, query, *args, **kwargs):
        return [
            Document(
                page_content="示例基金A风险等级为 R3",
                metadata={"name": "示例基金A"},
            )
        ]


def test_format_docs_includes_source():
    """格式化后应带编号与来源文件名。"""
    text = format_docs([Document(page_content="正文", metadata={"name": "示例基金A"})])
    assert "[1]" in text
    assert "示例基金A" in text


def test_build_qa_chain_answers():
    """链式调用应能返回包含答案的字符串。"""
    # 用一个固定输出的假模型，避免真实网络调用。
    fake_llm = RunnableLambda(lambda _: "根据资料，风险等级为 R3")
    chain = build_qa_chain(fake_llm, FakeRetriever())
    result = chain.invoke({"question": "基金A的风险等级？"})
    assert "R3" in result

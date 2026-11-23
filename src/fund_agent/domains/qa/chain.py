"""RAG 问答链。

用 LangChain 的 LCEL（LangChain Expression Language）把多个步骤用 | 连接起来，
数据从左侧流到右侧。Java 程序员可以把它类比为：函数式编程里的链式调用，
或者把多个 Processor 串成一个 Pipeline。
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from fund_agent.domains.qa.prompt import qa_prompt


def format_docs(docs) -> str:
    """把检索到的文档块拼成一段带编号的上下文。"""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("name", doc.metadata.get("source", "未知来源"))
        blocks.append(f"[{i}] {doc.page_content}\n（来源：{source}）")
    return "\n\n".join(blocks)


def build_qa_chain(llm, retriever):
    """组装问答链：取问题 -> 检索 -> 格式化 -> 填提示词 -> 模型 -> 文本输出。"""
    # 从输入字典里取出 question 字段；lambda 需要包成 Runnable 才能参与 | 链式。
    get_question = RunnableLambda(lambda x: x["question"])
    context_chain = get_question | retriever | format_docs
    return (
        {"context": context_chain, "question": get_question}
        | qa_prompt
        | llm
        | StrOutputParser()
    )

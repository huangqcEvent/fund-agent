"""RAG 问答的提示词模板。

Java 程序员可以把它理解为：把「提示词」当作一个带占位符的模板，
运行时用检索结果和用户问题填充，类似 StringTemplate / MessageFormat。
"""

from langchain_core.prompts import ChatPromptTemplate

# 系统提示词：约束模型「只依据资料回答 + 标注来源」。
QA_SYSTEM = (
    "你是一名基金文档问答助手。请只依据用户提供的资料回答问题，"
    "并在每条结论后用 [编号] 标注来源。若资料不足以回答，请明确说明。"
)

# from_messages 会生成「system + human」两条消息；
# {context} 与 {question} 是运行时填充的占位符。
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM),
        ("human", "资料：\n{context}\n\n问题：{question}"),
    ]
)

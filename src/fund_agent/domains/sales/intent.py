"""意图分类与客户画像抽取。"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from fund_agent.domains.sales.models import ClientProfile, IntentResult

INTENT_DESCRIPTIONS = """
- single_query：单产品/公司查询，只围绕一个产品或管理人。
- compare：多产品对比，要求比较两个或多个产品。
- recommend：产品推荐，询问什么产品好或提供客户条件希望推荐。
- sales_talk：销售话术，询问如何向客户介绍或推荐。
- clarify：问题缺少关键信息、产品名模糊或对象不明确。
- other：与基金产品、对比、推荐、销售话术无关。
"""


def build_intent_classifier(llm):
    """构造基于 DeepSeek function calling 的意图分类器。"""
    structured = llm.with_structured_output(
        IntentResult, method="function_calling"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是私募基金销售助手的意图分类器。"
                "请从以下六类中选择最合适的一类；无法判断时选择 clarify。"
                + INTENT_DESCRIPTIONS,
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def classify(messages):
        return structured.invoke(prompt.invoke({"messages": messages}))

    return classify


def build_profile_parser(llm):
    """构造客户画像抽取器。"""
    structured = llm.with_structured_output(
        ClientProfile, method="function_calling"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "从对话中提取客户投资金额、风险偏好、投资期限（月）、收益目标、"
                "最大回撤、流动性需求、策略偏好和投资目标。未知字段返回 null。",
            ),
            MessagesPlaceholder("messages"),
        ]
    )

    def parse_profile(messages):
        return structured.invoke(prompt.invoke({"messages": messages}))

    return parse_profile

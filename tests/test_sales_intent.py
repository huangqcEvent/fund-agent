"""销售助手意图模型的单元测试。"""

from fund_agent.domains.sales.intent import build_intent_classifier


class FakeStructuredModel:
    def __init__(self, result):
        self.result = result

    def invoke(self, messages):
        return self.result


class FakeLLM:
    def __init__(self, result):
        self.result = result

    def with_structured_output(self, schema, method=None):
        return FakeStructuredModel(self.result)


def test_build_intent_classifier():
    from fund_agent.domains.sales.models import IntentResult

    result = IntentResult(intent="recommend", confidence=0.9, reason="用户要求推荐")
    classifier = build_intent_classifier(FakeLLM(result))
    actual = classifier([])
    assert actual.intent == "recommend"

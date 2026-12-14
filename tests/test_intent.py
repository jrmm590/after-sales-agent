"""意图分类的测试：重点验「带上历史」这件事真的做到了。

反问订单号之后用户只回一串数字，分类器看不到上一轮就判不出这是订单号。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from app import intent
from app.schemas import ChatMessage


class FakeModel:
    """假的分类模型：记下收到消息，返回预设结果。

    kind=None 用来演「模型没吐那个函数」——LangChain 返回 None，不抛异常。
    """

    def __init__(self, kind="logistics"):
        self.kind = kind
        self.seen = None

    async def ainvoke(self, messages):
        self.seen = messages
        return None if self.kind is None else intent.Intent(intent=self.kind)


async def test_历史会拼进分类消息(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(intent, "get_structured_model", lambda schema: model)

    history = [
        ChatMessage(role="user", content="我的快递到哪了"),
        ChatMessage(role="assistant", content="请提供您的订单号"),
    ]
    result = await intent.classify("1001", history)

    assert result == "logistics"
    assert [m.content for m in model.seen if isinstance(m, HumanMessage)] == [
        "我的快递到哪了",
        "1001",
    ]
    assert [m.content for m in model.seen if isinstance(m, AIMessage)] == [
        "请提供您的订单号"
    ]


async def test_历史太长只带最近两轮(monkeypatch):
    """带太多既费 token，也容易被无关的旧话题带偏。"""
    model = FakeModel()
    monkeypatch.setattr(intent, "get_structured_model", lambda schema: model)

    history = [
        ChatMessage(
            role="user" if i % 2 == 0 else "assistant", content=f"第{i}条"
        )
        for i in range(10)
    ]
    await intent.classify("现在的问题", history)

    assert len(model.seen) == 1 + 4 + 1, "系统提示 + 最近 4 条 + 当前问题"
    assert model.seen[-1].content == "现在的问题"
    assert model.seen[1].content == "第6条"


async def test_没有历史也能用(monkeypatch):
    model = FakeModel("chitchat")
    monkeypatch.setattr(intent, "get_structured_model", lambda schema: model)

    result = await intent.classify("你好")

    assert result == "chitchat"
    assert len(model.seen) == 2


async def test_模型没返回结果时按knowledge处理(monkeypatch):
    """判空不是为了改行为（本来也兜住了），是为了日志里不是一条假 traceback。"""
    monkeypatch.setattr(intent, "get_structured_model", lambda schema: FakeModel(None))

    assert await intent.classify("耳机买了五天能退吗") == "knowledge"


async def test_字段类型不对时按knowledge处理(monkeypatch):
    """吐出 intent=null 时是 ValidationError，不是 None，以前会冒成 502。"""
    calls = {"n": 0}

    class BadModel:
        async def ainvoke(self, messages):
            calls["n"] += 1
            try:
                intent.Intent.model_validate({"intent": None})
            except ValidationError as exc:
                raise exc

    monkeypatch.setattr(intent, "get_structured_model", lambda schema: BadModel())

    assert await intent.classify("耳机买了五天能退吗") == "knowledge"
    assert calls["n"] == 2


# ---- sensitive 这一类 ----

async def test_判成敏感就原样返回敏感(monkeypatch):
    """分类器报 sensitive 时不能被悄悄降级成 knowledge——那是把投诉交给模型答。"""
    model = FakeModel("sensitive")
    monkeypatch.setattr(intent, "get_structured_model", lambda schema: model)

    assert await intent.classify("我要起诉你们") == "sensitive"


def test_四类之外的值模型发明不了():
    """Literal 是硬约束：写进 schema 的枚举，不是靠提示词求模型别乱来。"""
    for kind in ("chitchat", "logistics", "knowledge", "sensitive"):
        assert intent.Intent(intent=kind).intent == kind

    with pytest.raises(ValidationError):
        intent.Intent(intent="refund")


def test_提示词里给了sensitive的判据和取向():
    """分类全靠这段提示词，改了就要有测试挡住。

    特别是最后一句的「反向保守」：政策类拿不准选 knowledge，
    涉投诉法律拿不准要选 sensitive——两边兜底方向相反，写错就跑偏。
    """
    prompt = intent.INTENT_PROMPT
    for kind in ("chitchat", "logistics", "knowledge", "sensitive"):
        assert kind in prompt, kind
    assert "12315" in prompt and "起诉" in prompt
    assert "拿不准就选 sensitive" in prompt
    assert "拿不准就选 knowledge" in prompt
    assert "四类" in prompt, "加了新类别要同步改数量，不然模型以为只要选三个"


def test_敏感类有固定话术():
    """REPLIES["sensitive"] 是转人工时用户当场看到的那句，不能是空的。"""
    reply = intent.REPLIES["sensitive"]
    assert "人工" in reply
    assert len(reply) > 10


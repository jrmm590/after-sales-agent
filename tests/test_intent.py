"""意图分类的测试：重点验「带上历史」这件事真的做到了。

反问订单号之后用户只回一串数字，分类器看不到上一轮就判不出这是订单号。
"""

from langchain_core.messages import AIMessage, HumanMessage

from app import intent
from app.schemas import ChatMessage


class FakeModel:
    """假的分类模型：记下收到消息，返回预设结果。"""

    def __init__(self, kind="logistics"):
        self.kind = kind
        self.seen = None

    async def ainvoke(self, messages):
        self.seen = messages
        return intent.Intent(intent=self.kind)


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

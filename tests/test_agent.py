"""工具调用循环的测试。

模型和工具执行都用假的：测的是「循环编排对不对」，不是「模型会不会决定调工具」。
"""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app import agent
from app.schemas import ChatMessage


def reply(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


def call(name="query_order", args=None, id="call_1"):
    return {"name": name, "args": args or {"order_id": "A1001"}, "id": id}


class FakeModel:
    """按剧本回话，并记下每次收到的消息。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.seen = []

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        result = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return result


def setup(monkeypatch, replies, tool_result="订单号：A1001\n状态：已签收"):
    """假模型 + 假工具执行。返回 (model, executed)。"""
    model = FakeModel(replies)
    executed = []

    monkeypatch.setattr(agent, "get_tool_model", lambda tools: model)

    async def fake_execute(name, args, table):
        executed.append((name, args))
        return tool_result

    monkeypatch.setattr(agent.tools, "execute", fake_execute)
    return model, executed


# ---- 正常路径 ----

async def test_不调工具就直接回答(monkeypatch):
    """缺订单号时模型应该反问，而不是编一个去查。"""
    model, executed = setup(monkeypatch, [reply("请提供您的订单号")])
    result = await agent.run(None, "我的快递到哪了")

    assert result.answered is True
    assert result.answer == "请提供您的订单号"
    assert result.intent == "logistics"
    assert model.calls == 1
    assert executed == []


async def test_调一次工具后总结(monkeypatch):
    model, executed = setup(
        monkeypatch,
        [reply(tool_calls=[call()]), reply("您的耳机已签收。")],
    )
    result = await agent.run(None, "A1001 的快递到哪了")

    assert result.answered is True
    assert result.answer == "您的耳机已签收。"
    assert model.calls == 2
    assert executed == [("query_order", {"order_id": "A1001"})]

    # 第二轮发出去的消息里必须带着工具结果，模型才有东西可总结
    tool_msgs = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "call_1"
    assert "已签收" in tool_msgs[0].content


async def test_工具失败不中断循环(monkeypatch):
    model, _ = setup(
        monkeypatch,
        [reply(tool_calls=[call()]), reply("没查到 A1001 这个订单，请核对一下订单号。")],
        tool_result="错误：订单 A1001 不存在。请让用户核对订单号后重试。",
    )
    result = await agent.run(None, "A1001 的快递到哪了")

    assert result.answered is True
    assert "没查到" in result.answer
    assert model.calls == 2


# ---- 边界 ----

async def test_超过轮数就转人工(monkeypatch):
    """模型每轮都要调工具、永远不收尾，必须被卡住。"""
    model, executed = setup(monkeypatch, [reply(tool_calls=[call()])])
    result = await agent.run(None, "A1001")

    assert result.answered is False
    assert "人工客服" in result.reason
    assert model.calls == agent.MAX_ROUNDS, "轮数必须卡死，不能一直调下去"
    assert len(executed) == agent.MAX_ROUNDS


async def test_一轮最多执行两个工具(monkeypatch):
    calls = [call(id=f"call_{i}") for i in range(1, 4)]
    model, executed = setup(monkeypatch, [reply(tool_calls=calls), reply("好的。")])
    result = await agent.run(None, "帮我查这三个订单")

    assert result.answered is True
    assert len(executed) == agent.MAX_TOOLS_PER_ROUND

    # 被丢弃的那个调用也必须各有一条 ToolMessage，
    # 少一条的话下一次模型调用直接报错
    tool_msgs = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 3
    assert {m.tool_call_id for m in tool_msgs} == {"call_1", "call_2", "call_3"}
    dropped = next(m for m in tool_msgs if m.tool_call_id == "call_3")
    assert "没执行" in dropped.content


async def test_模型返回空内容不给用户空回答(monkeypatch):
    model, _ = setup(monkeypatch, [reply("")])
    result = await agent.run(None, "A1001")

    assert result.answered is False
    assert result.reason


async def test_历史记录会进消息里(monkeypatch):
    """反问之后用户只回一个「A1001」，不带历史模型不知道这串数字是什么。"""
    model, _ = setup(monkeypatch, [reply("您的耳机已签收。")])
    history = [
        ChatMessage(role="user", content="我的快递到哪了"),
        ChatMessage(role="assistant", content="请提供您的订单号"),
    ]
    await agent.run(None, "A1001", history)

    first = model.seen[0]
    assert [m.content for m in first if isinstance(m, HumanMessage)] == [
        "我的快递到哪了",
        "A1001",
    ]
    assert [m.content for m in first if isinstance(m, AIMessage)] == [
        "请提供您的订单号"
    ]


# ---- 回答格式 ----

async def test_每轮最后都带格式提醒(monkeypatch):
    """长对话里 system prompt 会被历史挤出注意力范围，提醒必须每轮贴在最后。

    提醒不并进 messages——并进去会越攒越多，每轮都多烧一份 token。
    """
    model, _ = setup(
        monkeypatch,
        [reply(tool_calls=[call()]), reply("您的耳机已签收。")],
    )
    await agent.run(None, "A1001 的快递到哪了")

    assert len(model.seen) == 2
    for messages in model.seen:
        last = messages[-1]
        assert isinstance(last, SystemMessage)
        assert last.content == agent.FORMAT_REMINDER

    # 提醒只在发出去的那份里，messages 本身不能被污染
    assert not any(isinstance(m, SystemMessage) and m.content == agent.FORMAT_REMINDER
                   for m in model.seen[1][:-1])


def test_两个提示词共用同一份格式规范():
    """格式规则只写一份。写两遍的话，改了一边忘了另一边，迟早走样。"""
    from app.llm import ANSWER_FORMAT, SYSTEM_PROMPT

    assert ANSWER_FORMAT in SYSTEM_PROMPT
    assert ANSWER_FORMAT in agent.AGENT_PROMPT


# ---- 归属 ----

async def test_当前用户传进工具表(monkeypatch):
    """工具查订单要按归属过滤，「谁在问」由接口层给，模型碰不到。"""
    seen = {}
    real_build = agent.tools.build_tools

    def spy(db, user_id=""):
        seen["user_id"] = user_id
        return real_build(db, user_id)

    monkeypatch.setattr(agent.tools, "build_tools", spy)
    setup(monkeypatch, [reply("好的。")])

    await agent.run(None, "A1001", None, "u1002")

    assert seen["user_id"] == "u1002"

"""结构化输出兜底的测试。

这块逻辑值得单独立一个文件测，因为它防的不是「业务答错了」，
而是「接口整个崩成 502」——那属于服务可用性，规则要卡死：

- 模型给的格式不能用 → 重试，重试完还不行返回 None，让调用方降级
- 服务本身坏了（网络、没配 key）→ 必须往外抛，绝不能返回 None
"""

import pytest
from pydantic import BaseModel, ValidationError

from app import llm


class Draft(BaseModel):
    answer: str
    cited: list[str]


def _真实校验错误():
    """造一个真的 ValidationError：该给数组的字段给了 null。

    自己 new 一个 ValidationError 的构造签名很麻烦，而且跟 LangChain
    实际抛的那个不是一回事，所以走 model_validate 让它自己抛。
    """
    try:
        Draft.model_validate({"answer": "可以退", "cited": None})
    except ValidationError as exc:
        return exc
    raise AssertionError("上面没抛 ValidationError，这个测试的前提就不成立")


class ScriptModel:
    """按脚本依次返回结果；元素是异常实例就抛出去。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        item = self.script[min(self.calls - 1, len(self.script) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item


async def test_正常返回就用不多调一次():
    model = ScriptModel([Draft(answer="可以退", cited=["七天"])])
    result = await llm.call_structured(model, [], what="回答模型")

    assert result.cited == ["七天"]
    assert model.calls == 1, "一次成功就不该重试，白烧一次 token"


async def test_返回None会重试():
    good = Draft(answer="可以退", cited=["七天"])
    model = ScriptModel([None, good])

    assert await llm.call_structured(model, [], what="回答模型") is good
    assert model.calls == 2


async def test_字段类型不对会重试():
    """模型吐了函数、但 cited 给了 null → LangChain 抛 ValidationError。

    这条以前没人挡：异常一路冒到接口层变成 502。
    """
    good = Draft(answer="可以退", cited=["七天"])
    model = ScriptModel([_真实校验错误(), good])

    assert await llm.call_structured(model, [], what="回答模型") is good
    assert model.calls == 2


async def test_重试耗尽返回None不抛异常():
    model = ScriptModel([None])
    assert await llm.call_structured(model, [], what="回答模型") is None
    assert model.calls == 2

    model = ScriptModel([_真实校验错误()])
    assert await llm.call_structured(model, [], what="回答模型") is None
    assert model.calls == 2


async def test_可以指定重试次数():
    model = ScriptModel([None])
    assert await llm.call_structured(model, [], what="重排", attempts=1) is None
    assert model.calls == 1, "attempts=1 就是只试一次，别再偷偷补一轮"


async def test_网络错误必须往外抛():
    """吞成 None 就是把「服务坏了」伪装成「这个问题我答不了」。

    用户看到「答不了」会换个问法再试，怎么试都是错，还不如直接报错让他知道
    是服务问题（或转人工）。
    """
    model = ScriptModel([RuntimeError("连接超时")])

    with pytest.raises(RuntimeError):
        await llm.call_structured(model, [], what="回答模型")
    assert model.calls == 1, "传输错误不在这里重试，ChatDeepSeek 自己已经重试过"


async def test_没配key要往外抛():
    model = ScriptModel([llm.LLMNotConfigured("没配 key")])

    with pytest.raises(llm.LLMNotConfigured):
        await llm.call_structured(model, [], what="意图分类")


async def test_降级动作由调用方决定三处各不相同(caplog):
    """回答模型→拒答、重排→BM25 顺序、意图→knowledge，所以兜底只返回 None。

    断言的是「日志里能看出是哪一处出的问题」——都收在一处以后，
    没有 what 参数的话三条链路混在一起，看日志分不清是谁在抖。
    """
    import logging

    caplog.set_level(logging.WARNING)
    await llm.call_structured(ScriptModel([None]), [], what="重排")
    await llm.call_structured(ScriptModel([_真实校验错误()]), [], what="意图分类")

    text = caplog.text
    assert "重排 没吐那个函数" in text
    assert "意图分类" in text and "字段不合法" in text

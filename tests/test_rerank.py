"""重排的测试：编号校验 + 挂了退回 BM25。

模型吐出来的编号什么都可能：越界、重复、0、负数。
这些不能让程序崩，也不能让错误的块混进资料。
"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app import rerank
from app.llm import LLMNotConfigured

CHUNKS = [
    SimpleNamespace(id=i, doc_name="售后政策.md", section=f"章节{i}", content=f"内容{i}")
    for i in range(1, 5)
]
CANDIDATES = [(c, 5.0 - i) for i, c in enumerate(CHUNKS)]


class FakeModel:
    def __init__(self, result):
        self.result = result

    async def ainvoke(self, messages):
        return self.result


def _patch(monkeypatch, result):
    monkeypatch.setattr(rerank, "get_structured_model", lambda schema: FakeModel(result))


async def test_按模型给的顺序返回(monkeypatch):
    _patch(monkeypatch, rerank.RerankResult(relevant=[3, 1]))
    hits = await rerank.rerank("问题", CANDIDATES, top_n=3)
    assert [c.section for c, _ in hits] == ["章节3", "章节1"]


async def test_越界编号被丢掉(monkeypatch):
    """模型吐出 99 和 0，只认范围内的。"""
    _patch(monkeypatch, rerank.RerankResult(relevant=[99, 0, 2, -1]))
    hits = await rerank.rerank("问题", CANDIDATES, top_n=3)
    assert [c.section for c, _ in hits] == ["章节2"]


async def test_重复编号只算一次(monkeypatch):
    _patch(monkeypatch, rerank.RerankResult(relevant=[2, 2, 2, 1]))
    hits = await rerank.rerank("问题", CANDIDATES, top_n=3)
    assert [c.section for c, _ in hits] == ["章节2", "章节1"]


async def test_超过top_n只取前几个(monkeypatch):
    _patch(monkeypatch, rerank.RerankResult(relevant=[1, 2, 3, 4]))
    hits = await rerank.rerank("问题", CANDIDATES, top_n=2)
    assert [c.section for c, _ in hits] == ["章节1", "章节2"]


async def test_都不相关返回空(monkeypatch):
    _patch(monkeypatch, rerank.RerankResult(relevant=[]))
    assert await rerank.rerank("今天天气怎么样", CANDIDATES, top_n=3) == []


async def test_没有候选就不调模型(monkeypatch):
    def boom(schema):
        raise AssertionError("候选为空时不该调模型")

    monkeypatch.setattr(rerank, "get_structured_model", boom)
    assert await rerank.rerank("问题", [], top_n=3) == []


async def test_模型挂了退回BM25顺序(monkeypatch):
    """重排是锦上添花，挂了不能连累整个服务。"""

    class BrokenModel:
        async def ainvoke(self, messages):
            raise RuntimeError("重排炸了")

    monkeypatch.setattr(rerank, "get_structured_model", lambda schema: BrokenModel())
    hits = await rerank.rerank("问题", CANDIDATES, top_n=2)
    assert [c.section for c, _ in hits] == ["章节1", "章节2"]


async def test_模型没返回结果也退回BM25顺序(monkeypatch):
    """模型没吐那个函数时 LangChain 返回 None，不抛异常。

    不判空的话 for 循环取 result.relevant 直接 AttributeError，
    把「重排挂了」升级成整个接口 502。
    """
    _patch(monkeypatch, None)
    hits = await rerank.rerank("问题", CANDIDATES, top_n=2)
    assert [c.section for c, _ in hits] == ["章节1", "章节2"]


async def test_字段类型不对也退回BM25顺序(monkeypatch):
    """吐了函数但 relevant 给了 null → ValidationError，以前会冒成 502。"""

    class BadModel:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, messages):
            self.calls += 1
            try:
                rerank.RerankResult.model_validate({"relevant": None})
            except ValidationError as exc:
                raise exc

    model = BadModel()
    monkeypatch.setattr(rerank, "get_structured_model", lambda schema: model)
    hits = await rerank.rerank("问题", CANDIDATES, top_n=2)

    assert [c.section for c, _ in hits] == ["章节1", "章节2"]
    assert model.calls == 2, "重试一次仍不合法才退回 BM25"


async def test_没配key要往外抛(monkeypatch):
    """没 key 是「服务没准备好」，不能被兜底吞掉变成「凑合答一下」。"""

    def boom(schema):
        raise LLMNotConfigured("没配 key")

    monkeypatch.setattr(rerank, "get_structured_model", boom)
    with pytest.raises(LLMNotConfigured):
        await rerank.rerank("问题", CANDIDATES, top_n=3)

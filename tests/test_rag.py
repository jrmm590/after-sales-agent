"""RAG 的测试：意图分流 + 重排 + 三道「拒答」关。

这里不连数据库、也不调真模型：
- 意图分类用假的（monkeypatch 掉 intent.classify）
- 检索结果用假的（monkeypatch 掉 retrieval.search）
- 重排结果用假的（monkeypatch 掉 rerank.rerank）
- 模型输出用假的（monkeypatch 掉 rag.get_structured_model）

测的是「编排逻辑对不对」，不是「模型聪不聪明」。
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import agent, intent, rag, rerank, retrieval
from app.db import get_db
from app.llm import LLMNotConfigured
from app.main import app
from app.schemas import ChatMessage, ChatOut

CHUNK_A = SimpleNamespace(
    id=1, doc_name="售后政策.md", section="七天无理由退货",
    content="自签收次日起 7 个自然日内可以退货。",
)
CHUNK_B = SimpleNamespace(
    id=2, doc_name="售后政策.md", section="运费承担",
    content="七天无理由退货的运费由用户承担。",
)


class FakeModel:
    """假模型：记录被调用了几次，并返回预先写好的结果。"""

    def __init__(self, draft):
        self.draft = draft
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        return self.draft


@pytest.fixture
def stub(monkeypatch):
    """搭一个假环境：意图、检索结果、重排结果、模型输出都由测试指定。

    reranked 不传就等于「重排原样返回检索结果」，这样大部分测试不用关心重排。
    """

    def _setup(hits, draft, kind="knowledge", reranked=None):
        state = {"searched": 0, "reranked": 0}

        async def fake_search(db, question, top_k=3, drop_zero=True):
            state["searched"] += 1
            return hits

        async def fake_rerank(question, candidates, top_n=3):
            state["reranked"] += 1
            return hits if reranked is None else reranked

        async def fake_classify(question, history=None):
            return kind

        monkeypatch.setattr(retrieval, "search", fake_search)
        monkeypatch.setattr(rerank, "rerank", fake_rerank)
        monkeypatch.setattr(intent, "classify", fake_classify)
        model = FakeModel(draft)
        monkeypatch.setattr(rag, "get_structured_model", lambda schema: model)
        return model, state

    return _setup


# ---- 意图分流 ----

async def test_闲聊不检索也不调模型(stub):
    """这是加意图识别的全部意义：闲聊不该花资料的钱。"""
    model, state = stub([], rag.AnswerDraft(answer="", cited_sections=[], sufficient=True), kind="chitchat")
    result = await rag.answer(None, "你好")

    assert result.intent == "chitchat"
    assert result.answered is True
    assert result.answer == intent.REPLIES["chitchat"]
    assert result.hits == []
    assert state["searched"] == 0, "闲聊不该去查知识库"
    assert model.calls == 0, "闲聊不该调生成模型"


async def test_订单物流类交给工具循环(stub, monkeypatch):
    """物流类不再回固定话术，交给工具调用循环，但依然不该去查知识库。"""
    model, state = stub(
        [], rag.AnswerDraft(answer="", cited_sections=[], sufficient=True), kind="logistics"
    )
    seen = {}

    async def fake_run(db, question, history=None):
        seen["question"] = question
        seen["history"] = history
        return ChatOut(
            question=question, intent="logistics", answered=True, answer="查到了"
        )

    monkeypatch.setattr(agent, "run", fake_run)

    result = await rag.answer(None, "我的快递到哪了")

    assert result.intent == "logistics"
    assert result.answer == "查到了"
    assert seen["question"] == "我的快递到哪了"
    assert state["searched"] == 0, "物流类走工具，不该查知识库"
    assert model.calls == 0, "物流类不该调知识问答模型"


async def test_历史记录会传给工具循环(stub, monkeypatch):
    """模型反问订单号之后，用户只回一个「A1001」，不带历史模型不知道这是什么。"""
    stub([], rag.AnswerDraft(answer="", cited_sections=[], sufficient=True), kind="logistics")
    seen = {}

    async def fake_run(db, question, history=None):
        seen["history"] = history
        return ChatOut(question=question, intent="logistics", answered=True, answer="查到了")

    monkeypatch.setattr(agent, "run", fake_run)

    history = [
        ChatMessage(role="user", content="我的快递到哪了"),
        ChatMessage(role="assistant", content="请提供您的订单号"),
    ]
    await rag.answer(None, "A1001", history=history)

    assert [m.content for m in seen["history"]] == ["我的快递到哪了", "请提供您的订单号"]


async def test_意图分类也看得到历史(monkeypatch):
    """反问之后用户只回一串「1001」，分类器看不到上一轮就判不出这是订单号。"""
    seen = {}

    async def fake_classify(question, history=None):
        seen["history"] = history
        return "logistics"

    async def fake_run(db, question, history=None):
        return ChatOut(question=question, intent="logistics", answered=True, answer="查到了")

    monkeypatch.setattr(intent, "classify", fake_classify)
    monkeypatch.setattr(agent, "run", fake_run)

    history = [
        ChatMessage(role="user", content="我的快递到哪了"),
        ChatMessage(role="assistant", content="请提供您的订单号"),
    ]
    await rag.answer(None, "1001", history=history)

    assert [m.content for m in seen["history"]] == ["我的快递到哪了", "请提供您的订单号"]


async def test_专业知识才走检索(stub):
    _, state = stub(
        [(CHUNK_A, 3.88)],
        rag.AnswerDraft(answer="可以退。【七天无理由退货】", cited_sections=["七天无理由退货"], sufficient=True),
    )
    result = await rag.answer(None, "耳机买了五天能退吗")

    assert result.intent == "knowledge"
    assert state["searched"] == 1


# ---- 三道拒答关 ----

async def test_检索不到就不调模型(stub):
    model, _ = stub([], rag.AnswerDraft(answer="瞎编的", cited_sections=[], sufficient=True))
    result = await rag.answer(None, "今天天气怎么样")

    assert result.answered is False
    assert result.hits == []
    assert model.calls == 0, "没资料还去调模型，就是给模型机会编"


async def test_模型说资料不够就拒答(stub):
    stub([(CHUNK_A, 3.88)], rag.AnswerDraft(answer="", cited_sections=[], sufficient=False))
    result = await rag.answer(None, "耳机买了五天能退吗")

    assert result.answered is False
    assert result.reason
    assert result.hits, "拒答也要把检索到的资料带出来，方便排查"


async def test_引用了资料里没有的章节就拒答(stub):
    """模型编了一个「七天包退」章节，这种回答不能放出去。"""
    stub(
        [(CHUNK_A, 3.88)],
        rag.AnswerDraft(answer="可以退。【七天包退】", cited_sections=["七天包退"], sufficient=True),
    )
    result = await rag.answer(None, "能退吗")

    assert result.answered is False


async def test_正常回答带引用(stub):
    stub(
        [(CHUNK_A, 3.88), (CHUNK_B, 2.83)],
        rag.AnswerDraft(
            answer="签收次日起 7 天内可以退。【七天无理由退货】运费自己出。【运费承担】",
            cited_sections=["七天无理由退货", "运费承担"],
            sufficient=True,
        ),
    )
    result = await rag.answer(None, "耳机买了五天想退")

    assert result.answered is True
    assert "7 天内" in result.answer
    assert [c.section for c in result.citations] == ["七天无理由退货", "运费承担"]


async def test_真假引用混着来只留真的(stub):
    stub(
        [(CHUNK_A, 3.88)],
        rag.AnswerDraft(
            answer="可以退。【七天无理由退货】",
            cited_sections=["七天无理由退货", "七天包退"],
            sufficient=True,
        ),
    )
    result = await rag.answer(None, "能退吗")

    assert result.answered is True
    assert [c.section for c in result.citations] == ["七天无理由退货"]


# ---- 重排 ----

async def test_重排后没有相关资料就拒答(stub):
    """第一关：重排说一块都不相关，回答模型就不该被调用。"""
    model, state = stub(
        [(CHUNK_A, 3.88), (CHUNK_B, 2.83)],
        rag.AnswerDraft(answer="瞎编的", cited_sections=["七天无理由退货"], sufficient=True),
        reranked=[],
    )
    result = await rag.answer(None, "今天天气怎么样")

    assert result.answered is False
    assert state["reranked"] == 1, "候选有资料，重排该被调用"
    assert model.calls == 0, "重排都说不相关了，还调回答模型就是给模型机会编"


async def test_引用校验只认重排选中的块(stub):
    """候选里有《运费承担》，但重排没选它。模型引用它就算没依据。"""
    model, _ = stub(
        [(CHUNK_A, 3.88), (CHUNK_B, 2.83)],
        rag.AnswerDraft(
            answer="运费自己出。【运费承担】",
            cited_sections=["运费承担"],
            sufficient=True,
        ),
        reranked=[(CHUNK_A, 3.88)],
    )
    result = await rag.answer(None, "耳机买了五天能退吗")

    assert result.answered is False
    assert [h.section for h in result.hits] == ["七天无理由退货"], "喂给模型的只有重排选中的"
    assert model.calls == 1


async def test_重排顺序就是喂给模型的顺序(stub):
    """BM25 把《运费承担》排前面，重排把《七天无理由退货》排前面，以重排为准。"""
    _, _ = stub(
        [(CHUNK_B, 5.00), (CHUNK_A, 0.30)],
        rag.AnswerDraft(
            answer="可以退。【七天无理由退货】",
            cited_sections=["七天无理由退货"],
            sufficient=True,
        ),
        reranked=[(CHUNK_A, 0.30), (CHUNK_B, 5.00)],
    )
    result = await rag.answer(None, "耳机买了五天能退吗")

    assert result.answered is True
    assert [h.section for h in result.hits] == ["七天无理由退货", "运费承担"]


# ---- 分类器挂了的兜底 ----

async def test_分类器挂了按专业知识处理(monkeypatch):
    """宁可多查一次资料，也不能把用户的问题当闲聊放过去。"""

    class BrokenModel:
        async def ainvoke(self, messages):
            raise RuntimeError("分类器炸了")

    async def fake_search(db, question, top_k=3, drop_zero=True):
        return [(CHUNK_A, 3.88)]

    async def fake_rerank(question, candidates, top_n=3):
        return candidates

    monkeypatch.setattr(intent, "get_structured_model", lambda schema: BrokenModel())
    monkeypatch.setattr(retrieval, "search", fake_search)
    monkeypatch.setattr(rerank, "rerank", fake_rerank)
    monkeypatch.setattr(
        rag,
        "get_structured_model",
        lambda schema: FakeModel(
            rag.AnswerDraft(answer="可以退。【七天无理由退货】", cited_sections=["七天无理由退货"], sufficient=True)
        ),
    )

    result = await rag.answer(None, "能退吗")
    assert result.intent == "knowledge"
    assert result.answered is True


def test_没配key时接口返回503(monkeypatch):
    """没配 key 是「服务没准备好」，不是「这个问题答不了」，所以走 503 不走拒答。"""

    def boom(schema):
        raise LLMNotConfigured("没配 key")

    monkeypatch.setattr(intent, "get_structured_model", boom)

    app.dependency_overrides[get_db] = lambda: None
    try:
        response = TestClient(app).post("/api/chat", json={"question": "能退吗"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert "key" in response.json()["detail"]

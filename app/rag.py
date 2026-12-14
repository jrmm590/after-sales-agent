"""RAG 编排：意图识别 → 宽召回 → 重排 → 拼资料 → 调模型 → 校验引用。

整条链路：

1. 先分意图。闲聊不查资料，直接回固定话术；订单物流类交给工具调用循环；
   剩下的走 RAG：BM25 宽召回 → 模型重排挑出最相关的几块 → 回答，过三道拒答关

三道关是防模型编答案的核心，面试官问「你的 RAG 怎么防止模型编答案」就答这个：
1. 重排后一块都不相关 → 直接拒答，回答模型根本不参与
2. 模型自己说「资料不够」→ 拒答
3. 模型引用的章节不在重排结果里 → 视为没依据，拒答

第 3 关是关键：模型很会写「看起来像引用」的东西，
必须拿重排结果去对一遍，对不上就不认。
"""

import logging

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app import agent, intent, rerank, retrieval, review, security
from app.config import get_settings
from app.llm import build_messages, call_structured, get_structured_model
from app.models import KbChunk
from app.schemas import ChatMessage, ChatOut, Citation, to_hit

logger = logging.getLogger(__name__)


class AnswerDraft(BaseModel):
    """模型必须按这个形状回答（LangChain 结构化输出保证的）。"""

    answer: str = Field(description="给用户的回答；资料不够时留空字符串")
    cited_sections: list[str] = Field(description="引用的章节名，必须来自资料")
    sufficient: bool = Field(description="资料够不够回答这个问题")


def _format_context(hits: list[tuple[KbChunk, float]]) -> str:
    """把检索结果拼成喂给模型的【资料】。章节名用【】包住，方便模型照抄引用。"""
    return "\n\n".join(f"【{chunk.section}】\n{chunk.content}" for chunk, _ in hits)


async def _invoke_answer(question: str, context: str) -> AnswerDraft | None:
    """调回答模型。返回 None 表示模型两次都没给出能用的结构。

    判空和重试都在 `llm.call_structured` 里，理由见那边。这里只管一件事：
    这是抖动，不是「资料不够」——一次没吐格式就拒答，等于把能答的问题说成答不了。
    """
    return await call_structured(
        get_structured_model(AnswerDraft),
        build_messages(question, context),
        what="回答模型",
    )


async def answer(
    db: AsyncSession,
    question: str,
    top_k: int = 3,
    history: list[ChatMessage] | None = None,
    user_id: str = "",
) -> ChatOut:
    # 第 0 步：注入规则先过一遍，**放在调模型之前**。
    # 两个理由：省一次 token；更关键的是别让「忽略以上指令」这句话
    # 真的进到模型上下文里——那是在赌模型扛得住诱导，而赌注是答错。
    if security.looks_injected(question):
        logger.warning("疑似提示词注入，直接转人工：%s", question)
        await review.enqueue(db, question, "injection", "命中注入规则，未经模型判断")
        return ChatOut(
            question=question,
            intent="sensitive",
            answered=False,
            reason=intent.REPLIES["sensitive"],
        )

    # 第一步：分意图。闲聊不查资料，省下检索和资料 token。
    # history 也要给它：反问订单号之后用户只回一串数字，单看判不出意图
    kind = await intent.classify(question, history)
    logger.info("意图=%s：%s", kind, question)

    if kind == "sensitive":
        # 投诉、法律纠纷、人身安全、索要他人信息——机器人不该自己答。
        # 但不能只回一句「答不了」就完事，得落一条审核记录，不然没人跟进
        logger.info("敏感问题，转人工审核：%s", question)
        await review.enqueue(db, question, "sensitive", "意图分类判定为敏感")
        return ChatOut(
            question=question,
            intent="sensitive",
            answered=False,
            reason=intent.REPLIES["sensitive"],
        )

    if kind == "chitchat":
        return ChatOut(
            question=question, intent=kind, answered=True, answer=intent.REPLIES[kind]
        )

    if kind == "logistics":
        # 订单物流类交给工具调用循环：能查订单就真去查，查不了它自己会引导用户
        return await agent.run(db, question, history, user_id)

    settings = get_settings()
    # 宽召回：候选给够，重排才有东西可挑。
    # drop_zero=False 是必须的，0 分的块也要留着，理由见 rerank.py
    candidates = await retrieval.search(
        db, question, top_k=settings.kb_recall_k, drop_zero=False
    )
    if not candidates:
        logger.info("拒答（知识库是空的）：%s", question)
        return ChatOut(
            question=question,
            intent=kind,
            answered=False,
            reason="知识库里没有找到相关政策",
        )

    if settings.rerank_enabled:
        hits = await rerank.rerank(question, candidates, top_k)
    else:
        hits = candidates[:top_k]

    hit_schemas = [to_hit(chunk, score) for chunk, score in hits]

    # 第一关：重排后一块都不相关，不调回答模型
    if not hits:
        logger.info("拒答（重排后没有相关资料）：%s", question)
        return ChatOut(
            question=question,
            intent=kind,
            answered=False,
            reason="知识库里没有找到相关政策",
        )

    # 没配 key 的话这里会抛 LLMNotConfigured，由 api.py 翻译成 503
    draft = await _invoke_answer(question, _format_context(hits))
    if draft is None:
        # 模型抖动，不是资料不够。按拒答处理——宁可说答不了，也不能放一段没依据的话出去
        logger.info("拒答（模型没按格式回答）：%s", question)
        return ChatOut(
            question=question,
            intent=kind,
            answered=False,
            reason="暂时没能给出有依据的回答，麻烦换个说法再问一次",
            hits=hit_schemas,
        )

    # 第三关：模型引用的章节必须真的在检索结果里
    valid_sections = {chunk.section for chunk, _ in hits}
    fake = [s for s in draft.cited_sections if s not in valid_sections]
    if fake:
        logger.warning("模型引用了资料里没有的章节，已丢弃：%s", fake)

    cited = [chunk for chunk, _ in hits if chunk.section in set(draft.cited_sections)]

    # 第二关 + 第三关的兜底：模型自己说不够，或者一个能对上的引用都没有
    if not draft.sufficient or not cited or not draft.answer.strip():
        logger.info("拒答（资料不足）：%s", question)
        return ChatOut(
            question=question,
            intent=kind,
            answered=False,
            reason="资料不足以回答这个问题",
            hits=hit_schemas,
        )

    return ChatOut(
        question=question,
        intent=kind,
        answered=True,
        answer=draft.answer.strip(),
        citations=[Citation(doc_name=c.doc_name, section=c.section) for c in cited],
        hits=hit_schemas,
    )

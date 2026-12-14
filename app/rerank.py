"""重排：让模型从候选资料里挑出真正相关的几块，并按相关性排序。

为什么需要重排：
BM25 只认字面。「客服几点下班」里只有「客服」这个词在资料里出现过，
而「客服」在 10 块里出现了 5 块，稀有度被摊成 0，所以《客服工作时间》这块得分是 0，
压根没进候选。重排让模型读一遍候选，判断哪块真的能回答问题——它认意思，不认字面。

所以分工是：BM25 负责宽召回（宁可多给），重排负责精筛选（挑最相关的）。
调用重排时必须把 retrieval 的 drop_zero 关掉，否则重排没米下锅。

代价是多一次模型调用：10 块候选约 1300 字，延迟多 1~2 秒。
知识库小的时候这笔钱花得值，候选多到几千条时就得换专门的 reranker 模型了。
"""

import logging

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.llm import LLMNotConfigured, call_structured, get_structured_model
from app.models import KbChunk

logger = logging.getLogger(__name__)

RERANK_PROMPT = """你是电商售后资料的相关性判断器。

给你一个用户问题和若干段候选资料（每段带编号）。判断哪些资料真的能回答这个问题，
按相关性从高到低输出编号。

判断标准：
1. 认意思，不认字面。用户问「客服几点下班」，资料写「在线客服服务时间为每日 8:00 至 23:00」，算相关。
2. 只选真正能回答问题的。用户问退货运费，就不要选退款到账时间。
3. 一条都不相关就返回空列表，不要硬凑。

最多选 {top_n} 条。"""


class RerankResult(BaseModel):
    """模型必须按这个形状输出。"""

    relevant: list[int] = Field(
        description="相关资料的编号，按相关性从高到低；都不相关就返回空列表"
    )


def build_messages(
    question: str, candidates: list[tuple[KbChunk, float]], top_n: int
) -> list[BaseMessage]:
    """把「候选资料 + 问题」拼成一次重排调用要发的消息。编号从 1 开始。"""
    numbered = "\n\n".join(
        f"[{i}] 《{chunk.section}》\n{chunk.content}"
        for i, (chunk, _score) in enumerate(candidates, start=1)
    )
    return [
        SystemMessage(RERANK_PROMPT.format(top_n=top_n)),
        HumanMessage(f"【用户问题】\n{question}\n\n【候选资料】\n{numbered}"),
    ]


async def rerank(
    question: str,
    candidates: list[tuple[KbChunk, float]],
    top_n: int = 3,
) -> list[tuple[KbChunk, float]]:
    """返回最相关的 top_n 块，按相关性排序。都不相关就返回空列表。

    返回的块保留原来的 BM25 分数：顺序是重排定的，分数是检索给的，
    两者对不上正好说明重排在纠正 BM25。
    """
    if not candidates:
        return []

    try:
        result: RerankResult = await call_structured(
            get_structured_model(RerankResult),
            build_messages(question, candidates, top_n),
            what="重排",
        )
    except LLMNotConfigured:
        raise
    except Exception:
        # 重排是锦上添花，不是必需。挂了退回 BM25 顺序，总比整个服务不可用强
        logger.exception("重排失败，退回 BM25 顺序：%s", question)
        return list(candidates[:top_n])

    # 模型两次都没给出能用的结构（没吐函数 / 字段类型不对），call_structured 返回 None。
    # 不判空下面 for 循环直接 AttributeError，把「重排没用好」升级成整个接口 502。
    if result is None:
        logger.warning("重排没返回结果，退回 BM25 顺序：%s", question)
        return list(candidates[:top_n])

    picked: list[tuple[KbChunk, float]] = []
    seen: set[int] = set()
    for number in result.relevant:
        # 模型可能吐出越界编号、重复编号、甚至 0，都得挡住
        if 1 <= number <= len(candidates) and number not in seen:
            seen.add(number)
            picked.append(candidates[number - 1])
        if len(picked) >= top_n:
            break
    return picked

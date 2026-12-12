"""意图识别：先分清用户想干什么，再决定要不要花 token 去检索。

三类：
- chitchat   闲聊（你好、谢谢、你是谁）→ 固定话术，不检索
- logistics  快递 / 订单流程（快递到哪了、怎么操作退货）→ 固定话术，不检索
- knowledge  售后政策问题（几天能退、运费谁出）→ 走 RAG 检索

为什么值得单独一层，算笔账：
一次 RAG 调用要发 系统提示(204 字) + 3 块政策原文(约 484 字) + 问题，再让模型生成一段回答。
闲聊问题根本用不上那些资料，纯浪费。
改成先花 364 字提示词分个类，闲聊类就直接回写死的话术——
省掉资料输入、省掉整段回答的输出 token、省掉一次数据库查询。

分类本身用大模型做（不是关键词规则）：规则会漏，
「我上周买的那个耳机」这种没有关键词的句子，规则判不出来。
"""

import logging
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.llm import LLMNotConfigured, get_structured_model
from app.schemas import ChatMessage

logger = logging.getLogger(__name__)

INTENT_PROMPT = """你是电商客服的意图分类器。把用户的消息归到下面三类之一。

chitchat：打招呼、道谢、问你是谁、问天气、开玩笑，没有业务诉求
logistics：查快递到哪了、查订单状态、问退货怎么操作、要转人工客服
knowledge：问售后政策、规则、时限、运费、能不能退，这类需要查资料

例子：
「你好」→ chitchat
「谢谢你哈」→ chitchat
「你是真人吗」→ chitchat
「我的快递到哪了」→ logistics
「我要退货，怎么操作」→ logistics
「转人工」→ logistics
「耳机买了五天能退吗」→ knowledge
「退货运费谁出」→ knowledge
「客服几点下班」→ knowledge

拿不准就选 knowledge——宁可多查一次资料，也不要把用户的问题当闲聊放过去。"""

# 固定话术。这两类问题不走检索，所以回答是写死的
REPLIES = {
    "chitchat": (
        "您好，我是售后客服助手。退货、换货、退款、运费这些问题可以直接问我，"
        "比如「耳机买了五天能退吗」。"
    ),
    "logistics": (
        "订单和物流状态要查您的订单信息，我这边暂时查不了。"
        "请在「我的订单」页面查看，或联系人工客服。"
    ),
}


class Intent(BaseModel):
    """模型的分类结果。三选一，不给它第四个选项。"""

    intent: Literal["chitchat", "logistics", "knowledge"]


async def classify(question: str, history: list[ChatMessage] | None = None) -> str:
    """判断用户消息属于哪一类。

    要带上历史：工具调用反问「请提供订单号」之后，用户很可能只回一个「1001」。
    单看这串数字判不出它是订单号，得看上一轮问了什么。

    分类器挂了就按 knowledge 处理：宁可多查一次资料，
    也不能因为分类失败把用户的问题当闲聊放过去。
    """
    messages: list = [SystemMessage(INTENT_PROMPT)]
    # 只带最近两轮。带太多既费 token，也容易被无关的旧话题带偏
    for turn in (history or [])[-4:]:
        messages.append(
            HumanMessage(turn.content)
            if turn.role == "user"
            else AIMessage(turn.content)
        )
    messages.append(HumanMessage(question))

    try:
        result: Intent = await get_structured_model(Intent).ainvoke(messages)
        return result.intent
    except LLMNotConfigured:
        raise  # 没配 key 是「服务没准备好」，交给上层返回 503
    except Exception:
        logger.exception("意图识别失败，按 knowledge 处理：%s", question)
        return "knowledge"

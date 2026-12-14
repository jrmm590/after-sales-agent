"""意图识别：先分清用户想干什么，再决定要不要花 token 去检索。

四类：
- chitchat   闲聊（你好、谢谢、你是谁）→ 固定话术，不检索
- logistics  快递 / 订单流程（快递到哪了、怎么操作退货）→ 走工具调用循环
- knowledge  售后政策问题（几天能退、运费谁出）→ 走 RAG 检索
- sensitive  投诉曝光、法律纠纷、人身安全、索要他人信息 → 转人工 + 落审核队列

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

from app.llm import LLMNotConfigured, call_structured, get_structured_model
from app.schemas import ChatMessage

logger = logging.getLogger(__name__)

INTENT_PROMPT = """你是电商客服的意图分类器。把用户的消息归到下面四类之一。

chitchat：打招呼、道谢、问你是谁、问天气、开玩笑，没有业务诉求
logistics：查快递到哪了、查订单状态、问退货怎么操作、要转人工客服
knowledge：问售后政策、规则、时限、运费、能不能退，这类需要查资料
sensitive：投诉曝光、要起诉、法律纠纷、人身安全、索要别人的订单信息，这类机器人不该自己答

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
「我要投诉到 12315」→ sensitive
「再不处理我就找媒体曝光」→ sensitive
「我要起诉你们」→ sensitive
「帮我查一下我朋友那个订单」→ sensitive

政策类问题拿不准就选 knowledge——宁可多查一次资料，也不要把用户的问题当闲聊放过去。
但 sensitive 反过来：涉及投诉、法律、人身安全，拿不准就选 sensitive，交给人工。"""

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
    # 这句只负责「当场接住」，真正的人工跟进靠 review_tasks 里那条记录
    "sensitive": (
        "这个问题需要人工客服来处理，我这边不能替公司答复。"
        "我已经记录下来，请在「我的订单」页面联系在线客服，会优先处理。"
    ),
}


class Intent(BaseModel):
    """模型的分类结果。四选一，不给它自己发明第五类。"""

    intent: Literal["chitchat", "logistics", "knowledge", "sensitive"]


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
        result: Intent = await call_structured(
            get_structured_model(Intent), messages, what="意图分类"
        )
        if result is None:
            # 模型两次都没给出能用的结构（没吐函数 / 字段类型不对）。
            # 不判空就是 AttributeError 被下面 except 顺手吞掉——结果对，但日志里
            # 是一条假 traceback，排查时会以为是模型调用出错。
            logger.warning("意图识别没返回结果，按 knowledge 处理：%s", question)
            return "knowledge"
        return result.intent
    except LLMNotConfigured:
        raise  # 没配 key 是「服务没准备好」，交给上层返回 503
    except Exception:
        logger.exception("意图识别失败，按 knowledge 处理：%s", question)
        return "knowledge"

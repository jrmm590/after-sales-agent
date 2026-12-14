"""工具调用循环：模型决定调工具 → 我们执行 → 结果喂回去 → 模型总结。

为什么是循环不是一次：模型可能要先查订单，再根据订单状态决定下一步说什么。
不卡轮数的话，模型可能反复调同一个工具、永远不收尾，所以上限 3 轮。

三层兜底，缺一层就会把「查不到订单」变成 500：
- 工具层  失败不抛异常，包成文字喂回模型 —— tools.py
- 循环层  超 3 轮还没结论，强制收尾转人工 —— 这个文件
- 接口层  模型本身调不通，返回 502 —— api.py
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app import tools
from app.llm import ANSWER_FORMAT, FORMAT_REMINDER, get_tool_model
from app.schemas import ChatMessage, ChatOut

logger = logging.getLogger(__name__)

# 最多几轮「决定 → 执行 → 回传」。
# 一笔订单查询 1 轮；查完订单再申请退款 2 轮；留 1 轮余量。
MAX_ROUNDS = 3

# 一轮里最多执行几个工具。多了会把单次请求的耗时拉长，也更容易出错。
MAX_TOOLS_PER_ROUND = 2

AGENT_PROMPT = """你是电商售后客服助手，可以调用工具查询订单和发起退款申请。

规则：
1. 用户问订单、快递、物流状态时，调用 query_order 工具，不要凭记忆编订单信息。
2. 用户没给订单号就反问「请提供您的订单号」，不要自己编一个订单号去查。
3. 用户要退款时调用 apply_refund。它只发起申请，不会真的退款——
   拿到结果后要告诉用户「申请已提交，请到订单页点击确认」，绝不能说「已经退款了」。
4. 工具返回以「错误：」开头的内容时，把原因用大白话告诉用户，不要把「错误」字样直接甩给用户。
5. 工具说不能退、查不到，就照实说，不要编。
6. 问题跟订单无关（比如问退货怎么操作），直接告诉他去「我的订单」页面操作，或联系人工客服。
7. 用中文，语气像真人客服，简短。

""" + ANSWER_FORMAT

FALLBACK = "订单查询没能在规定时间内完成，请联系人工客服帮您处理。"


async def run(
    db: AsyncSession,
    question: str,
    history: list[ChatMessage] | None = None,
    user_id: str = "",
) -> ChatOut:
    """跑一遍工具调用循环。

    history 是之前的对话。必须带：模型反问「请提供订单号」之后，
    用户只会回一个「A1001」，不带历史的话模型不知道这串数字是订单号。

    user_id 是当前登录用户，工具查订单、退款都按它过滤归属。
    """
    tool_table = tools.build_tools(db, user_id)
    model = get_tool_model(list(tool_table.values()))

    messages: list = [SystemMessage(AGENT_PROMPT)]
    for turn in history or []:
        messages.append(
            HumanMessage(turn.content)
            if turn.role == "user"
            else AIMessage(turn.content)
        )
    messages.append(HumanMessage(question))

    for round_no in range(1, MAX_ROUNDS + 1):
        # 格式提醒每轮都贴在最后一条消息后面，不并进 messages（否则会越攒越多）。
        # 长对话里它必须紧挨着最新的内容：system prompt 在最前面，
        # 早就被几千 token 的历史和工具结果挤出注意力范围了。
        reply = await model.ainvoke([*messages, SystemMessage(FORMAT_REMINDER)])
        messages.append(reply)

        if not reply.tool_calls:
            answer = (reply.content or "").strip()
            if answer:
                return ChatOut(
                    question=question,
                    intent="logistics",
                    answered=True,
                    answer=answer,
                )
            # 模型既没调工具也没说话，别给用户一个空回答
            logger.warning("模型返回空内容：%s", question)
            return ChatOut(
                question=question, intent="logistics", answered=False, reason=FALLBACK
            )

        calls = reply.tool_calls
        for call in calls[:MAX_TOOLS_PER_ROUND]:
            logger.info("第 %d 轮调工具 %s，参数 %s", round_no, call["name"], call["args"])
            result = await tools.execute(call["name"], call["args"], tool_table)
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

        # 超额被丢弃的调用也必须各回一条 ToolMessage：
        # 接口要求每个 tool_call 都要有对应结果，少一条下一次调用直接报错。
        for call in calls[MAX_TOOLS_PER_ROUND:]:
            logger.warning("第 %d 轮工具调用超额被丢弃：%s", round_no, call["name"])
            messages.append(
                ToolMessage(
                    content=(
                        f"错误：一次最多调用 {MAX_TOOLS_PER_ROUND} 个工具，"
                        "这次调用没执行，请分轮调用。"
                    ),
                    tool_call_id=call["id"],
                )
            )

    logger.warning("工具调用超过 %d 轮，强制收尾：%s", MAX_ROUNDS, question)
    return ChatOut(question=question, intent="logistics", answered=False, reason=FALLBACK)

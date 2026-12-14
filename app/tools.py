"""工具：模型能调用的函数。

工具调用的分工：
- 模型只负责「决定调哪个工具、传什么参数」，它碰不到数据库
- 这里负责真的去执行，并把结果变成一段模型能读懂的文字

三条铁律：

1. 工具失败不抛异常。错误要包成一段文字喂回模型，让它自己用人话跟用户解释。
   抛出去的话，用户看到的是「服务器开小差了」，而不是「没找到这个订单号」。
2. 参数校验不过就返回错误说明，别让模型瞎猜一个订单号去查。
3. 写操作不能自动重试。重试「申请退款」可能把它执行两遍，只读工具才允许重试。
"""

import logging

from langchain_core.tools import BaseTool, tool
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import refund
from app.models import Order

logger = logging.getLogger(__name__)

# 失败后允许自动重试一次的工具名。只有只读工具能进这里：
# 重试写工具可能造成重复退款，所以写工具永远只试一次。
# apply_refund 是写工具（它会建申请、改订单状态），所以不在里面。
RETRYABLE = {"query_order"}


def _format_order(order: Order) -> str:
    """把订单拼成一段文字。模型读文字比读 JSON 稳。"""
    lines = [
        f"订单号：{order.order_id}",
        f"商品：{order.product}",
        f"实付金额：{order.amount} 元",
        f"状态：{order.status}",
    ]
    if order.carrier and order.tracking_no:
        lines.append(f"物流：{order.carrier}，运单号 {order.tracking_no}")
    if order.logistics_note:
        lines.append(f"最新动态：{order.logistics_note}")
    if order.signed_at:
        lines.append(f"签收时间：{order.signed_at:%Y-%m-%d %H:%M}")
    return "\n".join(lines)


def build_tools(db: AsyncSession, user_id: str = "") -> dict[str, BaseTool]:
    """建一份工具表。

    db 通过闭包传进去，不出现在模型看到的参数里——模型只需要知道「要传订单号」，
    不需要知道「要传数据库连接」。

    user_id 同理：它是「谁在问」，由接口层从登录态里取，
    绝不能让模型自己编一个用户 ID 传进来。
    """

    @tool
    async def query_order(order_id: str) -> str:
        """查询订单的商品、状态、金额和物流信息。

        用户问「我的快递到哪了」「订单什么状态」「这单多少钱」时调用。
        order_id 是订单号，形如 A1001。用户没给订单号时不要调用，先反问。
        """
        order_id = order_id.strip().upper()
        if not order_id:
            return "错误：order_id 是空的，请先问用户要订单号"
        if not user_id:
            return "错误：用户未登录，查不了订单。请让用户先登录。"

        # 归属条件跟订单号写在一起：别人的订单查出来是「不存在」，
        # 不能说「这单不是你的」——那等于替别人确认了订单号是真的
        order = await db.scalar(
            select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
        )
        if order is None:
            return f"错误：订单 {order_id} 不存在。请让用户核对订单号后重试。"

        logger.info("查到订单 %s：%s", order_id, order.status)
        return _format_order(order)

    @tool
    async def apply_refund(order_id: str, reason: str = "") -> str:
        """为订单发起退款申请。

        用户明确说要退货退款时调用。order_id 是订单号；reason 是退款原因，用户没说就留空。

        注意：这个工具只发起申请，不会真的退款。真正的退款要用户自己到订单页点确认，
        那一步模型碰不到。所以返回结果后不要跟用户说「已经退款了」。
        """
        if not user_id:
            return "错误：用户未登录，发起不了退款申请。请让用户先登录。"
        outcome = await refund.create_request(db, order_id, reason, user_id)
        return outcome.message

    return {"query_order": query_order, "apply_refund": apply_refund}


async def execute(name: str, args: dict, tool_table: dict[str, BaseTool]) -> str:
    """执行一次工具调用。永远返回一段文字，不抛异常。

    这是「谁来兜底」的第一层：不管工具出了什么问题，都变成一句模型能理解的话，
    让模型决定怎么跟用户说。
    """
    target = tool_table.get(name)
    if target is None:
        # 模型可能编一个不存在的工具名出来，得挡住
        available = "、".join(tool_table) or "（没有可用工具）"
        logger.warning("模型调了不存在的工具：%s", name)
        return f"错误：没有名为 {name} 的工具。可用工具：{available}"

    attempts = 2 if name in RETRYABLE else 1
    for attempt in range(1, attempts + 1):
        try:
            return await target.ainvoke(args)
        except ValidationError as exc:
            # 参数不合法是模型传错了，重试多少次都一样，直接告诉它哪里不对
            logger.warning("工具 %s 参数不合法：%s", name, args)
            return f"错误：参数不合法（{exc.error_count()} 处）。请按工具说明重新传参。"
        except Exception as exc:
            logger.warning(
                "工具 %s 第 %d/%d 次执行失败：%s", name, attempt, attempts, exc,
                exc_info=True,
            )

    return "错误：工具执行失败（系统问题）。请告诉用户系统暂时查不了，建议联系人工客服。"

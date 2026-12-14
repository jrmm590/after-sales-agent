"""退款业务：发起申请 + 用户确认。

模型只能调 apply_refund 发起申请（tools.py），确认走 HTTP 接口（api.py）。
两边都调这个文件，规则只写一遍。

幂等和并发靠同一条思路：**条件更新**。

    UPDATE orders SET status='退款申请中' WHERE order_id=? AND status='已签收'

「查状态」和「改状态」合成一条语句，数据库自己保证只有一个请求能抢到。
不能写成「先查再改」——并发下两个请求都能查到「已签收」，然后都去改，就退了两笔。
"""

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Order, RefundRequest

logger = logging.getLogger(__name__)

# 政策：自签收次日起 7 个自然日内可申请无理由退货。
# 签收日 D，窗口是 D+1 到 D+7，所以最后一天是 D+7。
RETURN_WINDOW_DAYS = 7


@dataclass
class RefundOutcome:
    """一次退款操作的结果。

    ok=False 不是「系统出错」，是「业务上不能退」，message 直接就能给用户看。
    """

    ok: bool
    message: str
    request_no: str | None = None


def _past_return_window(signed_at: datetime, today: date | None = None) -> bool:
    """是否已经过了退货期限。今天正好是 D+7 还能退。"""
    last_day = signed_at.date() + timedelta(days=RETURN_WINDOW_DAYS)
    return (today or date.today()) > last_day


async def create_request(
    db: AsyncSession, order_id: str, reason: str = "", user_id: str = ""
) -> RefundOutcome:
    """发起退款申请。只建申请，不真的退款。

    user_id 是当前登录用户，订单必须归他。查不到就回「订单不存在」——
    不能说「这单不是你的」，那等于告诉别人这个订单号真实存在。
    """
    order_id = order_id.strip().upper()
    if not order_id:
        return RefundOutcome(False, "订单号是空的，请先问用户要订单号。")
    if not user_id.strip():
        return RefundOutcome(False, "未登录，无法发起退款申请。请先登录。")

    order = await db.scalar(
        select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
    )
    if order is None:
        return RefundOutcome(False, f"订单 {order_id} 不存在，请核对订单号。")

    # 先用业务规则把明显不行的挡掉，好给用户一句具体的原因
    if order.status != "已签收":
        return RefundOutcome(
            False,
            f"订单 {order_id} 当前状态是「{order.status}」，只有已签收的订单才能申请退款。",
        )
    if order.signed_at is None:
        return RefundOutcome(
            False, f"订单 {order_id} 没有签收记录，无法判断是否还在退货期限内。"
        )
    if _past_return_window(order.signed_at):
        return RefundOutcome(
            False,
            f"订单 {order_id} 签收于 {order.signed_at:%Y-%m-%d}，"
            f"已超过签收次日起 {RETURN_WINDOW_DAYS} 天，不能再申请无理由退款。",
        )

    # 条件更新：并发下只有一个请求能抢到，重复调用影响 0 行。
    # 归属条件也带上：万一上面那次查询之后订单被转给了别人，这里照样拦得住
    result = await db.execute(
        update(Order)
        .where(
            Order.order_id == order_id,
            Order.status == "已签收",
            Order.user_id == user_id,
        )
        .values(status="退款申请中")
    )
    if result.rowcount == 0:
        await db.rollback()
        logger.info("退款申请被挡下（订单状态已被改掉）：%s", order_id)
        return RefundOutcome(
            False, f"订单 {order_id} 已经有一笔退款申请在处理了，不用重复申请。"
        )

    request = RefundRequest(
        order_id=order_id,
        amount=order.amount,
        reason=reason.strip() or "用户申请退款",
    )
    db.add(request)
    await db.commit()

    logger.info("退款申请已发起：%s，金额 %s", request.request_no, order.amount)
    return RefundOutcome(
        True,
        f"已为订单 {order_id} 发起退款申请（单号 {request.request_no}），"
        f"退款金额 {order.amount} 元。"
        "请告诉用户：申请已提交，要到「我的订单」页面点击确认后才会真正退款。",
        request.request_no,
    )


async def confirm(db: AsyncSession, order_id: str, user_id: str = "") -> RefundOutcome:
    """用户确认退款。两条更新在同一个事务里，要么都成功要么都回滚。

    订单必须归当前用户：光有订单号就能把别人的单退掉，是资损事故。
    """
    order_id = order_id.strip().upper()
    if not user_id.strip():
        return RefundOutcome(False, "未登录，无法确认退款。请先登录。")

    owner = await db.scalar(
        select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
    )
    if owner is None:
        return RefundOutcome(False, f"订单 {order_id} 不存在，请核对订单号。")

    request = await db.scalar(
        select(RefundRequest).where(
            RefundRequest.order_id == order_id, RefundRequest.status == "pending"
        )
    )
    if request is None:
        return RefundOutcome(False, f"订单 {order_id} 没有待确认的退款申请。")

    # 条件更新：重复确认影响 0 行
    first = await db.execute(
        update(RefundRequest)
        .where(RefundRequest.id == request.id, RefundRequest.status == "pending")
        .values(status="approved", confirmed_at=datetime.now())
    )
    if first.rowcount == 0:
        await db.rollback()
        return RefundOutcome(False, f"订单 {order_id} 的退款已经确认过了，不用重复确认。")

    second = await db.execute(
        update(Order)
        .where(Order.order_id == order_id, Order.status == "退款申请中")
        .values(status="退款中")
    )
    if second.rowcount == 0:
        # 订单状态对不上说明中间有东西改过它，宁可回滚也不能留下半截数据
        await db.rollback()
        logger.error("退款确认时订单状态对不上，已回滚：%s", order_id)
        return RefundOutcome(False, f"订单 {order_id} 的状态已变化，请重新发起退款申请。")

    await db.commit()
    logger.info("退款已确认：%s，金额 %s", request.request_no, request.amount)
    return RefundOutcome(
        True,
        f"订单 {order_id} 的退款已确认，金额 {request.amount} 元，预计 1-3 个工作日原路退回。",
        request.request_no,
    )

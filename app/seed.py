"""灌几条测试订单。

    uv run python -m app.seed

订单数据是演示用的假数据，跟真实用户无关。
已存在的订单会**重置回演示状态**——所以试过退款之后跑一遍，
A1001 就又变回「已签收、可以退」了，方便反复演示。

订单分给两个演示用户：A1001 / A1002 归 u1001，A1003 / A1004 归 u1002。
留着两个用户是为了能演示「拿别人的订单号来查」会被挡回去。
"""

import asyncio
import logging
from datetime import datetime, timedelta
from decimal import Decimal

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import Base, SessionLocal, engine
from app.models import Order, RefundRequest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

NOW = datetime.now().replace(second=0, microsecond=0)

ORDERS = [
    dict(
        order_id="A1001",
        user_id="u1001",
        product="无线降噪耳机",
        amount=Decimal("299.00"),
        status="已签收",
        carrier="顺丰速运",
        tracking_no="SF1234567890",
        logistics_note="已签收，本人签收",
        signed_at=NOW - timedelta(days=3),
    ),
    dict(
        order_id="A1002",
        user_id="u1001",
        product="机械键盘",
        amount=Decimal("459.00"),
        status="已发货",
        carrier="中通快递",
        tracking_no="ZT9876543210",
        logistics_note="已到达广州转运中心，正在发往增城营业部",
        signed_at=None,
    ),
    dict(
        order_id="A1003",
        user_id="u1002",
        product="保温运动水杯",
        amount=Decimal("59.90"),
        status="待发货",
        carrier=None,
        tracking_no=None,
        logistics_note="商家正在打包，预计今天内发出",
        signed_at=None,
    ),
    dict(
        order_id="A1004",
        user_id="u1002",
        product="蓝牙音箱",
        amount=Decimal("199.00"),
        status="退款中",
        carrier="顺丰速运",
        tracking_no="SF2233445566",
        logistics_note="已签收，仓库正在验收退货",
        signed_at=NOW - timedelta(days=10),
    ),
]


async def seed_orders(db: AsyncSession) -> None:
    """写入 / 重置演示订单。

    已存在的订单会重置回演示状态，所以试过退款之后跑一遍，
    A1001 就又变回「已签收、可以退」了，方便反复演示。
    """
    # 退款申请是演示订单的附属数据，一起清掉，不然重置后的订单还挂着旧申请
    await db.execute(delete(RefundRequest))

    for data in ORDERS:
        existing = await db.scalar(
            select(Order).where(Order.order_id == data["order_id"])
        )
        if existing:
            for field, value in data.items():
                setattr(existing, field, value)
            logging.info("%s 已重置", data["order_id"])
        else:
            db.add(Order(**data))
            logging.info("%s 已写入：%s", data["order_id"], data["product"])
    await db.commit()


async def main() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with SessionLocal() as db:
        await seed_orders(db)

    await engine.dispose()
    logging.info("订单数据就绪，共 %d 条", len(ORDERS))


if __name__ == "__main__":
    asyncio.run(main())

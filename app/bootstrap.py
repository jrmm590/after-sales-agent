"""服务启动时补数据：知识库和演示订单都空的时候才灌。

为什么需要：换台机器、换数据卷，起来的容器对着一个空库——
检索一条都查不到、查订单工具也查不到，看起来像功能坏了。

为什么只在空表时灌：重启一次就把退款状态打回演示初始，等于每次发版都在丢数据。
想手动重置演示数据还是跑 `python -m app.seed`。
"""

import logging

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app import ingest, seed
from app.models import KbChunk, Order

logger = logging.getLogger(__name__)


async def ensure_seeded(db: AsyncSession) -> None:
    if not await db.scalar(select(func.count()).select_from(KbChunk)):
        blocks = await ingest.ingest_all(db)
        logger.info("知识库是空的，已导入 %d 块", blocks)

    if not await db.scalar(select(func.count()).select_from(Order)):
        await seed.seed_orders(db)
        logger.info("订单表是空的，已写入 %d 条演示订单", len(seed.ORDERS))

"""人工审核队列：机器人不该答的问题，得有人看见。

只有三个函数，重点是 `enqueue` 的容错：
落库失败**绝不能连累回答流程**。用户问「我要投诉到 12315」，
正确行为是当场转人工；如果因为审核表写不进去就返回 502，
那就是为了记一笔账把用户彻底得罪了。
"""

import logging
from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ReviewTask

logger = logging.getLogger(__name__)


async def enqueue(
    db: AsyncSession | None, question: str, category: str, note: str = ""
) -> None:
    """记一条待审核。失败只打日志，不抛。

    `db` 允许是 None：测试里大量调用是 `rag.answer(None, ...)`，
    这种场景下队列写不进去是预期的，不该让测试或线上流程炸掉。
    """
    try:
        db.add(
            ReviewTask(
                question=question,
                category=category,
                note=note[:255],
            )
        )
        await db.commit()
    except Exception:
        logger.warning("审核队列写入失败（不影响回答）：%s", category)
        try:
            await db.rollback()
        except Exception:
            pass


async def list_pending(db: AsyncSession, limit: int = 20) -> tuple[int, list[ReviewTask]]:
    """取最近的待处理项，顺带返回待处理总数。

    总数单独查一次：客服关心的是「积压了多少」，只看返回条数会误判。
    """
    total = await db.scalar(
        select(func.count()).select_from(ReviewTask).where(ReviewTask.status == "pending")
    )
    rows = await db.scalars(
        select(ReviewTask)
        .where(ReviewTask.status == "pending")
        .order_by(ReviewTask.created_at.desc())
        .limit(limit)
    )
    return int(total or 0), list(rows)


async def mark_done(db: AsyncSession, task_id: int) -> bool:
    """标记已处理。条件更新：只有 pending 的能被改，重复点第二次返回 False。"""
    result = await db.execute(
        update(ReviewTask)
        .where(ReviewTask.id == task_id, ReviewTask.status == "pending")
        .values(status="done", handled_at=datetime.now())
    )
    await db.commit()
    return result.rowcount == 1

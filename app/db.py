"""MySQL 底座：连接池、Session、建表用的基类。

三层要分清：
- engine      连接池 + 方言，全局只建一个
- SessionLocal 每次调用产一个新 Session（一个请求一个）
- get_db      FastAPI 依赖：请求进来开 Session，响应发完自动关
"""

from collections.abc import AsyncGenerator
from datetime import datetime

from sqlalchemy import DateTime, func
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import get_settings

engine = create_async_engine(
    get_settings().database_url,
    echo=False,          # 改成 True 打印每条 SQL
    pool_pre_ping=True,  # 借连接前先 ping，防 MySQL 空闲断连
    pool_size=10,
    max_overflow=20,
    pool_recycle=3600,
)

SessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """所有表的基类。建表认的是 Base.metadata。"""


class TimestampMixin:
    """需要 created_at / updated_at 的表继承它。"""

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
        comment="更新时间",
    )


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise

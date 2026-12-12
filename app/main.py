"""装配：把配置、数据库、路由拼成一个 FastAPI 应用。

这个文件不该有业务逻辑。
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import router
from app.db import Base, engine
from app.models import KbChunk, Order, RefundRequest  # noqa: F401  不 import 的话 create_all 建不出表

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时建表，关闭时释放连接池。"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


app = FastAPI(title="售后智能客服", version="0.2.0", lifespan=lifespan)
app.include_router(router)

"""装配：把配置、数据库、路由拼成一个 FastAPI 应用。

这个文件不该有业务逻辑。
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import bootstrap
from app.api import router
from app.db import Base, SessionLocal, engine
from app.models import KbChunk, Order, RefundRequest, ReviewTask  # noqa: F401  不 import 的话 create_all 建不出表
from app.security import setup_logging

# 日志在出口统一脱敏。放在这里而不是放在每个 logger 调用处：
# 打码这件事一旦靠人记得调函数，就一定会漏一处
setup_logging(logging.INFO)

# 用绝对路径：静态目录是相对项目根的，但服务不一定从项目根启动
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时建表、补演示数据，关闭时释放连接池。"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with SessionLocal() as db:
        await bootstrap.ensure_seeded(db)
    yield
    await engine.dispose()


app = FastAPI(title="售后智能客服", version="0.2.0", lifespan=lifespan)
app.include_router(router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """聊天页面。include_in_schema=False 是别让它出现在接口文档里。"""
    return FileResponse(STATIC_DIR / "index.html")

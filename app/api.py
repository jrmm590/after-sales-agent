"""HTTP 层：收请求、返响应，不写业务判断。

看到这里出现 if-else 在判断业务规则，就该挪到 rag.py 去。
"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app import rag, refund, retrieval
from app.db import get_db
from app.llm import LLMNotConfigured
from app.schemas import (
    ChatIn,
    ChatOut,
    RefundConfirmIn,
    RefundConfirmOut,
    RetrieveIn,
    RetrieveOut,
    to_hit,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", tags=["健康检查"])
async def health(db: AsyncSession = Depends(get_db)):
    """真的执行一条 SELECT 1，证明 MySQL 连接是通的。"""
    await db.execute(text("SELECT 1"))
    return {"status": "ok", "mysql": "ok"}


@router.post("/api/retrieve", response_model=RetrieveOut, tags=["检索"])
async def retrieve_chunks(payload: RetrieveIn, db: AsyncSession = Depends(get_db)):
    """只返回政策原文，不接大模型。

    留着它有两个用处：回答不对时先看是检索错了还是模型说错了；
    以后做检索评测时直接拿它跑评测集。
    """
    hits = await retrieval.search(db, payload.question, payload.top_k)
    return RetrieveOut(
        question=payload.question,
        hits=[to_hit(chunk, score) for chunk, score in hits],
    )


@router.post("/api/chat", response_model=ChatOut, tags=["回答"])
async def chat(payload: ChatIn, db: AsyncSession = Depends(get_db)):
    """检索 + 大模型生成 + 引用。

    两类失败要分开，客户端才知道该重试还是该转人工：
    - 业务上答不了（拒答）→ 200，answered=false
    - 技术上调不通（没 key / 模型报错）→ 503 / 502
    """
    try:
        return await rag.answer(db, payload.question, payload.top_k, payload.history)
    except LLMNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("调用大模型失败：%s", payload.question)
        raise HTTPException(
            status_code=502, detail="大模型调用失败，请稍后重试"
        ) from exc


@router.post("/api/refund/confirm", response_model=RefundConfirmOut, tags=["退款"])
async def confirm_refund(payload: RefundConfirmIn, db: AsyncSession = Depends(get_db)):
    """用户确认退款。

    这个接口模型调不到——它在工具表里没有对应工具。
    写操作的最后一哆嗦交给前端按钮，不交给模型判断「用户是不是确认过了」，
    因为模型判断靠的是对话历史，历史丢了就是资损。
    """
    outcome = await refund.confirm(db, payload.order_id)
    return RefundConfirmOut(
        ok=outcome.ok, message=outcome.message, request_no=outcome.request_no
    )

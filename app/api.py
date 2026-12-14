"""HTTP 层：收请求、返响应，不写业务判断。

看到这里出现 if-else 在判断业务规则，就该挪到 rag.py 去。
"""

import logging
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app import rag, refund, retrieval, review
from app.config import get_settings
from app.db import get_db
from app.llm import LLMNotConfigured
from app.schemas import (
    ChatIn,
    ChatOut,
    RefundConfirmIn,
    RefundConfirmOut,
    RetrieveIn,
    RetrieveOut,
    ReviewItem,
    ReviewListOut,
    to_hit,
)

logger = logging.getLogger(__name__)

router = APIRouter()


async def require_admin(x_admin_token: str | None = Header(None)) -> None:
    """写操作和审核队列都要带管理令牌。

    为什么必须 fail-closed：`.env` 里没配 ADMIN_TOKEN 时一律 403，
    而不是「没配就放行」。「默认放行」是最常见的事故——上线忘了配，
    等于确认退款这个接口对全网开放，谁都能改订单状态。

    比对用 `compare_digest` 而不是 `==`：后者遇到前几位不同的字符串会立刻返回，
    攻击者可以靠响应时间一位一位猜出令牌。这类比较要走常数时间。
    """
    settings = get_settings()
    if not settings.admin_token_configured:
        raise HTTPException(status_code=403, detail="服务端未配置管理令牌，此接口已关闭")
    if not x_admin_token or not secrets.compare_digest(x_admin_token, settings.admin_token):
        raise HTTPException(
            status_code=403, detail="缺少或不对的 X-Admin-Token 请求头"
        )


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
async def chat(
    payload: ChatIn,
    db: AsyncSession = Depends(get_db),
    x_user_id: str | None = Header(None),
):
    """检索 + 大模型生成 + 引用。

    两类失败要分开，客户端才知道该重试还是该转人工：
    - 业务上答不了（拒答）→ 200，answered=false
    - 技术上调不通（没 key / 模型报错）→ 503 / 502

    X-User-Id 是当前用户：只有走工具查订单、退款时用得上，
    政策问答不带也能答。演示环境用请求头模拟登录态，真上线换成 JWT / session，
    换的只是「user_id 从哪来」，后面按归属过滤的逻辑一个字都不用改。
    """
    try:
        return await rag.answer(
            db,
            payload.question,
            payload.top_k,
            payload.history,
            (x_user_id or "").strip(),
        )
    except LLMNotConfigured as exc:
        # 原文（「请在 .env 里填 DEEPSEEK_API_KEY」）只进日志，不进响应：
        # 用户看到 .env 只会以为自己配错了东西
        logger.warning("大模型未配置：%s", exc)
        raise HTTPException(
            status_code=503, detail="服务暂时不可用，请稍后再试"
        ) from exc
    except Exception as exc:
        logger.exception("调用大模型失败：%s", payload.question)
        raise HTTPException(
            status_code=502, detail="大模型调用失败，请稍后重试"
        ) from exc


@router.post(
    "/api/refund/confirm",
    response_model=RefundConfirmOut,
    tags=["退款"],
    dependencies=[Depends(require_admin)],
)
async def confirm_refund(
    payload: RefundConfirmIn,
    db: AsyncSession = Depends(get_db),
    x_user_id: str | None = Header(None),
):
    """用户确认退款。

    这个接口模型调不到——它在工具表里没有对应工具。
    写操作的最后一哆嗦交给前端按钮，不交给模型判断「用户是不是确认过了」，
    因为模型判断靠的是对话历史，历史丢了就是资损。

    两道校验：管理令牌证明「这是客服后台点的」，X-User-Id 证明「这单是他的」。
    少了归属校验，光有订单号就能把别人的单退掉。
    """
    user_id = (x_user_id or "").strip()
    if not user_id:
        raise HTTPException(status_code=403, detail="缺少 X-User-Id 请求头，无法确认订单归属")
    outcome = await refund.confirm(db, payload.order_id, user_id)
    return RefundConfirmOut(
        ok=outcome.ok, message=outcome.message, request_no=outcome.request_no
    )


@router.get(
    "/api/reviews",
    response_model=ReviewListOut,
    tags=["人工审核"],
    dependencies=[Depends(require_admin)],
)
async def list_reviews(
    limit: int = Query(20, ge=1, le=100, description="最多取几条"),
    db: AsyncSession = Depends(get_db),
):
    """看待人工处理的队列：敏感问题 + 疑似提示词注入。"""
    total, rows = await review.list_pending(db, limit)
    return ReviewListOut(
        total=total,
        items=[
            ReviewItem(
                id=row.id,
                question=row.question,
                category=row.category,
                note=row.note,
                status=row.status,
                created_at=row.created_at,
                handled_at=row.handled_at,
            )
            for row in rows
        ],
    )


@router.post(
    "/api/reviews/{task_id}/done",
    tags=["人工审核"],
    dependencies=[Depends(require_admin)],
)
async def finish_review(task_id: int, db: AsyncSession = Depends(get_db)):
    """客服处理完一条，从队列里划掉。重复点第二次不会报错，只说没找到。"""
    ok = await review.mark_done(db, task_id)
    return {
        "ok": ok,
        "message": "已标记处理完成" if ok else "这条不在待处理队列里（已处理过或不存在）",
    }

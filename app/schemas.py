"""接口的请求 / 响应格式。

Field 里的约束由 FastAPI 自动校验，不合法直接返回 422，不用自己写判断。
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RetrieveIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户的问题")
    top_k: int = Field(3, ge=1, le=10, description="返回最相关的几块")


class ChunkHit(BaseModel):
    """一条检索结果。score 越大越相关。"""

    id: int
    doc_name: str
    section: str
    content: str
    score: float


class RetrieveOut(BaseModel):
    question: str
    hits: list[ChunkHit]


class ChatMessage(BaseModel):
    """一轮历史对话。只留 user / assistant 两种角色，工具消息不进接口。"""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户的问题")
    top_k: int = Field(3, ge=1, le=10, description="检索几块资料给模型看")
    history: list[ChatMessage] = Field(
        default_factory=list,
        # 单条 content 有 2000 字上限，但以前没限制条数：客户端塞 500 条
        # 就是 100 万字，一次请求把 token 烧光。条数和单条都得限
        max_length=20,
        description="之前的对话，最新的在最后，最多 20 条。查订单时必带，见 agent.py",
    )


class Citation(BaseModel):
    """这条结论出自哪份文档的哪一节。"""

    doc_name: str
    section: str


class ChatOut(BaseModel):
    """回答结果。

    intent 告诉你走了哪条路：knowledge 是查了资料的，
    chitchat 是固定话术（没检索、没引用），logistics 是走了工具调用。

    answered=False 就是「拒答」：宁可说不知道，也不能编一条不存在的政策。
    拒答时 reason 说明原因，hits 照样把检索到的资料给出来，方便排查。
    """

    question: str
    intent: str = Field(description="chitchat / logistics / knowledge / sensitive")
    answered: bool
    answer: str | None = None
    reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    hits: list[ChunkHit] = Field(default_factory=list)


def to_hit(chunk, score: float) -> ChunkHit:
    """把数据库里的一块 + 分数，转成接口返回格式。

    不写 chunk 的类型注解：这里只用到它的四个字段，
    以后换个存储方式，这个函数照样能用。
    """
    return ChunkHit(
        id=chunk.id,
        doc_name=chunk.doc_name,
        section=chunk.section,
        content=chunk.content,
        score=round(score, 4),
    )


class RefundConfirmIn(BaseModel):
    """确认退款。只传订单号——同一订单同一时间只会有一笔待确认的申请。"""

    order_id: str = Field(..., min_length=1, max_length=32, description="订单号")


class RefundConfirmOut(BaseModel):
    """确认结果。

    ok=False 不是系统故障，是「这笔没法确认」（没申请、已确认过、状态变了），
    message 直接就能给用户看。
    """

    ok: bool
    message: str
    request_no: str | None = None


class ReviewItem(BaseModel):
    """审核队列里的一条。"""

    id: int
    question: str
    category: str = Field(description="sensitive / injection")
    note: str
    status: str
    created_at: datetime
    handled_at: datetime | None = None


class ReviewListOut(BaseModel):
    total: int = Field(description="还是 pending 的总数，不只是这次返回的条数")
    items: list[ReviewItem]

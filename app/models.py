"""表结构。知识库一块、订单一张。"""

from datetime import datetime
from decimal import Decimal

from sqlalchemy import DateTime, Index, Integer, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base, TimestampMixin


class KbChunk(Base, TimestampMixin):
    """知识库的一个文本块。

    一份文档被切成很多块存进来，检索时就是从这些块里找最相关的。
    section 记录这块出自哪个章节——回答问题时用它做「引用来源」。
    """

    __tablename__ = "kb_chunks"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True, comment="主键"
    )
    doc_name: Mapped[str] = mapped_column(
        String(100), nullable=False, comment="来源文档名，如 售后政策.md"
    )
    section: Mapped[str] = mapped_column(
        String(200), nullable=False, comment="所属章节标题"
    )
    chunk_index: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="在全文中的第几块，从 0 开始"
    )
    content: Mapped[str] = mapped_column(
        Text, nullable=False, comment="块的正文"
    )

    # 按文档名 + 序号查是高频操作，建个联合索引
    __table_args__ = (Index("ix_kb_chunks_doc_idx", "doc_name", "chunk_index"),)


class Order(Base, TimestampMixin):
    """订单。工具调用的数据来源。

    只放售后用得上的字段：用户问「快递到哪了」「这单能退吗」时模型要查的都在这。
    signed_at 是签收时间——「自签收次日起 7 天内可退」这条政策要靠它算，
    所以它既是工具查的字段，也是政策判断的依据。
    """

    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True, comment="主键"
    )
    order_id: Mapped[str] = mapped_column(
        String(32), nullable=False, unique=True, comment="订单号，形如 A1001"
    )
    user_id: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="下单用户。查订单和退款都要按它过滤，否则知道订单号就能动别人的单"
    )
    product: Mapped[str] = mapped_column(
        String(200), nullable=False, comment="商品名称"
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), nullable=False, comment="实付金额"
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        comment="待发货 / 已发货 / 已签收 / 退款申请中 / 退款中 / 已退款",
    )
    carrier: Mapped[str | None] = mapped_column(
        String(50), comment="快递公司，未发货为 NULL"
    )
    tracking_no: Mapped[str | None] = mapped_column(
        String(64), comment="运单号，未发货为 NULL"
    )
    logistics_note: Mapped[str | None] = mapped_column(
        String(255), comment="最新一条物流动态"
    )
    signed_at: Mapped[datetime | None] = mapped_column(
        DateTime, comment="签收时间，未签收为 NULL"
    )


class RefundRequest(Base, TimestampMixin):
    """退款申请。

    状态机分两段，模型只碰得到第一段：

        已签收 ──apply_refund（模型能调）──→ 退款申请中 + 一条 pending 申请
        退款申请中 ──/api/refund/confirm（模型调不到）──→ 退款中 + 申请变 approved

    为什么确认不交给模型：模型判断「用户确认过了」靠的是对话历史，
    历史一旦被截断或压缩，判断错了就是资损。写操作的最后一哆嗦不该经过模型。
    """

    __tablename__ = "refund_requests"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True, comment="主键"
    )
    order_id: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="关联订单号"
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), nullable=False, comment="退款金额"
    )
    reason: Mapped[str] = mapped_column(
        String(255), nullable=False, default="", comment="退款原因"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", comment="pending / approved / rejected"
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime, comment="用户确认时间"
    )

    # 查待确认的申请是高频操作：按订单号定位、再按状态过滤。
    # 联合索引 (order_id, status) 一步到位；只给 order_id 建单列索引的话，
    # 同一个订单的历史申请全要捞出来逐行比对 status，量大时差一个数量级
    __table_args__ = (
        Index("ix_refund_requests_order_status", "order_id", "status"),
    )

    @property
    def request_no(self) -> str:
        """给人看的申请单号。不单独存一列——它就是主键，存了反而有两份真相。"""
        return f"R{self.id:04d}"


class ReviewTask(Base, TimestampMixin):
    """人工审核队列。

    两种来源：意图分类判定为敏感（投诉曝光、法律纠纷、人身安全），
    以及命中提示词注入规则。共同点是**机器人不该自己答**，
    但也不能回一句「答不了」就完事——总得有人看见这条，不然用户就流失了。

    question 存原文：审核的人需要知道用户到底说了什么。
    日志那边由 security.MaskingFilter 在出口打码，两边不冲突。
    """

    __tablename__ = "review_tasks"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True, comment="主键"
    )
    question: Mapped[str] = mapped_column(
        Text, nullable=False, comment="用户原话"
    )
    category: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="sensitive / injection"
    )
    note: Mapped[str] = mapped_column(
        String(255), nullable=False, default="", comment="为什么进队列，给人看的说明"
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="pending", comment="pending / done"
    )
    handled_at: Mapped[datetime | None] = mapped_column(
        DateTime, comment="人工处理时间"
    )

    # 客服看队列就是「按状态取最近未处理的」，所以状态在前、时间在后
    __table_args__ = (Index("ix_review_tasks_status_created", "status", "created_at"),)


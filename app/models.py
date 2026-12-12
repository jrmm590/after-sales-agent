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
    product: Mapped[str] = mapped_column(
        String(200), nullable=False, comment="商品名称"
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), nullable=False, comment="实付金额"
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        comment="待发货 / 已发货 / 已签收 / 退款中 / 已退款",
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

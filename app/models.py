"""表结构。现在只有一张表，所以这个文件很短。"""

from sqlalchemy import Index, Integer, String, Text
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

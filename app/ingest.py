"""把 data/ 下的文档切分入库。

改完文档跑一次就行（会先清掉这份文档的旧块，再写入新的）：

    uv run python -m app.ingest

注意：这是另一个进程，跑完不会影响正在运行的服务。
服务里的索引缓存最多 TTL 秒后自动更新；想立刻生效就重启服务。

`ingest_all` 单独拆出来，是为了让服务首次启动时能拿同一个函数灌空库
（见 app/bootstrap.py），两条路走同一份切分逻辑。
"""

import asyncio
import logging
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import Base, SessionLocal, engine
from app.models import KbChunk
from app.retrieval import chunk_markdown

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


async def ingest_all(db: AsyncSession) -> int:
    """把 data/ 下所有 .md 切块入库，返回写入的块数。"""
    total = 0
    for path in sorted(DATA_DIR.glob("*.md")):
        # 先删掉这份文档的旧块，避免重复入库
        await db.execute(delete(KbChunk).where(KbChunk.doc_name == path.name))

        chunks = chunk_markdown(path.name, path.read_text(encoding="utf-8"))
        db.add_all(
            [
                KbChunk(
                    doc_name=c.doc_name,
                    section=c.section,
                    chunk_index=c.chunk_index,
                    content=c.content,
                )
                for c in chunks
            ]
        )
        await db.commit()
        logging.info("%s：写入 %d 块", path.name, len(chunks))
        total += len(chunks)
    return total


async def main() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with SessionLocal() as db:
        await ingest_all(db)

    await engine.dispose()
    logging.info(
        "导入完成。服务里的索引最多 %d 秒后自动更新，急的话重启服务",
        get_settings().kb_index_ttl_seconds,
    )


if __name__ == "__main__":
    asyncio.run(main())

"""检索：切分 → 分词 → BM25 打分 → 索引缓存。

这四步是同一件事的四个环节，所以放一个文件：
- 导入知识库时：chunk_markdown 把文档切成块
- 有人提问时：tokenize 分词，BM25Index 算分，search 返回最相关的块

为什么先用 BM25 而不是向量检索：
- 纯本地，零成本、零延迟、不需要 embedding API key
- 售后政策这类问题（「几天内能退」「运费谁出」）关键词特征明显，BM25 就够用
- 它是评测的基线：以后加了向量检索，要拿数字证明「确实变好了」
"""

import logging
import re
import time
from dataclasses import dataclass

import jieba
from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models import KbChunk

logger = logging.getLogger(__name__)

jieba.setLogLevel(60)  # 屏蔽 jieba 启动时往控制台打的「Building prefix dict」

_index: "BM25Index | None" = None
_built_at: float = 0.0


# ---------- 切分：导入知识库时用 ----------

@dataclass
class Chunk:
    """切出来的一块。还没入库，所以没有 id。"""

    doc_name: str
    section: str
    chunk_index: int
    content: str


def split_long(body: str, max_len: int) -> list[str]:
    """一段文字超过 max_len 就按空行（段落）拆开。"""
    if len(body) <= max_len:
        return [body]

    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    result, buffer = [], ""
    for p in paragraphs:
        if buffer and len(buffer) + len(p) + 2 > max_len:
            result.append(buffer)
            buffer = p
        else:
            buffer = f"{buffer}\n\n{p}" if buffer else p
    if buffer:
        result.append(buffer)
    return result


def chunk_markdown(doc_name: str, text: str, max_len: int = 400) -> list[Chunk]:
    """按 ## 标题把 Markdown 切成块。

    切得不好后面全废：切太小一句话被拆散，切太大一段里混了五件事。
    所以先按二级标题切（保证每块属于同一主题），太长再按段落切。
    """
    sections: list[tuple[str, str]] = []
    current_title = "文档开头"
    current_lines: list[str] = []

    for line in text.splitlines():
        matched = re.match(r"^##\s+(.+)$", line)
        if matched:
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = matched.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:  # 循环结束别忘了最后一段
        sections.append((current_title, "\n".join(current_lines).strip()))

    chunks: list[Chunk] = []
    index = 0
    for title, body in sections:
        if not body:
            continue
        for piece in split_long(body, max_len):
            chunks.append(Chunk(doc_name, title, index, piece))
            index += 1
    return chunks


# ---------- 分词 ----------

# 电商售后里的固定说法，jieba 默认会切碎（无理由 → 无/理由，质量问题 → 质量/问题）。
#
# 这张表是实测筛出来的，不是拍脑袋加的：每个词单独加进去跑一遍 eval_retrieval.py，
# 只留数字变好或不变的。
#   运费险   → 数字完全没动，删
#   退货运费 → recall@1 从 22 掉到 20，删。原因是「退」这个通用词变得太稀有，
#              把《退款说明》顶到了《不支持退货的商品》前面
# 加词会改变每块的长度和每个词的稀有度，连没被改的提问也会跟着变分，所以必须逐个测。
#
# 另外加词只能解决「切碎了」，解决不了「资料里压根没这个词」。
# 用户说「开发票」「下班」「坏了」，资料写的是「开票」「服务时间」「性能故障」，
# 这种词汇鸿沟加多少词典都填不上，得靠同义词表或向量检索。
DOMAIN_WORDS = ["无理由", "质量问题"]

for _word in DOMAIN_WORDS:
    jieba.add_word(_word)


def tokenize(text: str) -> list[str]:
    """中文必须先分词。

    BM25 默认按空格切词，中文没有空格，「七天无理由退货」整段会变成一个词，
    检索直接失效。jieba 负责把它切成「七天 / 无理由 / 退货」。
    """
    return [w for w in jieba.lcut(text) if w.strip()]


# ---------- BM25 ----------

class BM25Index:
    """建好的索引：块 + BM25 权重表。建一次能反复查。

    不建这个类的话，每个请求都要重新分词 + 重新算权重，白白浪费。
    """

    def __init__(self, chunks: list[KbChunk]) -> None:
        self.chunks = list(chunks)
        # 空列表时 BM25Okapi 会报错，所以留 None
        self.bm25 = (
            BM25Okapi([tokenize(c.content) for c in self.chunks]) if self.chunks else None
        )

    def search(
        self, question: str, top_k: int = 3, drop_zero: bool = True
    ) -> list[tuple[KbChunk, float]]:
        """返回最相关的 top_k 块，按分数从高到低。

        drop_zero=False 把 0 分的块也留着。给重排喂候选时必须关掉，
        否则「客服几点下班」唯一能靠的《客服工作时间》压根进不了候选——
        它正好是 0 分。
        """
        if not self.chunks:
            return []

        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(
            zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True
        )
        hits = [(c, float(s)) for c, s in ranked[:top_k]]
        # 分数为 0 说明问题里的词在文档里一个都没出现，留着只会误导模型。
        # 这一行同时也是「拒答」的起点：查不到就是查不到。
        return [(c, s) for c, s in hits if s > 0] if drop_zero else hits


async def _load_index(db: AsyncSession) -> BM25Index:
    """拿索引。第一次调用或缓存过期时才从数据库重建。"""
    global _index, _built_at

    ttl = get_settings().kb_index_ttl_seconds
    now = time.monotonic()
    if _index is None or now - _built_at > ttl:
        chunks = list((await db.scalars(select(KbChunk).order_by(KbChunk.id))).all())
        _index = BM25Index(chunks)
        _built_at = now
        logger.info("重建 BM25 索引，共 %d 块", len(chunks))
    return _index


async def search(
    db: AsyncSession, question: str, top_k: int = 3, drop_zero: bool = True
) -> list[tuple[KbChunk, float]]:
    """检索最相关的 top_k 块。drop_zero 的含义见 BM25Index.search。"""
    index = await _load_index(db)
    return index.search(question, top_k, drop_zero)

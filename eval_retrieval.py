"""检索评测：看「宽召回 + 重排」到底比「BM25 直接取前几块」好多少。

    uv run python eval_retrieval.py

为什么要有这个：改检索之前得先有一把尺子。
没有基线数字，加了重排也说不清是变好了还是变差了。

注意：重排那一段会真的调大模型，30 条问题就是 30 次调用，要等一两分钟。
只测「选块」，不测「回答」——模型答得好不好是另一回事。

三个指标：
- recall@k  前 k 块里有正确章节的题数 / 30
- MRR       每道题「1 ÷ 名次」的平均，比 recall 更挑刺（排第 1 得 1 分，第 3 得 0.33 分）
- 零命中    一块都没选出来的题数，这些会走拒答
"""

import asyncio
import time

from sqlalchemy import func, select

from app import rerank
from app.config import get_settings
from app.db import SessionLocal, engine
from app.models import KbChunk
from app.retrieval import search
from eval_set import EVAL_SET

TOP_K = 3  # 最终喂给回答模型几块，跟 rag.answer 的 top_k 一致


def first_rank(hits: list, expect: str) -> int:
    """期望章节第一次出现在第几名（从 1 开始）。没出现返回 0。"""
    for rank, (chunk, _score) in enumerate(hits, start=1):
        if chunk.section == expect:
            return rank
    return 0


def summarize(label: str, ranks: list[int]) -> None:
    total = len(ranks)
    print(f"\n【{label}】")
    for k in (1, 3):
        hit = sum(1 for r in ranks if 1 <= r <= k)
        print(f"  recall@{k} = {hit:>2}/{total} = {hit / total:.1%}")
    mrr = sum(1 / r for r in ranks if r) / total
    zero = sum(1 for r in ranks if r == 0)
    print(f"  MRR      = {mrr:.3f}")
    print(f"  正确答案没进前 3 = {zero:>2}/{total} = {zero / total:.1%}")


async def main() -> None:
    settings = get_settings()
    total = len(EVAL_SET)

    async with SessionLocal() as db:
        # 库是空的话，所有数字都是 0，看不出是检索差还是压根没数据
        total_chunks = await db.scalar(select(func.count()).select_from(KbChunk))
        if not total_chunks:
            print("知识库是空的，先跑一次：uv run python -m app.ingest")
            return
        print(f"知识库 {total_chunks} 块，评测集 {total} 条")

        # 方案 A：不用重排，BM25 丢掉 0 分直接取前 3（v0.3 的做法）
        baseline = []
        for item in EVAL_SET:
            hits = await search(db, item["question"], top_k=TOP_K)
            baseline.append(first_rank(hits, item["expect"]))

        # 方案 B：宽召回，0 分的也留着，给重排当候选
        pools, candidates_all = [], []
        for item in EVAL_SET:
            hits = await search(
                db, item["question"], top_k=settings.kb_recall_k, drop_zero=False
            )
            candidates_all.append(hits)
            pools.append(first_rank(hits, item["expect"]))

        # 方案 C：重排后
        reranked, detail, cost = [], [], 0.0
        if settings.rerank_enabled:
            for i, (item, candidates) in enumerate(zip(EVAL_SET, candidates_all)):
                start = time.perf_counter()
                hits = await rerank.rerank(item["question"], candidates, TOP_K)
                cost += time.perf_counter() - start
                rank = first_rank(hits, item["expect"])
                reranked.append(rank)
                detail.append((item, hits, rank, baseline[i]))

    summarize("方案 A：不用重排，BM25 直接取前 3", baseline)
    summarize(f"方案 B：宽召回候选池（保留 0 分，取前 {settings.kb_recall_k}）", pools)

    if not settings.rerank_enabled:
        print("\nRERANK_ENABLED=false，跳过重排评测")
        await engine.dispose()
        return

    summarize("方案 C：重排后取前 3", reranked)
    print(f"  重排耗时：{cost:.1f}s，平均每题 {cost / total:.2f}s")

    # ---- 逐条明细：看重排把哪些题救回来了 ----
    print("\n" + "=" * 56)
    for item, hits, rank, was in detail:
        mark = "✓" if rank == 1 else ("△" if rank else "✗")
        got = " / ".join(f"{c.section}({s:.2f})" for c, s in hits) or "（重排说都不相关）"
        saved = "  ← 重排救回" if rank == 1 and was != 1 else ""
        print(f"{mark} {item['question']}  期望《{item['expect']}》")
        print(f"    重排前第 {was or '无'} 名 → 重排后第 {rank or '无'} 名{saved}")
        print(f"    选中：{got}")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())

"""检索的测试：切分、分词、BM25 打分。

这三个都是纯函数，不需要数据库、不需要模型，所以测试跑得很快。
"""

from types import SimpleNamespace

from app.retrieval import BM25Index, chunk_markdown, split_long, tokenize

MD = """# 售后政策

总则：本文档说明退换货规则。

## 七天无理由退货
自签收次日起 7 个自然日内，商品完好可以申请无理由退货。

## 运费承担
七天无理由退货的运费由用户承担。
"""


def _chunk(chunk_id, section, content):
    """造一个假的文本块，字段跟 KbChunk 一样。"""
    return SimpleNamespace(
        id=chunk_id, doc_name="售后政策.md", section=section, content=content
    )


CHUNKS = [
    _chunk(1, "七天无理由退货", "自签收次日起 7 个自然日内，商品完好可以申请无理由退货。"),
    _chunk(2, "运费承担", "七天无理由退货的运费由用户承担。"),
    _chunk(3, "退款说明", "退款原路返回，仓库签收退货商品后 1 个工作日内发起。"),
]


# ---- 切分 ----

def test_按二级标题切分():
    chunks = chunk_markdown("售后政策.md", MD)
    assert [c.section for c in chunks] == ["文档开头", "七天无理由退货", "运费承担"]


def test_序号连续不跳号():
    chunks = chunk_markdown("售后政策.md", MD)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_标题本身不进正文():
    chunks = chunk_markdown("售后政策.md", MD)
    assert all("##" not in c.content for c in chunks)


def test_超长按段落再切():
    body = "A" * 50 + "\n\n" + "B" * 50 + "\n\n" + "C" * 50
    assert len(split_long(body, max_len=60)) == 3


def test_不超长就不切():
    assert split_long("短短一段", max_len=400) == ["短短一段"]


# ---- 分词 ----

def test_中文会被切开():
    words = tokenize("七天无理由退货")
    assert "退货" in words
    assert len(words) > 1


# ---- BM25 ----

def test_命中正确的章节():
    hits = BM25Index(CHUNKS).search("退款多久到账")
    assert hits and hits[0][0].section == "退款说明"


def test_完全无关的问题返回空():
    """这就是「拒答」的触发条件。"""
    assert BM25Index(CHUNKS).search("今天天气怎么样") == []


def test_空索引不报错():
    assert BM25Index([]).search("随便问问") == []


def test_结果按分数从高到低():
    hits = BM25Index(CHUNKS).search("退货", top_k=3)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_不会返回零分的块():
    hits = BM25Index(CHUNKS).search("退货", top_k=3)
    assert all(score > 0 for _, score in hits)

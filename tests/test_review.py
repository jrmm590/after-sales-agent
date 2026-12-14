"""人工审核队列的测试。

最要紧的一条是 `enqueue` 的容错：审核表写不进去，不能把回答流程带崩。
用户问「我要投诉到 12315」，正确反应是当场转人工，而不是返回 502。
"""

from types import SimpleNamespace

from app import review
from app.models import ReviewTask


class FakeDB:
    """够用的假会话：记录 add 了什么、commit/rollback 各几次。

    fail 让 commit 抛异常，模拟数据库挂了；raise_on_add 模拟更极端的
    「连接都拿不到」。
    """

    def __init__(self, *, scalars=(), fail=False, raise_on_add=False, rowcount=1):
        self.added = []
        self.queue = list(scalars)
        self.fail = fail
        self.raise_on_add = raise_on_add
        self.rowcount = rowcount
        self.committed = 0
        self.rolled_back = 0
        self.statements = []

    def add(self, obj):
        if self.raise_on_add:
            raise RuntimeError("连接池没了")
        self.added.append(obj)

    async def commit(self):
        if self.fail:
            raise RuntimeError("deadlock")
        self.committed += 1

    async def rollback(self):
        self.rolled_back += 1

    async def scalar(self, statement):
        self.statements.append(statement)
        return self.queue.pop(0) if self.queue else None

    async def scalars(self, statement):
        self.statements.append(statement)
        rows = self.queue.pop(0) if self.queue else []
        return iter(rows)

    async def execute(self, statement):
        self.statements.append(statement)
        return SimpleNamespace(rowcount=self.rowcount)


def _sql(statement) -> str:
    """渲染成带字面量的 SQL。

    直接 str(statement) 里条件是 `status = :status_1`，看值看不到。
    要验「WHERE 里真的写了 status='pending'」得开 literal_binds。
    """
    return str(statement.compile(compile_kwargs={"literal_binds": True}))


# ---- enqueue ----

async def test_写入一条待审核():
    db = FakeDB()
    await review.enqueue(db, "我要投诉到 12315", "sensitive", "意图分类判定为敏感")

    assert len(db.added) == 1
    task = db.added[0]
    assert isinstance(task, ReviewTask)
    assert task.question == "我要投诉到 12315"
    assert task.category == "sensitive"
    assert task.note == "意图分类判定为敏感"
    assert db.committed == 1


async def test_备注过长时截断():
    """note 列是 String(255)，超长要在写库前切掉，不然 MySQL 直接报错。"""
    db = FakeDB()
    await review.enqueue(db, "问题", "injection", "长" * 900)
    assert len(db.added[0].note) == 255


async def test_db为None时不抛():
    """测试里大量 rag.answer(None, ...)，这种时候队列写不进去是预期的。"""
    await review.enqueue(None, "问题", "sensitive")


async def test_写库失败只回滚不抛():
    db = FakeDB(fail=True)
    await review.enqueue(db, "问题", "sensitive")
    assert db.rolled_back == 1


async def test_add就失败也不抛():
    """连 add 都能炸（连接池空了），一样不能冒到回答流程外面。"""
    db = FakeDB(raise_on_add=True)
    await review.enqueue(db, "问题", "injection")


# ---- list_pending ----

async def test_返回总数和最近几条():
    rows = [SimpleNamespace(id=2), SimpleNamespace(id=1)]
    db = FakeDB(scalars=[7, rows])
    total, items = await review.list_pending(db, limit=20)

    assert total == 7, "总数是积压量，不是这次返回的条数"
    assert [i.id for i in items] == [2, 1]


async def test_count返回None按0算():
    total, items = await review.list_pending(FakeDB(scalars=[None, []]))
    assert (total, items) == (0, [])


async def test_只查pending并按时间倒序():
    db = FakeDB(scalars=[0, []])
    await review.list_pending(db)
    sql = "\n".join(_sql(s) for s in db.statements)
    assert "review_tasks" in sql
    assert "status = 'pending'" in sql
    assert "ORDER BY review_tasks.created_at DESC" in sql


async def test_第一次标记成功():
    assert await review.mark_done(FakeDB(rowcount=1), 3) is True


async def test_重复点第二次返回False():
    """条件更新影响 0 行 = 已经被别人处理过了，界面据此提示而不是假装成功。"""
    assert await review.mark_done(FakeDB(rowcount=0), 3) is False


async def test_标记走的是条件更新():
    """不能写成「先查再改」：并发下两个人点「已处理」会都以为自己成功了。"""
    db = FakeDB(rowcount=1)
    await review.mark_done(db, 3)
    sql = _sql(db.statements[0])
    assert sql.startswith("UPDATE review_tasks")
    assert "review_tasks.status = 'pending'" in sql, sql
    assert "review_tasks.id = 3" in sql, sql

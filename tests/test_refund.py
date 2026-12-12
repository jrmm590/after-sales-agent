"""退款业务的测试：用假 db 顶掉数据库。

重点验三件事：
- 状态机：什么状态能退、超过期限不能退
- 幂等：条件更新影响 0 行就拒绝，绝不建第二笔申请
- 事务：确认时两条更新必须都成功，否则回滚，不能留半截数据
"""

from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

from app import refund
from app.models import RefundRequest


class FakeResult:
    def __init__(self, rowcount):
        self.rowcount = rowcount


class FakeDB:
    """假的数据库会话。

    scalar 按顺序吐预设的结果；execute(update) 按顺序吐预设的影响行数。
    """

    def __init__(self, scalars=(), update_rows=()):
        self.scalars = list(scalars)
        self.update_rows = list(update_rows)
        self.added = []
        self.updates = []
        self.committed = 0
        self.rolled_back = 0

    async def scalar(self, statement):
        return self.scalars.pop(0) if self.scalars else None

    async def execute(self, statement):
        self.updates.append(statement)
        return FakeResult(self.update_rows.pop(0) if self.update_rows else 1)

    def add(self, obj):
        obj.id = len(self.added) + 1  # 模拟自增主键
        self.added.append(obj)

    async def commit(self):
        self.committed += 1

    async def rollback(self):
        self.rolled_back += 1


def make_order(**overrides):
    data = dict(
        order_id="A1001",
        product="无线降噪耳机",
        amount=Decimal("299.00"),
        status="已签收",
        signed_at=datetime.now() - timedelta(days=3),
    )
    data.update(overrides)
    return SimpleNamespace(**data)


def make_request(order_id="A1001", amount=Decimal("299.00")):
    request = RefundRequest(order_id=order_id, amount=amount, reason="用户申请退款")
    request.id = 1
    return request


# ---- 状态机 ----

async def test_订单不存在():
    outcome = await refund.create_request(FakeDB(scalars=[None]), "A9999")

    assert outcome.ok is False
    assert "不存在" in outcome.message


async def test_订单号是空的():
    outcome = await refund.create_request(FakeDB(), "   ")

    assert outcome.ok is False


async def test_没签收的订单不能退():
    db = FakeDB(scalars=[make_order(status="已发货", signed_at=None)])
    outcome = await refund.create_request(db, "A1002")

    assert outcome.ok is False
    assert "已发货" in outcome.message, "得告诉用户具体是什么状态不行"
    assert db.added == [], "不该建申请"


async def test_没签收时间不能退():
    db = FakeDB(scalars=[make_order(signed_at=None)])
    outcome = await refund.create_request(db, "A1001")

    assert outcome.ok is False
    assert db.added == []


async def test_超过退货期限不能退():
    db = FakeDB(scalars=[make_order(signed_at=datetime.now() - timedelta(days=8))])
    outcome = await refund.create_request(db, "A1001")

    assert outcome.ok is False
    assert "超过" in outcome.message
    assert db.added == []


async def test_正好第七天还能退():
    """签收日 D，窗口是 D+1 到 D+7。今天正好是 D+7，边界上还能退。"""
    db = FakeDB(scalars=[make_order(signed_at=datetime.now() - timedelta(days=7))])
    outcome = await refund.create_request(db, "A1001")

    assert outcome.ok is True


# ---- 发起申请 ----

async def test_正常发起申请():
    db = FakeDB(scalars=[make_order()])
    outcome = await refund.create_request(db, "A1001", "不喜欢")

    assert outcome.ok is True
    assert outcome.request_no == "R0001"
    assert len(db.added) == 1
    assert db.added[0].order_id == "A1001"
    assert db.added[0].reason == "不喜欢"
    assert db.committed == 1
    assert "确认" in outcome.message, "必须告诉用户还要点确认"
    assert "已经退款" not in outcome.message, "申请阶段不能说已经退了"


async def test_没写原因用默认原因():
    db = FakeDB(scalars=[make_order()])
    await refund.create_request(db, "A1001")

    assert db.added[0].reason == "用户申请退款"


async def test_重复申请被条件更新挡住():
    """第二个请求抢不到（影响 0 行），绝不能建第二笔申请。"""
    db = FakeDB(scalars=[make_order()], update_rows=[0])
    outcome = await refund.create_request(db, "A1001")

    assert outcome.ok is False
    assert "不用重复申请" in outcome.message
    assert db.added == [], "抢不到就不该建申请"
    assert db.rolled_back == 1
    assert db.committed == 0


# ---- 用户确认 ----

async def test_没有待确认的申请():
    outcome = await refund.confirm(FakeDB(scalars=[None]), "A1001")

    assert outcome.ok is False
    assert "没有待确认" in outcome.message


async def test_确认成功():
    db = FakeDB(scalars=[make_request()])
    outcome = await refund.confirm(db, "A1001")

    assert outcome.ok is True
    assert len(db.updates) == 2, "申请和订单各一条更新"
    assert db.committed == 1
    assert db.rolled_back == 0
    assert "已确认" in outcome.message


async def test_重复确认被挡住():
    db = FakeDB(scalars=[make_request()], update_rows=[0])
    outcome = await refund.confirm(db, "A1001")

    assert outcome.ok is False
    assert "已经确认过" in outcome.message
    assert db.rolled_back == 1
    assert db.committed == 0


async def test_订单状态对不上就回滚():
    """申请改成功了、订单状态却对不上——半截数据不能留下。"""
    db = FakeDB(scalars=[make_request()], update_rows=[1, 0])
    outcome = await refund.confirm(db, "A1001")

    assert outcome.ok is False
    assert db.rolled_back == 1
    assert db.committed == 0, "必须回滚，不能留下半截数据"

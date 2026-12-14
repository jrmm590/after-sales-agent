"""退款业务的测试：用假 db 顶掉数据库。

重点验四件事：
- 状态机：什么状态能退、超过期限不能退
- 幂等：条件更新影响 0 行就拒绝，绝不建第二笔申请
- 事务：确认时两条更新必须都成功，否则回滚，不能留半截数据
- 归属：订单不是当前用户的，一律当「不存在」处理
"""

from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

from app import refund
from app.models import RefundRequest

USER = "u1001"
OTHER = "u1002"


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
        self.statements = []
        self.committed = 0
        self.rolled_back = 0

    async def scalar(self, statement):
        self.statements.append(statement)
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


def sql_of(statement) -> str:
    """渲染成带字面量的 SQL，默认的 str() 里条件是 :user_id_1 这种占位符。"""
    return str(statement.compile(compile_kwargs={"literal_binds": True}))


def make_order(**overrides):
    data = dict(
        order_id="A1001",
        user_id=USER,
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
    outcome = await refund.create_request(FakeDB(scalars=[None]), "A9999", user_id=USER)

    assert outcome.ok is False
    assert "不存在" in outcome.message


async def test_订单号是空的():
    outcome = await refund.create_request(FakeDB(), "   ", user_id=USER)

    assert outcome.ok is False


async def test_没签收的订单不能退():
    db = FakeDB(scalars=[make_order(status="已发货", signed_at=None)])
    outcome = await refund.create_request(db, "A1002", user_id=USER)

    assert outcome.ok is False
    assert "已发货" in outcome.message, "得告诉用户具体是什么状态不行"
    assert db.added == [], "不该建申请"


async def test_没签收时间不能退():
    db = FakeDB(scalars=[make_order(signed_at=None)])
    outcome = await refund.create_request(db, "A1001", user_id=USER)

    assert outcome.ok is False
    assert db.added == []


async def test_超过退货期限不能退():
    db = FakeDB(scalars=[make_order(signed_at=datetime.now() - timedelta(days=8))])
    outcome = await refund.create_request(db, "A1001", user_id=USER)

    assert outcome.ok is False
    assert "超过" in outcome.message
    assert db.added == []


async def test_正好第七天还能退():
    """签收日 D，窗口是 D+1 到 D+7。今天正好是 D+7，边界上还能退。"""
    db = FakeDB(scalars=[make_order(signed_at=datetime.now() - timedelta(days=7))])
    outcome = await refund.create_request(db, "A1001", user_id=USER)

    assert outcome.ok is True


# ---- 发起申请 ----

async def test_正常发起申请():
    db = FakeDB(scalars=[make_order()])
    outcome = await refund.create_request(db, "A1001", "不喜欢", user_id=USER)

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
    await refund.create_request(db, "A1001", user_id=USER)

    assert db.added[0].reason == "用户申请退款"


async def test_重复申请被条件更新挡住():
    """第二个请求抢不到（影响 0 行），绝不能建第二笔申请。"""
    db = FakeDB(scalars=[make_order()], update_rows=[0])
    outcome = await refund.create_request(db, "A1001", user_id=USER)

    assert outcome.ok is False
    assert "不用重复申请" in outcome.message
    assert db.added == [], "抢不到就不该建申请"
    assert db.rolled_back == 1
    assert db.committed == 0


# ---- 归属校验 ----

async def test_未登录不能发起申请():
    """fail-closed：没登录态不是「跳过校验」，是直接拒绝。"""
    db = FakeDB(scalars=[make_order()])
    outcome = await refund.create_request(db, "A1001", user_id="")

    assert outcome.ok is False
    assert "未登录" in outcome.message
    assert db.statements == [], "没登录就不该去查库"
    assert db.added == []


async def test_查订单带归属条件():
    """归属是查询条件的一部分，不是查出来再比一下。"""
    db = FakeDB(scalars=[make_order()])
    await refund.create_request(db, "A1001", user_id=OTHER)

    assert f"orders.user_id = '{OTHER}'" in sql_of(db.statements[0])


async def test_条件更新也带归属():
    """查完之后订单被转走也拦得住：改状态的那条语句同样要匹配归属。"""
    db = FakeDB(scalars=[make_order()])
    await refund.create_request(db, "A1001", user_id=USER)

    assert f"orders.user_id = '{USER}'" in sql_of(db.updates[0])


async def test_别人的订单说成不存在():
    """不能说「这单不是你的」——那等于替别人确认了这个订单号真实存在。"""
    db = FakeDB(scalars=[None])
    outcome = await refund.create_request(db, "A1001", user_id=OTHER)

    assert outcome.ok is False
    assert "不存在" in outcome.message
    assert "不是你的" not in outcome.message
    assert "无权" not in outcome.message
    assert db.added == []


async def test_未登录不能确认退款():
    db = FakeDB(scalars=[make_order(), make_request()])
    outcome = await refund.confirm(db, "A1001", user_id="")

    assert outcome.ok is False
    assert "未登录" in outcome.message
    assert db.updates == [], "没登录就不该改任何状态"


async def test_确认退款也校验归属():
    """光有订单号（和管理令牌）就能退别人的单，是资损事故。"""
    db = FakeDB(scalars=[None])
    outcome = await refund.confirm(db, "A1001", user_id=OTHER)

    assert outcome.ok is False
    assert "不存在" in outcome.message
    assert db.updates == []
    assert db.committed == 0


# ---- 用户确认 ----

async def test_没有待确认的申请():
    outcome = await refund.confirm(
        FakeDB(scalars=[make_order(), None]), "A1001", user_id=USER
    )

    assert outcome.ok is False
    assert "没有待确认" in outcome.message


async def test_确认成功():
    db = FakeDB(scalars=[make_order(), make_request()])
    outcome = await refund.confirm(db, "A1001", user_id=USER)

    assert outcome.ok is True
    assert len(db.updates) == 2, "申请和订单各一条更新"
    assert db.committed == 1
    assert db.rolled_back == 0
    assert "已确认" in outcome.message


async def test_重复确认被挡住():
    db = FakeDB(scalars=[make_order(), make_request()], update_rows=[0])
    outcome = await refund.confirm(db, "A1001", user_id=USER)

    assert outcome.ok is False
    assert "已经确认过" in outcome.message
    assert db.rolled_back == 1
    assert db.committed == 0


async def test_订单状态对不上就回滚():
    """申请改成功了、订单状态却对不上——半截数据不能留下。"""
    db = FakeDB(scalars=[make_order(), make_request()], update_rows=[1, 0])
    outcome = await refund.confirm(db, "A1001", user_id=USER)

    assert outcome.ok is False
    assert db.rolled_back == 1
    assert db.committed == 0, "必须回滚，不能留下半截数据"

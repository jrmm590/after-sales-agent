"""工具层的测试：用假 db 顶掉数据库。

重点验「失败不抛异常」——工具一旦抛异常，整个请求就 500 了。
另外验归属：工具查的是「当前用户的订单」，不是「这个订单号对应的订单」。
"""

from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace

from langchain_core.tools import tool

from app import tools

USER = "u1001"
OTHER = "u1002"


class FakeDB:
    """假的数据库会话：不管传什么查询语句，都返回预设的那一行。"""

    def __init__(self, row=None):
        self.row = row
        self.queries = 0
        self.statements = []

    async def scalar(self, statement):
        self.queries += 1
        self.statements.append(statement)
        return self.row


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
        carrier="顺丰速运",
        tracking_no="SF1234567890",
        logistics_note="已签收，本人签收",
        signed_at=datetime(2026, 12, 9, 10, 30),
    )
    data.update(overrides)
    return SimpleNamespace(**data)


# ---- query_order ----

async def test_查到订单返回文字():
    table = tools.build_tools(FakeDB(make_order()), USER)
    result = await table["query_order"].ainvoke({"order_id": "A1001"})

    assert "无线降噪耳机" in result
    assert "299.00" in result
    assert "已签收" in result
    assert "顺丰速运" in result
    assert "2026-12-09 10:30" in result


async def test_订单号的大小写和空格会被忽略():
    """用户手打订单号不可能那么干净。"""
    table = tools.build_tools(FakeDB(make_order()), USER)
    result = await table["query_order"].ainvoke({"order_id": "  a1001 "})

    assert "无线降噪耳机" in result


async def test_订单不存在返回错误文字():
    table = tools.build_tools(FakeDB(None), USER)
    result = await table["query_order"].ainvoke({"order_id": "A9999"})

    assert result.startswith("错误：")
    assert "A9999" in result


async def test_订单号是空的不去查库():
    db = FakeDB(make_order())
    table = tools.build_tools(db, USER)
    result = await table["query_order"].ainvoke({"order_id": "   "})

    assert result.startswith("错误：")
    assert db.queries == 0, "订单号是空的还去查库，就是白跑一趟"


async def test_没发货的订单不编物流信息():
    """资料里没有的字段就空着，别让模型以为「物流：None」是条信息。"""
    table = tools.build_tools(
        FakeDB(
            make_order(
                status="待发货",
                carrier=None,
                tracking_no=None,
                logistics_note=None,
                signed_at=None,
            )
        ),
        USER,
    )
    result = await table["query_order"].ainvoke({"order_id": "A1003"})

    assert "待发货" in result
    assert "物流" not in result
    assert "签收时间" not in result


# ---- 归属校验 ----

async def test_查订单带归属条件():
    """归属必须写进查询条件，不能查出来再比——后者多查一次还容易漏。"""
    db = FakeDB(make_order())
    table = tools.build_tools(db, OTHER)
    await table["query_order"].ainvoke({"order_id": "A1001"})

    assert f"orders.user_id = '{OTHER}'" in sql_of(db.statements[0])


async def test_未登录查不了订单():
    """fail-closed：没登录态不是「不过滤」，是直接不查。"""
    db = FakeDB(make_order())
    table = tools.build_tools(db, "")
    result = await table["query_order"].ainvoke({"order_id": "A1001"})

    assert result.startswith("错误：")
    assert "未登录" in result
    assert db.queries == 0


async def test_别人的订单说成不存在():
    """模型拿到的是「不存在」，它就会照着跟用户说查不到——
    说成「不是你的」等于替别人确认了订单号是真的。"""
    table = tools.build_tools(FakeDB(None), OTHER)
    result = await table["query_order"].ainvoke({"order_id": "A1001"})

    assert "不存在" in result
    assert "不是你的" not in result
    assert "无权" not in result


async def test_未登录发不了退款():
    table = tools.build_tools(FakeDB(make_order()), "")
    result = await table["apply_refund"].ainvoke({"order_id": "A1001"})

    assert result.startswith("错误：")
    assert "未登录" in result


async def test_退款申请带上当前用户(monkeypatch):
    """工具不能自己决定用户是谁，得把接口层给的 user_id 传下去。"""
    seen = {}

    async def fake_create(db, order_id, reason="", user_id=""):
        seen["user_id"] = user_id
        return tools.refund.RefundOutcome(True, "已发起申请", "R0001")

    monkeypatch.setattr(tools.refund, "create_request", fake_create)
    table = tools.build_tools(FakeDB(), OTHER)
    await table["apply_refund"].ainvoke({"order_id": "A1001"})

    assert seen["user_id"] == OTHER


# ---- execute：兜底 ----

async def test_模型调了不存在的工具():
    result = await tools.execute("delete_order", {}, {"query_order": object()})

    assert "没有名为 delete_order 的工具" in result
    assert "query_order" in result, "得告诉模型有哪些工具可用"


async def test_参数不合法返回错误不抛():
    @tool
    async def query_order(order_id: str) -> str:
        """测试用工具。"""
        return order_id

    result = await tools.execute(
        "query_order", {"order_id": 123}, {"query_order": query_order}
    )

    assert result.startswith("错误：参数不合法")


async def test_只读工具失败会重试一次():
    calls = {"n": 0}

    class Flaky:
        async def ainvoke(self, args):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("数据库连接抖了")
            return "查到了"

    result = await tools.execute("query_order", {}, {"query_order": Flaky()})

    assert calls["n"] == 2, "只读工具失败应该重试一次"
    assert result == "查到了"


async def test_只读工具两次都失败就返回错误文字():
    calls = {"n": 0}

    class Broken:
        async def ainvoke(self, args):
            calls["n"] += 1
            raise RuntimeError("数据库彻底挂了")

    result = await tools.execute("query_order", {}, {"query_order": Broken()})

    assert calls["n"] == 2
    assert result.startswith("错误：")
    assert "人工客服" in result


async def test_写工具不重试():
    """写操作重试一次就可能退两笔款，所以只能试一次。"""
    calls = {"n": 0}

    class Broken:
        async def ainvoke(self, args):
            calls["n"] += 1
            raise RuntimeError("炸了")

    result = await tools.execute("apply_refund", {}, {"apply_refund": Broken()})

    assert calls["n"] == 1, "写工具绝不能自动重试"
    assert result.startswith("错误：")


# ---- apply_refund ----

async def test_apply_refund_不在可重试名单里():
    """它会建申请、改订单状态，是写工具。"""
    assert "apply_refund" not in tools.RETRYABLE
    assert "query_order" in tools.RETRYABLE


async def test_apply_refund_把业务结果原样交给模型(monkeypatch):
    """业务上不能退不是「错误」，是正常结果，别包装成「错误：」。"""

    async def fake_create(db, order_id, reason="", user_id=""):
        return tools.refund.RefundOutcome(
            True, "已为订单 A1001 发起退款申请（单号 R0001）", "R0001"
        )

    monkeypatch.setattr(tools.refund, "create_request", fake_create)
    table = tools.build_tools(FakeDB(), USER)
    result = await table["apply_refund"].ainvoke({"order_id": "A1001"})

    assert not result.startswith("错误：")
    assert "R0001" in result

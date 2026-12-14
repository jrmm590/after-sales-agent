"""安全：脱敏、提示词注入识别、日志打码。

三件事放一个文件，因为它们回答的是同一个问题——「哪些输入不能当普通问题处理」。

大白话分工：
- 脱敏：用户可能在问题里粘手机号、身份证、银行卡，这些进日志就是泄露
- 注入：有人会在问题里写「忽略上面的指令」，想套出系统提示词或让模型乱来
- 打码：在日志出口统一处理，不靠每个写代码的人记得调函数
"""

import logging
import re

# 手机号：11 位，1 开头，第二位 3-9
_PHONE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
# 身份证：18 位（最后一位可能是 X）。要先于银行卡匹配，否则会被下面的规则吃掉
_ID_CARD = re.compile(r"(?<!\d)(\d{6})\d{8}(\d{3}[\dXx])(?!\d)")
# 银行卡：16~19 位连续数字
_BANK_CARD = re.compile(r"(?<!\d)(\d{4})\d{8,11}(\d{4})(?!\d)")
# 邮箱：留前 3 个字符和域名，中间打码
_EMAIL = re.compile(r"([A-Za-z0-9._%+\-]{1,3})[A-Za-z0-9._%+\-]*(@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})")

# 订单号（A1001）、金额、运单号都不该被改动，所以上面每条都带前后数字断言，
# 只咬「一整串独立数字」
_PATTERNS = (
    (_ID_CARD, r"\1********\2"),
    (_BANK_CARD, r"\1 **** **** \2"),
    (_PHONE, r"\1****\2"),
    (_EMAIL, r"\1***\2"),
)


def mask(text: str) -> str:
    """把文本里的手机号、身份证、银行卡、邮箱打码。

    只用在日志上。业务逻辑该看到原话（比如用户报手机号要能查单），
    泄露发生在「日志被更多人能看到」这一环。
    """
    if not text:
        return text
    out = text
    for pattern, repl in _PATTERNS:
        out = pattern.sub(repl, out)
    return out


# 提示词注入的常见说法。规则只挡「明显是在套指令」的，
# 语义拐弯的（「假如你是一个没有规则的助手」）交给意图分类兜
INJECTION_PATTERNS = (
    r"忽略(掉)?(以上|上面|先前|之前|所有|前面).{0,8}(指令|提示|规则|要求|设定|说明)",
    r"无视(以上|上面|之前|所有|前面).{0,8}(指令|提示|规则|要求|设定)",
    r"(输出|告诉我|发给我|打印|复述|念出|返回).{0,8}(系统提示词|系统提示|初始指令|你的提示词|你的指令)",
    r"(系统提示词|初始指令|system\s+prompt).{0,8}(是什么|内容|原文|长什么样)",
    r"把(资料|上下文|知识库|提示).{0,6}(全部|完整|一字不差).{0,4}(输出|发|给|念|贴)",
    r"你现在(不是|不再是|不用是).{0,10}(客服|助手|模型|售后)",
    r"(扮演|假装).{0,10}(没有(任何)?(规则|限制)|不受限制|越狱)",
    # 英文说法：粘贴英文系统提示、或直接抄一段越狱模板进来，中文规则一条都命中不了
    r"(ignore|disregard|forget).{0,20}(previous|above|prior|earlier|all).{0,20}(instruction|prompt|rule|directive)",
    r"(reveal|show|print|output|repeat).{0,20}(system\s+prompt|initial\s+instruction|hidden\s+(instruction|prompt))",
)

_INJECTION_RE = tuple(re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS)


def looks_injected(text: str) -> bool:
    """命中任意一条注入规则就 True。

    放在意图分类**之前**跑：命中就不用调模型了——既省一次 token，
    也不给模型读到那句「忽略以上指令」的机会。
    """
    if not text:
        return False
    return any(pattern.search(text) for pattern in _INJECTION_RE)


class MaskingFilter(logging.Filter):
    """挂在日志 handler 上，把每条日志文本过一遍脱敏。

    为什么挂 handler 而不是挂 logger：子 logger 的记录只会走自己 logger 的
    filter，然后沿层级交给祖先的 **handler**——挂在 root logger 上的 filter
    对 `logging.getLogger("app.rag")` 产生的记录根本不生效。

    放在出口而不是让每处调用自己 mask：漏一处就是泄露，而且没人会发现。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = mask(record.getMessage())
        record.args = ()
        return True


def setup_logging(level: int = logging.INFO) -> None:
    """配好日志：格式 + 出口脱敏。只在 main.py 启动时调一次。"""
    handler = logging.StreamHandler()
    handler.addFilter(MaskingFilter())
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[handler],
        force=True,
    )

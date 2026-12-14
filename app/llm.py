"""大模型：整个项目只有这个文件 import 模型 SDK。

换模型、换服务商（DeepSeek → 通义 → 本地 vLLM），只改这一个文件。
工具定义用的是 LangChain 的通用协议（langchain_core.tools），跟服务商无关，
所以 tools.py / agent.py 里 import 它不会把换模型这件事变复杂。

为什么用 LangChain 而不是自己拼 HTTP：
- ChatDeepSeek 把重试、超时、函数调用这些标准件都封好了
- with_structured_output 让模型直接吐出 Pydantic 对象，省掉手写 JSON 解析
"""

import logging
from functools import lru_cache
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

# 前端只按纯文本显示（white-space: pre-wrap），markdown 符号会原样露出来。
# 所以格式规则必须写死，而且两个提示词共用这一份——写两遍迟早走样。
ANSWER_FORMAT = """回答格式（必须遵守）：
1. 纯文本。不要用 markdown：不要 **加粗**、不要 # 标题、不要用 - 或 * 开头做列表。
2. 要分点就用「1. 2. 3.」，每点一行；段落之间空一行，别连着写一大段。
3. 引用依据用【章节名】，紧跟在它支撑的那句话末尾，不要单独占一行。
4. 不要 emoji，不要「~」「啦」「哟」这类语气词，结尾不要加「还有什么可以帮您」之类的寒暄。
5. 先说结论，再说怎么办。一句话说清就不写两句。
6. 天数、金额、时间写具体数字，不要写「几天」「很快」。"""

# 长对话里 system prompt 早就被历史挤到注意力范围外了，规则不重申，
# 模型就会照着历史里旧回答的格式写——旧回答什么格式都有，越聊越乱。
FORMAT_REMINDER = "提醒：纯文本回答，不要 markdown，不要语气词和结尾寒暄，先说结论。"

SYSTEM_PROMPT = f"""你是电商售后客服助手。你只能根据【资料】回答用户问题。

必须遵守：
1. 只使用【资料】里写明的内容。资料里没有的条款、时限、金额，一律不许编。
2. 回答里每个结论后面用【章节名】标出依据，章节名必须来自【资料】。
3. 如果【资料】不足以回答问题，把 sufficient 设为 false，answer 留空。
4. 语气简洁、口语化，像真人客服，不要写「根据上述资料」这类废话。
5. 用中文回答。

{ANSWER_FORMAT}"""


class LLMNotConfigured(RuntimeError):
    """.env 里没填 DEEPSEEK_API_KEY。"""


@lru_cache(maxsize=1)
def get_chat_model() -> ChatDeepSeek:
    """拿到模型实例，整个进程只建一次。

    temperature=0：售后政策这种事要的是「照着资料说」，不要模型发挥创意。
    """
    settings = get_settings()
    if not settings.llm_configured:
        raise LLMNotConfigured("没配置大模型 key。请在 .env 里填 DEEPSEEK_API_KEY=你的key")

    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=0,
        timeout=30,     # 超过 30 秒还没回就当失败
        max_retries=2,  # 网络抖动自动重试两次
        # DeepSeek 只支持 chat/completions。不显式关掉的话，
        # LangChain 可能按模型名猜成 Responses API，请求直接 404
        use_responses_api=False,
    )


def get_structured_model(schema: type[BaseModel]):
    """返回一个「输出必为 schema 对象」的模型。

    method="function_calling"：DeepSeek 支持函数调用，不支持 OpenAI 的
    strict json_schema，所以走函数调用这条路最稳。
    """
    return get_chat_model().with_structured_output(schema, method="function_calling")


async def call_structured(
    model: Any, messages: list[BaseMessage], *, what: str, attempts: int = 2
) -> Any | None:
    """调一次结构化输出，把「模型返回了但没法用」这一类失败收在一处。

    只挡两种，它们都是抖动而不是「资料不够」，所以值得重试：

    - **返回 None**：模型压根没吐那个函数。LangChain 这时**不抛异常**，
      直接给你个 None——所以它躲得过 try/except，会在后面取值时炸成 AttributeError。
    - **抛 ValidationError**：吐了函数但字段不对，比如该给数组它给了 null。

    挡下之后返回 None，由调用方决定降级成什么。不在这里替它们决定，因为三处答案
    不一样：回答模型降级成拒答、重排降级成 BM25 顺序、意图分类降级成 knowledge。

    网络错误和没配 key 一律往外抛，**绝不吞成 None**：吞了就把「服务坏了」
    伪装成「这个问题我答不了」，用户会一直换问法试，而怎么试都是错。
    """
    for attempt in range(1, attempts + 1):
        try:
            result = await model.ainvoke(messages)
        except ValidationError:
            logger.warning("%s 吐了函数但字段不合法（第 %d/%d 次）", what, attempt, attempts)
            continue

        if result is not None:
            return result
        logger.warning("%s 没吐那个函数（第 %d/%d 次）", what, attempt, attempts)

    return None


def get_tool_model(tools: list[BaseTool]):
    """返回一个「能调工具」的模型。

    工具表每次请求都在变（要带上这次请求的 db 连接），所以不缓存。
    """
    return get_chat_model().bind_tools(tools)


def build_messages(question: str, context: str) -> list[BaseMessage]:
    """把「资料 + 问题」拼成一次模型调用要发的消息。"""
    return [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(f"【资料】\n{context}\n\n【用户问题】\n{question}"),
    ]

"""大模型：整个项目只有这个文件 import 模型 SDK。

换模型、换服务商（DeepSeek → 通义 → 本地 vLLM），只改这一个文件。
工具定义用的是 LangChain 的通用协议（langchain_core.tools），跟服务商无关，
所以 tools.py / agent.py 里 import 它不会把换模型这件事变复杂。

为什么用 LangChain 而不是自己拼 HTTP：
- ChatDeepSeek 把重试、超时、函数调用这些标准件都封好了
- with_structured_output 让模型直接吐出 Pydantic 对象，省掉手写 JSON 解析
"""

from functools import lru_cache

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel

from app.config import get_settings

SYSTEM_PROMPT = """你是电商售后客服助手。你只能根据【资料】回答用户问题。

必须遵守：
1. 只使用【资料】里写明的内容。资料里没有的条款、时限、金额，一律不许编。
2. 回答里每个结论后面用【章节名】标出依据，章节名必须来自【资料】。
3. 如果【资料】不足以回答问题，把 sufficient 设为 false，answer 留空。
4. 语气简洁、口语化，像真人客服，不要写「根据上述资料」这类废话。
5. 用中文回答。"""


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

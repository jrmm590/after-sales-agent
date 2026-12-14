"""配置：会变的东西都从 .env 读，代码里只留默认值。

改密码、换模型、换缓存时长，都只动 .env，不动代码。
"""

from functools import lru_cache
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """读 .env。字段名不区分大小写：MYSQL_HOST 对应 mysql_host。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 数据库
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_db: str = "after_sales"

    # 大模型。key 留空时检索接口照常能用，只有回答接口会报 503
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com/v1"

    # 检索索引在内存里缓存多少秒
    kb_index_ttl_seconds: int = 300

    # 宽召回：给重排多少候选块。知识库只有 10 块，所以直接全给。
    # 知识库涨到几百块后这个数要调小，不然每次都要把一大堆资料塞给重排
    kb_recall_k: int = 10

    # 关掉重排就退回「BM25 排序直接取前几块」，用来对比效果
    rerank_enabled: bool = True

    # 管理令牌：确认退款、看人工审核队列这两个接口要带。
    # 留空 = 接口一律 403（fail-closed）。宁可演示时点不动，也不能默认谁都能退款——
    # 「没配就等于不校验」是最常见的事故来源
    admin_token: str = ""

    @property
    def admin_token_configured(self) -> bool:
        return bool(self.admin_token.strip())

    @property
    def database_url(self) -> str:
        """mysql+aiomysql://用户:密码@主机:端口/库名?charset=utf8mb4

        密码里可能有 @ / ? 这类字符，直接拼进 URL 会把地址解析错，
        所以用 quote_plus 转义一下。
        """
        pwd = quote_plus(self.mysql_password)
        return (
            f"mysql+aiomysql://{self.mysql_user}:{pwd}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_db}?charset=utf8mb4"
        )

    @property
    def llm_configured(self) -> bool:
        return bool(self.deepseek_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """整个进程只解析一次 .env。"""
    return Settings()

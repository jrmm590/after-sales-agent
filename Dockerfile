FROM python:3.12-slim

# pip 装 uv 走镜像；uv 装依赖用 pyproject.toml 里配的同一个镜像
ENV PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple/ \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 依赖单独一层：只改代码时这层走缓存，不用重新装一遍
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv && uv sync --frozen --no-dev

COPY app ./app
COPY static ./static
COPY data ./data

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

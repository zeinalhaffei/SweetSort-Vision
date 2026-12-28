FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

RUN python -m pip install --no-cache-dir \
    torch==2.14.1 torchvision==0.29.1 \
    --index-url ${TORCH_INDEX_URL}

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --no-cache-dir . && \
    python -m pip check

COPY tests ./tests

CMD ["python", "-m", "sweetsort.inference.predict_video", "--help"]

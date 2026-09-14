# syntax=docker/dockerfile:1.4

FROM python:3.11-slim AS tslib

WORKDIR /workspace

ARG http_proxy
ARG https_proxy

ENV http_proxy=${http_proxy}
ENV https_proxy=${https_proxy}
ENV PYTHONPATH=/workspace/Time-Series-Library:$PYTHONPATH

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch --index-url https://download.pytorch.org/whl/cu132

RUN pip freeze | grep -i '^torch==' > /tmp/constraints.txt

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt -r requirements.txt

COPY . .

CMD ["bash"]
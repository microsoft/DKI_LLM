FROM python:3.13-slim-bookworm@sha256:2f2e5a876c71a6757f55ec57f2add0225ddaf01c802a33fcc29073943f94d907

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get -o Acquire::Check-Valid-Until=false update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        tmux \
    && rm -rf /var/lib/apt/lists/*

COPY workspace/ /home/user/workspace/

RUN pip install --no-cache-dir setuptools \
    && pip install --no-cache-dir -r /home/user/workspace/pysad/requirements.txt \
    && pip install --no-deps --no-build-isolation --editable /home/user/workspace/pysad \
    && useradd --create-home --shell /bin/bash agent \
    && install -d -o agent -g agent /home/user/test-tmp \
    && chown -R agent:agent /home/user/workspace/pysad /home/user/workspace/app \
    && chmod -R a-w /home/user/workspace/workload

ENV WORKSPACE=/home/user/workspace \
    PERFRACE_TMPDIR=/home/user/test-tmp

USER agent
WORKDIR /home/user/workspace

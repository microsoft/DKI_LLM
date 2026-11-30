FROM rust:1.96.0-slim-bookworm@sha256:4732ca96fd086cb9be682050c3f0176288eebaac2b80aa2bcefccfaf198e1950

RUN apt-get update && apt-get install -y --no-install-recommends \
    bc \
    build-essential \
    git \
    linux-perf \
    python3 \
    && rm -rf /var/lib/apt/lists/*

RUN cargo install flamegraph samply \
    && ln -s /usr/local/cargo/bin/flamegraph /usr/local/bin/flamegraph \
    && ln -s /usr/local/cargo/bin/samply /usr/local/bin/samply

COPY workspace/ /home/user/workspace/

WORKDIR /home/user/workspace/eucalypt
RUN cargo build --release \
    && useradd --create-home --shell /bin/bash agent \
    && chown -R agent:agent /home/user/workspace/eucalypt \
    && chmod -R a-w /home/user/workspace/workload

RUN apt-get -o Acquire::Check-Valid-Until=false update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        tmux \
    && rm -rf /var/lib/apt/lists/*

USER agent
WORKDIR /home/user/workspace

# CI-агент Jenkins: LTS + стабильный Rust-тулчейн + docker CLI.
FROM jenkins/jenkins:lts

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git gnupg \
    build-essential pkg-config \
    libxcb-shape0-dev libxcb-xfixes0-dev libxcb1-dev libxkbcommon-dev \
    libasound2-dev libpulse-dev libwayland-dev \
    libegl1-mesa-dev libgl1-mesa-dev \
    libx11-dev libxcursor-dev libxi-dev libxrandr-dev libxinerama-dev \
    libxxf86vm-dev libdrm-dev libssl-dev \
    docker.io \
    && rm -rf /var/lib/apt/lists/*

RUN git config --system --add safe.directory '*'

ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo
RUN mkdir -p /opt/rustup /opt/cargo && chown -R jenkins:jenkins /opt/rustup /opt/cargo

USER jenkins
ENV PATH="/opt/cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain stable \
    && rustup component add clippy rustfmt \
    && cargo --version && rustc --version

# Плагины пайплайна: в jenkins/jenkins:lts 2.5xx ничего не бандлится.
RUN jenkins-plugin-cli --plugin-version-retries.count 3 \
        --plugins git workflow-aggregator credentials-binding \
                  pipeline-utility-steps timestamper

FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca AS dependencies

ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1
WORKDIR /opt/inkling
# Compiled upstream for CPython 3.12, CUDA 12, Torch 2.10 with its C++11 ABI.
RUN python -c "import torch,sys; assert sys.version_info[:2] == (3,12) and torch.__version__.split('+')[0] == '2.10.0' and torch.compiled_with_cxx11_abi()" && \
    python -m pip install --no-cache-dir --no-deps \
    'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl#sha256=8e81f8c76435ad31aa41edc6c0c9d26de971a293b190183d2816da71547614d7'
RUN python -m pip install --no-cache-dir \
    'transformers==5.24.0' 'accelerate==1.15.0' 'llguidance==1.9.1' 'duckdb==1.4.4' \
    'pyarrow==23.0.1' 'safetensors==0.8.0' 'einops==0.8.2' 'matplotlib==3.11.2' 'scipy==1.18.1'
RUN apt-get update && apt-get install --no-install-recommends -y git ripgrep curl ca-certificates g++ && \
    curl -fsSL https://github.com/jj-vcs/jj/releases/download/v0.35.0/jj-v0.35.0-x86_64-unknown-linux-musl.tar.gz -o /tmp/jj.tgz && \
    echo '9967a240e3294a0bce4444c55d40a35b70af44c69b558689aced95e4e497cef2  /tmp/jj.tgz' | sha256sum -c - && \
    tar -C /usr/local/bin -xzf /tmp/jj.tgz ./jj && jj --version && rm -rf /var/lib/apt/lists/* /tmp/jj.tgz

FROM dependencies
COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /bin/uv

ENV TRANSFORMERS_NO_TORCHVISION=1 \
    TRANSFORMERS_NO_TF=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_XET_HIGH_PERFORMANCE=1 \
    PYTHONPATH=/opt/portia/scripts \
    PORTIA_REQUIRE_CAUSAL_CONV1D=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    TORCHINDUCTOR_CACHE_DIR=/workspace/.inductor_cache \
    TRITON_CACHE_DIR=/workspace/.triton_cache

# Pre-bake openssh-server + tini so dstack-runner starts immediately with zero runtime apt-get.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y openssh-server tini && \
    mkdir -p /var/run/sshd /tmp/portia_blobs && \
    rm -rf /var/lib/apt/lists/*

RUN UV_COMPILE_BYTECODE=1 uv pip install --system --break-system-packages --no-cache \
    'fastapi>=0.115.0,<1.0' \
    'uvicorn>=0.34.0,<1.0' \
    'cachetools>=5.5.0,<9.0' \
    'httpx>=0.27.0,<1.0'

WORKDIR /opt/portia
COPY scripts /opt/portia/scripts
COPY deploy/inkling_worker/verify_env.py /opt/portia/deploy/verify_env.py

# Build-time H=0 gate: fail closed if imports, ABI, or 48-visit Split-LSE/ShortConv self-test fail!
RUN python /opt/portia/deploy/verify_env.py --imports && \
    python /opt/portia/scripts/portia_inkling_stdio_worker.py --self-test

ARG SOURCE_REVISION=dev
RUN printf "%s\n" "$SOURCE_REVISION" > /opt/portia/REVISION
LABEL org.opencontainers.image.source="https://github.com/inanna-malick/portia" \
      org.opencontainers.image.title="portia-inkling-worker" \
      org.opencontainers.image.revision="$SOURCE_REVISION"

EXPOSE 18880
HEALTHCHECK --interval=10s --timeout=5s --start-period=300s --retries=6 \
    CMD curl -fsS http://127.0.0.1:18880/health >/dev/null || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "python", "/opt/portia/scripts/portia_inkling_stdio_worker.py"]
CMD ["--http-host", "0.0.0.0", "--http-port", "18880"]

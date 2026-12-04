set shell := ["bash", "-euo", "pipefail", "-c"]

image := env_var_or_default("PORTIA_INKLING_IMAGE", "ghcr.io/inanna-malick/portia-inkling-worker:latest")
worker_url := env_var_or_default("PORTIA_WORKER_URL", "http://127.0.0.1:18880")
dstack_bin := env_var_or_default("DSTACK_BIN", "scratch/.venv-dstack/bin/dstack")
dstack_cfg := "deploy/inkling_worker/inkling-h200.dstack.yml"

# Build immutable portia-inkling-worker image locally (reusing cached CUDA/PyTorch dependencies stage)
docker-build:
    docker build \
        -f deploy/inkling_worker/Dockerfile \
        --build-arg SOURCE_REVISION="$(git rev-parse --short HEAD)" \
        -t "{{image}}" \
        .

# Run verify_env.py --cuda and 48-visit --self-test inside the container on a NixOS NVIDIA host
docker-self-test-gpu:
    NV_LIB_DIR="$(dirname "$(readlink -f /run/opengl-driver/lib/libcuda.so.1)")" && \
    docker run --rm --entrypoint python \
        --device /dev/nvidia0 \
        --device /dev/nvidiactl \
        --device /dev/nvidia-uvm \
        --device /dev/nvidia-uvm-tools \
        --device /dev/nvidia-modeset \
        -v "$NV_LIB_DIR:/usr/local/nvidia/lib64:ro" \
        "{{image}}" /opt/portia/deploy/verify_env.py --cuda && \
    docker run --rm \
        --device /dev/nvidia0 \
        --device /dev/nvidiactl \
        --device /dev/nvidia-uvm \
        --device /dev/nvidia-uvm-tools \
        --device /dev/nvidia-modeset \
        -v "$NV_LIB_DIR:/usr/local/nvidia/lib64:ro" \
        "{{image}}" --self-test

# Provision H200 worker with port forwarding to localhost:18880 (keep attached; do not pass -d/--detach)
h200-up:
    env -u PYTHONPATH "{{dstack_bin}}" apply -y -f "{{dstack_cfg}}"

# Tear down the portia-inkling-h200 dstack run immediately ($0/hr idle guarantee)
h200-down:
    env -u PYTHONPATH "{{dstack_bin}}" stop -y portia-inkling-h200

# Refresh the active worker lease via POST /lease/heartbeat (GET /health does not extend idle lease)
heartbeat:
    curl -fsS -X POST "{{worker_url}}/lease/heartbeat" | python3 -m json.tool

# Verify resident HTTP daemon health and run 10-habitat Hippocratic KL preflight over /lab/hippocratic
preflight *ARGS:
    curl -fsS "{{worker_url}}/health" | python3 -m json.tool
    nix-shell --run "cargo run --release --no-default-features -p portia-cli -- inkling hippocratic-preflight --worker-url '{{worker_url}}' {{ARGS}}"

# Run containerized DeepSWE v1.1 Canary-5 suite against the resident HTTP Inkling worker
canary5 *ARGS:
    nix-shell --run "cargo run --release -p portia-lab -- gym --suite canary5 --worker-url '{{worker_url}}' {{ARGS}}"

# Run the Rust and Python test graph on swarm-01, or pass Buck test labels and flags
[positional-arguments]
buck-test *args='//...':
    swarm-build --disk-growth-gib "${GROWTH_GIB:-32}" -- scripts/buck2/worker -- scripts/buck2/run test "$@"

# Run a filtered Rust or Python suite on the worker without downloading its test binary
[positional-arguments]
buck-case target filter *args:
    just buck-test --print-passing-details "$1" -- --test-arg "${@:2}"

# Run every Python unittest suite on the project worker
buck-python:
    just buck-test //:python

# Build the 22 libraries and five executables on swarm-01, or pass Buck build labels and flags
[positional-arguments]
buck-build *args='//:workspace_build':
    swarm-build --disk-growth-gib "${GROWTH_GIB:-32}" -- scripts/buck2/worker -- scripts/buck2/run build "$@"

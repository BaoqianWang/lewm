# LeWorldModel — CUDA training / eval image
# Build:  docker compose build
# Run:    docker compose run --rm lewm python train.py data=pusht
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STABLEWM_HOME=/data \
    HF_HOME=/data/hf

WORKDIR /workspace

# System deps: video/HDF5 tooling, OpenCV, Box2D/MuJoCo build bits used by env extras
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ffmpeg \
        git \
        libgl1 \
        libglib2.0-0 \
        libosmesa6-dev \
        swig \
    && rm -rf /var/lib/apt/lists/*

# 1) Install a matched CUDA 12.4 torch stack.
# 2) Install project deps with constraints so pip cannot upgrade torch to a
#    newer build (e.g. 2.13+cu130) that has no matching torchaudio wheel.
# 3) Replace torchaudio with a tiny stub. LeWM never uses it; transformers only
#    imports it transitively, and a real mismatched .so crashes on load.
RUN pip install --upgrade pip \
    && pip install \
        torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && printf '%s\n' \
        'torch==2.5.1' \
        'torchvision==0.20.1' \
        'torchaudio==2.5.1' \
        > /tmp/torch-constraints.txt \
    && pip install 'stable-worldmodel[train,env,format]' \
        -c /tmp/torch-constraints.txt \
    && pip uninstall -y torchaudio \
    && SITE="$(python -c 'import site; print(site.getsitepackages()[0])')" \
    && rm -rf "$SITE/torchaudio" \
    && mkdir -p "$SITE/torchaudio" \
    && printf '%s\n' \
        '# Stub: LeWM does not use torchaudio; transformers only imports it.' \
        '__version__ = "2.5.1-stub"' \
        > "$SITE/torchaudio/__init__.py"

COPY . /workspace/

CMD ["bash"]

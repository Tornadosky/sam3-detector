# Quality-first SAM2 + SAM3 container for robot perception.
# - SAM2 remains responsible for automatic mask generation.
# - SAM3 adds best-available prompted refinement and text grounding.

FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG SAM2_REF=2b90b9f5ceec907a1c18123530e92e794ad901a4
ARG SAM3_REF=f6e51f59500a87c576c2df2323ce56b9fd7a12de

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/root/.cache/huggingface
ENV TORCH_HOME=/root/.cache/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    git \
    wget \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# PEP 668: allow pip in container. Do not upgrade system pip (breaks on Ubuntu 24.04).
RUN pip install --break-system-packages setuptools wheel

WORKDIR /app

# SAM3 officially targets PyTorch 2.7 + CUDA 12.6.
# SAM2 is compatible with torch>=2.5.1, so we standardize on the newer stack.
RUN pip install --break-system-packages \
    torch==2.7.0 \
    torchvision==0.22.0 \
    --index-url https://download.pytorch.org/whl/cu126

# Install SAM2 at a pinned upstream revision.
RUN git clone https://github.com/facebookresearch/sam2.git /app/sam2_repo && \
    git -C /app/sam2_repo checkout "${SAM2_REF}"

WORKDIR /app/sam2_repo
RUN pip install --break-system-packages --no-build-isolation -e .

# Install SAM3 at a pinned upstream revision.
WORKDIR /app
RUN git clone https://github.com/facebookresearch/sam3.git /app/sam3_repo && \
    git -C /app/sam3_repo checkout "${SAM3_REF}"

WORKDIR /app/sam3_repo
RUN pip install --break-system-packages -e .

# SAM3 hardcodes device="cuda" in several files; allow CPU when no GPU (e.g. VirtualBox)
RUN sed -i 's/device="cuda"/device=("cuda" if torch.cuda.is_available() else "cpu")/' \
    /app/sam3_repo/sam3/model/position_encoding.py \
    /app/sam3_repo/sam3/model/decoder.py
# Tracker for image interactive must have backbone so forward_image works (default is with_backbone=False)
RUN sed -i 's/build_tracker(apply_temporal_disambiguation=False)/build_tracker(apply_temporal_disambiguation=False, with_backbone=True)/' \
    /app/sam3_repo/sam3/model_builder.py

# Public SAM2 checkpoints are bundled into the image for offline startup.
RUN mkdir -p /app/sam2_repo/checkpoints && \
    cd /app/sam2_repo/checkpoints && \
    wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt && \
    wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt && \
    wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt && \
    wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

WORKDIR /app
RUN mkdir -p /app/shared_data "${HF_HOME}" "${TORCH_HOME}"

COPY requirements.txt /app/requirements.txt
RUN pip install --break-system-packages -r /app/requirements.txt

COPY sam2_server.py /app/sam2_server.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "sam2_server:app", "--host", "0.0.0.0", "--port", "8000"]

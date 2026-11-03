FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# HF_HOME: MiewID (conservationxlabs/miewid-msv3, trust_remote_code) and its timm backbone
#          (timm/efficientnetv2_rw_m.agc_in1k) are downloaded here on first start.
# TORCH_HOME: PytorchWildlife downloads MegaDetector MDV6 to $TORCH_HOME/hub/checkpoints.
# /app/model_cache is a named volume (docker-compose.yml), so later starts reuse the files.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/model_cache/hf \
    TORCH_HOME=/app/model_cache/torch

WORKDIR /app

# python3 is 3.10 on Ubuntu 22.04 (same minor as the conda env).
# libgl1-mesa-glx + libglib2.0-0: opencv-python (the non-headless wheel, required by
# ultralytics/yolov5/sahi) links libGL.so.1 and libgthread-2.0.so.0.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev build-essential \
        libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first, source later: editing code does not invalidate this layer.
COPY latest_virtenv_requirements.txt .

# 1) The pruned freeze (every package pinned) + the CUDA 11.8 builds of torch.
RUN pip3 install -r latest_virtenv_requirements.txt \
        torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 \
        --extra-index-url https://download.pytorch.org/whl/cu118

# 2) PytorchWildlife without dependency resolution: all of its declared dependencies
#    are pinned in step 1. pip check fails the build if anything is inconsistent.
RUN pip3 install --no-deps pytorchwildlife==1.2.3 && pip3 check

# 3) Model weights baked into the image (Google Drive, via gdown from the freeze):
#    the finetuned MiewID checkpoint (MIEWID_WEIGHTS_PATH=/app/ReID/model_files/bin/model_best.bin)
#    and the tiger flank classifier (FlankClassifierWrapper's default path).
#    Paths are relative to /app: the build context is backend/, so backend/ReID/... is /app/ReID/...
#    .dockerignore keeps the host's ReID/model_files out of the context, so COPY below does not overwrite them.
RUN mkdir -p ReID/model_files/pth ReID/model_files/bin && \
    gdown 1mcQoQdhT0Dx6bcmAN_ea2f0r6I_8sLxd -O ReID/model_files/bin/model_best.bin && \
    gdown 1zAId84Vm0vKresgu-FM9ZP3pT3qtHbZO -O ReID/model_files/pth/tiger_flank_classifier.pth

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

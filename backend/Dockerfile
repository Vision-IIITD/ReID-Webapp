FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y \
    python3-pip python3-dev build-essential \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# COPY requirements.txt .
COPY latest_virtenv_requirements.txt .
COPY wildlife-tools ./wildlife-tools

# Debug: Check what was copied
# RUN ls -la ./wildlife-tools

# RUN pip3 install --no-cache-dir -r requirements.txt \
#     torch==2.6.0 \
#     torchvision==0.21.0 \
#     torchaudio==2.6.0 \
#     -f https://download.pytorch.org/whl/cu118

RUN pip3 install --no-cache-dir -r latest_virtenv_requirements.txt \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    -f https://download.pytorch.org/whl/cu118 \
    ./wildlife-tools \
    pytorchwildlife==1.2.3

RUN mkdir -p BirdCount/model_files/pth ObjectDetection/models/YOLO/runs/train/wii_28_072/weights && \
    gdown 1MiVNz53icmq-Miyn2ML3w0EELx1WDqHi -O BirdCount/model_files/pth/original.pth && \
    gdown 1jtUWahpwsVpe2QuLxC60z6pPBoZd7KgT -O ObjectDetection/models/YOLO/runs/train/wii_28_072/weights/best.pt && \
    gdown 1v6GjHgQtpGLUnchG0KUaTBUYGx4PQ1Rk -O ObjectDetection/models/YOLO/runs/train/wii_28_072/weights/bestx.pt

COPY . .

CMD ["uvicorn", "main:app","--reload", "--host", "0.0.0.0", "--port", "8000"]


# The whole app in a container.
#
# On a Mac or Windows, Docker runs a small Linux machine, so:
#   - the model runs on the processor only (no Apple or NVIDIA graphics): slower than without Docker,
#   - a USB camera is not visible inside: use a video file or a network camera (RTSP).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Downloaded models and Ultralytics settings live in /app/data (kept on your disk).
    YOLO_CONFIG_DIR=/app/data/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    # Inside a container the dashboard must listen on all addresses;
    # docker-compose.yml decides who can reach it.
    SPEEDCAM_WEB_HOST=0.0.0.0

# Libraries OpenCV needs, and ffmpeg for streams and clips.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Packages first: this layer is not rebuilt when only the code changes.
# The processor-only PyTorch is much smaller than the default one.
COPY requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY . .

EXPOSE 8000

# No camera configured = the sample recording in a loop. docker-compose.yml shows how to change it.
CMD ["python", "run_sample.py"]

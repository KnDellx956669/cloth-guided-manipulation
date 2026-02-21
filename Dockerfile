FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /workspace/cloth-manip

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY . .

RUN pip install --no-cache-dir \
    torchvision \
    pybullet \
    opencv-python \
    matplotlib \
    gym \
    beautifulsoup4 \
    dgl \
    open3d \
    scipy \
    PyYAML \
    lxml \
    gdown \
    scikit-optimize

CMD ["bash"]

# GPU image for this repository: Ubuntu 20.04, Python 3.8, PyTorch 1.10 (CUDA 11.3), the official ORTrack code at the
# commit we used, and this repository. Datasets and ORTrack's checkpoint are mounted at run time (see README).
#
#   docker build -t oos-uav-tracking .
#   docker run --gpus all --rm -it --user $(id -u):$(id -g) -v /path/to/ORTrack_ep0300.pth.tar:/weights/ORTrack_ep0300.pth.tar:ro \
#       -v /path/to/datasets:/data:ro oos-uav-tracking
FROM nvidia/cuda:11.3.1-cudnn8-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.8 python3.8-dev python3-pip git build-essential libgl1 libglib2.0-0 libturbojpeg ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.8 /usr/local/bin/python

RUN python -m pip install --no-cache-dir --upgrade pip==23.3.1 \
    && python -m pip install --no-cache-dir torch==1.10.0+cu113 torchvision==0.11.1+cu113 \
        -f https://download.pytorch.org/whl/cu113/torch_stable.html

# ORTrack, unchanged, at the commit we used
RUN git clone https://github.com/wuyou3474/ORTrack /opt/ORTrack && git -C /opt/ORTrack checkout ede2ed4

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt

# ORTrack builds its backbone from ImageNet DeiT-tiny weights before loading its own checkpoint; fetch them now so
# the container also works offline. HOME and the caches are writable by any user (docker run --user ...).
ENV TORCH_HOME=/opt/torch HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib WANDB_MODE=disabled
RUN python -c "import torch; torch.hub.load_state_dict_from_url('https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth')" \
    && chmod -R a+rX /opt/torch

WORKDIR /workspace
COPY . /workspace

# where the code looks for ORTrack, its checkpoint and the datasets (override any of them with -e)
ENV ORTRACK_ROOT=/opt/ORTrack \
    ORTRACK_CHECKPOINT=/weights/ORTrack_ep0300.pth.tar \
    DATA_ROOT=/data \
    UAV123_ROOT=/data/UAV123 UAVDT_ROOT=/data/UAVDT DTB70_ROOT=/data/DTB70 \
    VISDRONE2018_ROOT=/data/VisDrone2018-SOT-test-dev

CMD ["bash"]

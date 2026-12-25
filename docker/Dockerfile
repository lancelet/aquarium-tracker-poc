# Image for GPU work on hercules: the marking worker and, later, training.
# Built and run by scripts/in-docker.sh. The base image is pinned by digest and
# the Python packages by version, so a rebuild gives the same environment.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
# The base image marks its Python as externally managed; installing into it is
# what we want inside a container.
RUN pip install --no-cache-dir --break-system-packages --root-user-action=ignore \
      -r /tmp/requirements.txt

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/cache/hf \
    HOME=/tmp
WORKDIR /work

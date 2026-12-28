FROM python:3.10-slim AS base

FROM base AS pythonlibs
RUN apt update
RUN apt install -y gcc make cmake
RUN apt install -y libgl1
RUN apt install -y libglib2.0-0 libsm6 libxrender1 libxext6

RUN pip install -U pip
RUN apt install -y build-essential
RUN apt install -y libssl-dev
COPY ./sources/requirements.txt  /tmp/requirements.txt
RUN pip install --prefix=/install -r /tmp/requirements.txt
# Optional GPL-3.0 YOLOv7 weights/code are not bundled in this Apache-2.0
# repository. Mount or install upstream YOLOv7 and its dependencies at
# /workplace/utils/taskExecutor/tasks/yolov7 (or on PYTHONPATH) when using
# this optional task image.

FROM base
WORKDIR /workplace
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 openssl && \
    rm -rf /var/lib/apt/lists/*
COPY --from=pythonlibs /install /usr/local
COPY ./sources/ /workplace

# Hostname
WORKDIR /workplace
RUN echo "ObjectDetectionYolov7" > /etc/hostname

# Generate an ephemeral self-signed TLS certificate at startup if not mounted,
# then run ObjectDetectionYolov7.
ENTRYPOINT ["/bin/sh", "-c", "if [ ! -f server.crt ] || [ ! -f server.key ]; then openssl req -new -x509 -days 365 -nodes -out server.crt -keyout server.key -subj '/C=US/ST=State/L=City/O=Organization/OU=Department/CN=fogbus6.local'; fi; exec python -u taskExecutor.py \"$@\"", "--"]

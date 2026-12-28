# Base
FROM python:3.12-slim AS base

FROM base AS pythonlibs

## Python libraries
RUN apt update
RUN apt install -y gcc   # iperf3 python pkg builds from source

RUN python -m pip install --upgrade pip
COPY containers/actor/sources/requirements.txt /tmp/requirements.txt
RUN python -m pip install --prefix=/install  -r /tmp/requirements.txt

#RUN apt-get update && \
#    apt-get install -y make automake gcc g++ subversion linux-headers-generic \
#                       gfortran libopenblas-dev liblapack-dev libjpeg-dev zlib1g-dev ninja-build \
#                       libqhull-dev qhull-bin libffi-dev iperf3

FROM base
WORKDIR /workplace
RUN apt-get update && \
    apt-get install -y --no-install-recommends iperf3 openssl && \
    rm -rf /var/lib/apt/lists/*
COPY --from=pythonlibs /install /usr/local
COPY containers/actor/sources/ /workplace

# Hostname
RUN echo "Actor" > /etc/hostname

# Generate an ephemeral self-signed TLS certificate at startup if not mounted,
# then run Actor.
ENTRYPOINT ["/bin/sh", "-c", "if [ ! -f server.crt ] || [ ! -f server.key ]; then openssl req -new -x509 -days 365 -nodes -out server.crt -keyout server.key -subj '/C=US/ST=State/L=City/O=Organization/OU=Department/CN=fogbus6.local'; fi; exec python -u actor.py \"$@\"", "--"]

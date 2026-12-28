# Base
FROM python:3.12-slim AS base

FROM base AS pythonlibs
ARG SECCONEC_DRL=0

## Python libraries
RUN apt update
RUN apt install -y gcc

RUN python -m pip install --upgrade pip
COPY containers/master/sources/requirements.txt /tmp/requirements.txt
COPY containers/master/sources/requirements-drl.txt /tmp/requirements-drl.txt
RUN python -m pip install --prefix=/install -r /tmp/requirements.txt && \
    if [ "$SECCONEC_DRL" = "1" ]; then \
      python -m pip install --prefix=/install -r /tmp/requirements-drl.txt; \
    fi

FROM base
WORKDIR /workplace
RUN apt-get update && \
    apt-get install -y --no-install-recommends iperf3 openssl && \
    rm -rf /var/lib/apt/lists/*
COPY --from=pythonlibs /install /usr/local
COPY containers/master/sources/ /workplace
# The commit-time revalidation imports fogbus6_core.security.precommit. It is
# installed OUTSIDE /workplace on purpose: every documented launch bind-mounts
# the host sources tree over /workplace, which erases anything the image put
# there, so a copy at /workplace/fogbus6_core would let the gate silently degrade
# to "no check" in container mode. /opt is on PYTHONPATH, so the package is
# importable whether or not the sources are mounted.
COPY fogbus6_core /opt/fogbus6_core
ENV PYTHONPATH=/opt
# Build-time assertion: an image whose commit-time gate cannot import its own
# check must not build. Failing here is the difference between "the gate is on"
# and "the gate logged one error at startup and then dispatched unchecked".
RUN python -c "import fogbus6_core, fogbus6_core.security.precommit as p; print('fogbus6_core', fogbus6_core.__version__, 'precommit', p.valid_at_dispatch.__name__)"

# Hostname
RUN echo "Master" > /etc/hostname

# Generate an ephemeral self-signed TLS certificate at startup if not mounted,
# then run Master.
ENTRYPOINT ["/bin/sh", "-c", "if [ ! -f server.crt ] || [ ! -f server.key ]; then openssl req -new -x509 -days 365 -nodes -out server.crt -keyout server.key -subj '/C=US/ST=State/L=City/O=Organization/OU=Department/CN=fogbus6.local'; fi; exec python -u master.py \"$@\"", "--"]

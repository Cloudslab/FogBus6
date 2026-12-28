# Base
FROM python:3.12-slim AS base

WORKDIR /workplace
RUN apt update
RUN apt install -y gcc make
RUN apt install -y libgl1   # libgl1-mesa-glx renamed on Debian bookworm
RUN apt install -y libglib2.0-0 libsm6 libxrender1 libxext6

RUN pip install -U pip
COPY containers/user/sources/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY containers/user/sources /workplace
# Hostname
RUN echo "User" > /etc/hostname
RUN openssl req -new -x509 -days 365 -nodes -out server.crt -keyout server.key \
               -subj "/C=US/ST=State/L=City/O=Organization/OU=Department/CN=example.com"

# Run User
ENTRYPOINT ["python", "-u", "user.py"]

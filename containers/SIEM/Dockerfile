# Base
FROM python:3.10-slim AS base

COPY ./sources/requirements.txt /tmp/requirements.txt
RUN pip install -U pip
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

WORKDIR /workplace
COPY ./sources/ /workplace
# Not backgrounded: a `RUN ... &` reports success immediately, so a .env that
# was copied in (before the ignore above existed) could survive in the layer.
RUN rm -f .env

# Hostname
RUN echo "SIEM" > /etc/hostname

CMD ["python", "-u", "run_dynamic.py"]

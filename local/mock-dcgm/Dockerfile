FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir prometheus-client \
    && useradd --create-home --shell /usr/sbin/nologin --uid 10001 exporter

COPY --chown=exporter:exporter exporter.py /app/exporter.py

USER 10001:10001

EXPOSE 9400

ENTRYPOINT ["python3", "/app/exporter.py"]

# Local container for the HTTP API. It is not published to a registry.
# Docling and the embedding weights download on first use and need a writable cache.
FROM python:3.12-slim

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY app ./app
COPY samples ./samples
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "diw.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

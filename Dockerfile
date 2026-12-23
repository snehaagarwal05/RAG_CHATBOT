FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
ARG SIFT_REQUIREMENTS=requirements-ai.txt
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r "$SIFT_REQUIREMENTS" -r requirements-server.txt && useradd --create-home sift && mkdir /app/data && chown sift /app/data
COPY backend backend
COPY web web
COPY sample sample
USER sift
EXPOSE 8000
CMD ["sh","-c","exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

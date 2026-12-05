FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PORT=7860 \
    N8N_WEBHOOK_URL=https://n8napp.share.zrok.io/webhook/medical-assistant

WORKDIR /app

# libgomp1 is required by XGBoost on Linux containers
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure Hugging Face Spaces non-root user (UID 1000) can read/write temp/cache files
RUN chmod -R 755 /app

EXPOSE 7860

CMD ["python", "app.py"]

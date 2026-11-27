# Root-level Dockerfile for Render.com deployment
# Copies both backend/ and models/ so PYTHONPATH is correct
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    VOXFORGE_DATA_DIR=/tmp/voxforge_data \
    VOXFORGE_DB_PATH=/tmp/voxforge_data/voxforge.db \
    VOXFORGE_CORS_ORIGINS=*

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy models pipeline (needed for training & synthesis)
COPY models /app/models

# Copy backend application
COPY backend /app/backend

EXPOSE 10000

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "10000", \
     "--app-dir", "/app/backend"]

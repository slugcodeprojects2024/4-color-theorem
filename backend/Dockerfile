# Build the React frontend from the repository root context.
FROM node:20-alpine AS frontend-build

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci --onnxruntime-node-install-cuda=skip
COPY frontend/ ./
RUN npm run build


# Runtime image for the FastAPI backend and built frontend.
FROM python:3.11-slim

# Install system dependencies for OpenCV, scipy, scikit-image, Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for runtime
RUN useradd --create-home --shell /bin/bash app

WORKDIR /app

# Install Python dependencies first for better layer caching.
COPY backend/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend application code and the compiled React frontend.
COPY backend/ .
COPY --from=frontend-build /frontend/build/index.html ./static/index.html
COPY --from=frontend-build /frontend/build/static ./static

# Drop privileges
RUN chown -R app:app /app
USER app

# Fly.io sets PORT; default to 8000 for local use.
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]

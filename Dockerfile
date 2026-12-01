# Stage 1: Build React frontend
FROM node:20-slim AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python CPU runtime
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/app \
    TORCH_HOME=/app/.torch_cache \
    PUBLIC_MODE=1 \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# System libraries needed for scientific Python / PyTorch / Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch and torchvision first
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

# Install remaining Python dependencies (excluding torch/torchvision)
COPY requirements.txt ./
RUN grep -vE '^(torch|torchvision)\b' requirements.txt > /tmp/reqs_no_torch.txt && \
    pip install --no-cache-dir -r /tmp/reqs_no_torch.txt && \
    rm -f /tmp/reqs_no_torch.txt

# Create non-root user and fixed cache directories
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/.torchxrayvision /app/.torch_cache /app/models && \
    chown -R appuser:appuser /app

USER appuser

# Pre-download all TorchXRayVision weights used at runtime into /app/.torchxrayvision
RUN python -c "import torchxrayvision as xrv; \
    xrv.models.DenseNet(weights='densenet121-res224-nih'); \
    xrv.models.ResNet(weights='resnet50-res512-all'); \
    xrv.autoencoders.ResNetAE(weights='101-elastic')"

# Copy only runtime code, thresholds/gate artifacts, built UI, and demo samples
COPY --chown=appuser:appuser backend/ ./backend/
COPY --chown=appuser:appuser ml/ ./ml/
COPY --chown=appuser:appuser models/thresholds.json models/cxr_gate.joblib* ./models/
COPY --chown=appuser:appuser --from=frontend-builder /frontend/dist ./frontend/dist
COPY --chown=appuser:appuser frontend/public/samples ./frontend/public/samples

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host ${HOST} --port ${PORT} --workers 1"]

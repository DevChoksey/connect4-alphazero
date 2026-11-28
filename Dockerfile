FROM python:3.12-slim

WORKDIR /app

# Install Node.js 22 for frontend build and fast_solver.mjs midgame acceleration
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY connect4_ai ./connect4_ai
COPY backend ./backend
COPY checkpoints ./checkpoints
COPY frontend ./frontend

RUN cd frontend && npm ci && npm run build

# Hugging Face Spaces uses port 7860 by default; Render/Fly can override PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT}"]

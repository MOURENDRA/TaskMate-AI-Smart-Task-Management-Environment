# ─────────────────────────────────────────────────────────
# Dockerfile for TaskMate AI — OpenEnv Smart Task Manager
# ─────────────────────────────────────────────────────────
# Build:   docker build -t taskmate-ai .
# Run:     docker run -e HF_TOKEN=your_key taskmate-ai
# ─────────────────────────────────────────────────────────

# Use official slim Python image to keep size small
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# ── Install system dependencies (minimal) ──
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# ── Copy requirements first (Docker layer caching) ──
COPY requirements.txt .

# ── Install Python dependencies ──
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy the full project ──
COPY . .

# ── Expose port for optional FastAPI server ──
EXPOSE 7860

# ── Default command: run the baseline inference script ──
# To use a different entry point, override CMD when running the container.
# Example (FastAPI server): docker run -p 7860:7860 taskmate-ai uvicorn app:app --host 0.0.0.0 --port 7860
CMD ["python", "scripts/run_inference.py"]

# Personal AI Learning Assistant - Dockerfile
#
# Build:  docker build -t ai-learning-assistant .
# Run:    docker run -p 8501:8501 --env-file .env -v $(pwd)/chroma_db:/app/chroma_db ai-learning-assistant

FROM python:3.11-slim

WORKDIR /app

# System deps: needed for some packages (e.g. chromadb, sentence-transformers)
# that pull in compiled extensions or need certs for downloading HF models.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (separate layer -> cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# ChromaDB persists here - mount a volume to this path to keep data across
# container restarts/recreations (see the -v flag in the run command above).
RUN mkdir -p /app/chroma_db

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", \
    "--server.port=8501", \
    "--server.address=0.0.0.0", \
    "--server.headless=true"]

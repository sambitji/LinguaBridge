FROM python:3.10-slim

# Create non-root user
RUN useradd --create-home --shell /bin/bash app
USER app

# Set working directory
WORKDIR /home/app/LinguaBridge

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY --chown=app:app requirements-*.txt /home/app/LinguaBridge/

# Install Python packages
RUN pip install --no-cache-dir -r requirements-core.txt \
    && pip install --no-cache-dir -r requirements-training.txt \
    && pip install --no-cache-dir -r requirements-translate.txt \
    && pip install --no-cache-dir -r requirements-voice.txt \
    && pip install --no-cache-dir -r requirements-eval.txt \
    && pip install --no-cache-dir -r requirements-api.txt

# Copy application code
COPY --chown=app:app . /home/app/LinguaBridge

# Download NLTK data and spacy models
RUN python -c "import nltk; nltk.download('punkt_tab')" 2>/dev/null || true

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start uvicorn
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
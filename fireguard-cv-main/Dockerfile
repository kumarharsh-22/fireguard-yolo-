FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV and health check
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency specifications
COPY requirements.txt .
COPY packages.txt .

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Configure Ultralytics cache directory
ENV PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/app/.ultralytics

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:${PORT:-8501}/_stcore/health || exit 1

# Render dynamically binds to $PORT (defaults to 8501 if unset)
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]

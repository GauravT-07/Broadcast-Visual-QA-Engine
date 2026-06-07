FROM python:3.11-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, config, sample generator, and tests
COPY qa_engine.py .
COPY config.yaml .
COPY generate_sample.py .
COPY tests/ tests/

# Generate a synthetic sample video with known anomalies at build time
# This ensures the container can run immediately without mounting external files.
RUN python3 generate_sample.py

# Default command: run the QA engine and print the JSON report to stdout
CMD ["sh", "-c", "python qa_engine.py sample.mp4 --config config.yaml --output report.json; rc=$?; if [ -f report.json ]; then cat report.json; fi; exit $rc"]

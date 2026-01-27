FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    graphviz \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (production only, no dev dependencies)
# uv installs only base dependencies by default, not optional extras
# Copy package files needed for installation
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
RUN pip install uv && uv pip install --system -e .

# Copy application
COPY . .

# Expose port
EXPOSE 8000

# Run API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]


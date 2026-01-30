# Dockerfile
FROM python:3.11-slim

# Install system deps needed by some packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only requirements first (cache layer)
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy app source
COPY . .

# Expose the port (documentation only; container must map it when run)
ENV PORT=7860
EXPOSE 7860

# Non-root user (optional)
# RUN useradd --create-home appuser
# USER appuser

# Run the app
CMD ["python", "app.py"]

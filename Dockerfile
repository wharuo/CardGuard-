
FROM python:3.11-slim

# System deps for scientific stack
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PYTHONPATH=/app/src
CMD ["python", "-m", "cardguard.train", "--config", "configs/train_default.yaml"]

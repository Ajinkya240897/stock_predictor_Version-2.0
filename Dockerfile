# Dockerfile for Stock Predictor Pro v2.0
FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y build-essential gcc git libpq-dev --no-install-recommends && rm -rf /var/lib/apt/lists/*

# Set workdir
WORKDIR /app

# Copy requirements and app
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy app files
COPY . /app

# Expose port and start app
EXPOSE 8501
CMD ["streamlit", "run", "stock_predictor_v2.py", "--server.port", "8501", "--server.address", "0.0.0.0"]

FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY dashboard/backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Cloud environment settings
ENV PYTHONUNBUFFERED=1
ENV PORT=5000
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1

EXPOSE 5000

# Start SCADA Command Center
CMD ["python", "dashboard/backend/server.py"]

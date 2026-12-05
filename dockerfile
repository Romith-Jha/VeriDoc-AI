FROM python:3.11-slim
RUN apt-get update && apt-get install -y tesseract-ocr libgl1 libglib2.0-0
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt gunicorn
CMD mkdir -p keys && cp /etc/secrets/*.pem keys/ && gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --timeout 180
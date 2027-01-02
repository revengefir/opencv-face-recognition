FROM python:3.15-slim
LABEL org.opencontainers.image.source=https://github.com/revengefir/opencv-face-recognition
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /recognizer
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config libgl1 libglib2.0-0
COPY * .
RUN pip3 install --no-cache-dir --verbose -r requirements.txt 
RUN mkdir -p /db
CMD ["python", "main.py"]

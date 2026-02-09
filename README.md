# Image Fit Backend Service

Backend service để detect vật thể chính trong ảnh và tính toán transform parameters để fit vào khung Konva.

## Features

- 🔍 **Object Detection**: YOLOv8 + MediaPipe
- 📐 **Smart Fitting**: Auto-fit người/mặt vào khung cho trước
- 🐳 **Docker Ready**: Production-ready container

## Quick Start

```bash
# Development
pip install -r requirements.txt
uvicorn app.main:app --reload

# Docker
docker-compose up --build
```

## API Endpoints

| Endpoint  | Method | Description                  |
| --------- | ------ | ---------------------------- |
| `/health` | GET    | Health check                 |
| `/fit`    | POST   | Detect + calculate transform |

## Usage

```bash
curl -X POST "http://localhost:8000/fit" \
  -F "file=@image.jpg" \
  -F "target_width=300" \
  -F "target_height=400" \
  -F "mode=auto"
```

📌 Retail CCTV Analytics — Real-Time Computer Vision Pipeline

An end-to-end Computer Vision system for CCTV analytics that performs real-time person detection, tracking, and entry/exit counting using YOLOv8 and ByteTrack, with a production-ready FastAPI inference service and Docker deployment.

Built for real-world retail / surveillance scenarios with performance and deployment in mind.

🚀 Features

✅ Real-time person detection (YOLOv8)

✅ Multi-object tracking (ByteTrack)

✅ Entry / Exit line-crossing counting

✅ Mouse-draggable counting line calibration

✅ ONNX optimized inference pipeline

✅ FastAPI inference API

✅ Docker container deployment

✅ Works with CCTV / IP camera / video files

✅ Low-latency pipeline with frame skipping + resize optimization

🧠 Tech Stack

Python

YOLOv8 (Ultralytics)

OpenCV

ByteTrack (Supervision)

ONNX Runtime

FastAPI

Docker + WSL2

NumPy

🏗️ System Architecture
Video / CCTV Stream
        ↓
Frame Resize + Skip
        ↓
YOLOv8 Detection
        ↓
ByteTrack Tracking
        ↓
Line Crossing Logic
        ↓
Counting + Analytics
        ↓
FastAPI Inference Endpoint
        ↓
Docker Container Deployment

⚡ Performance Optimizations

Frame skipping for higher FPS

Reduced inference resolution (640×360)

ONNX export for faster runtime

CPU-safe deployment build

Lightweight Docker image

Docker build context minimized with .dockerignore

📂 Key Modules
Detection
src/inference/detect.py


YOLOv8 person detection pipeline.

Tracking
src/inference/track.py


YOLO + ByteTrack integration with persistent IDs.

Counting
src/inference/counting.py


Entry/Exit counting using line crossing + track history.

Includes:

interactive mouse-drag line placement

ID de-duplication logic

API Service
src/api/app.py


FastAPI service for image inference.

Endpoint example:

POST /detect-image


Returns bounding boxes + confidence.

🐳 Docker Deployment
Build
docker build -t retail-cctv-api .

Run
docker run -p 8000:8000 retail-cctv-api


Open:

http://localhost:8000/docs


Swagger UI available.

▶️ Local Run (Without Docker)
pip install -r requirements.txt
python src/inference/counting.py

📸 Input Sources Supported

Video files

CCTV recordings

IP camera streams

Mobile phone IP camera apps

RTSP streams

🎯 Use Cases

Retail store footfall counting

Entry/Exit monitoring

Queue analytics

Staff/customer flow tracking

Smart store automation

CCTV intelligence layer

🔬 Future Improvements

Multi-camera fusion

Zone heatmaps

Behavior detection

Shelf interaction analytics

Edge deployment (Jetson / TensorRT)

Event alerting API

👤 Author

Subhajit Das
B.Tech — AI/ML
Computer Vision & Applied AI Projects

📄 License

MIT License
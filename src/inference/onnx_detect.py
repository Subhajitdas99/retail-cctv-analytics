import cv2
import numpy as np
import onnxruntime as ort
import time

# -----------------------------
# Load ONNX model
# -----------------------------
onnx_model_path = "models/yolov8n.onnx"
session = ort.InferenceSession(
    onnx_model_path,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

# -----------------------------
# Video source
# -----------------------------
VIDEO_PATH = "data/samples/Recording 2026-01-28 174518.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)

# -----------------------------
# Preprocess
# -----------------------------
def preprocess(frame):
    img = cv2.resize(frame, (640, 640))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------------
# Main loop
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()

    input_tensor = preprocess(frame)
    outputs = session.run(None, {input_name: input_tensor})

    inference_time = (time.time() - start) * 1000
    cv2.putText(
        frame,
        f"ONNX Inference: {inference_time:.1f} ms",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("ONNX YOLOv8", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

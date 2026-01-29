import cv2
from ultralytics import YOLO

# Load YOLOv8 pretrained model (person class included)
model = YOLO("yolov8n.pt")

# Video path (0 for webcam)
VIDEO_PATH = "data/samples/Recording 2026-01-28 174518.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for faster inference
    frame = cv2.resize(frame, (640, 360))

    # Run YOLO inference
    results = model(frame, conf=0.4, classes=[0])  # class 0 = person

    for result in results:
        boxes = result.boxes

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Person {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    cv2.imshow("YOLOv8 Person Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

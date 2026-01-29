import cv2
import supervision as sv
from ultralytics import YOLO

# Load YOLOv8
model = YOLO("yolov8n.pt")

# Use video file or IP camera
VIDEO_PATH = "data/samples/Recording 2026-01-28 174518.mp4"  # or IP camera URL

cap = cv2.VideoCapture(VIDEO_PATH)

# ByteTrack tracker
tracker = sv.ByteTrack()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))

    # YOLO inference
    results = model(frame, conf=0.4, classes=[0])[0]

    # Convert YOLO detections → Supervision format
    detections = sv.Detections.from_ultralytics(results)

    # Update tracker
    tracked_detections = tracker.update_with_detections(detections)

    # Draw results
    for box, track_id in zip(
        tracked_detections.xyxy,
        tracked_detections.tracker_id
    ):
        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"ID {track_id}",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("YOLOv8 + ByteTrack", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

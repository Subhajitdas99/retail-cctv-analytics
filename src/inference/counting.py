import cv2
import supervision as sv
from ultralytics import YOLO
import time

# -----------------------------
# CONFIG (Production-style)
# -----------------------------
CONFIG = {
    "frame_width": 640,
    "frame_height": 360,
    "confidence": 0.4,
    "frame_skip": 2   # process every 2nd frame
}

frame_count = 0
last_log_time = time.time()

# -----------------------------
# Model & Video
# -----------------------------
model = YOLO("yolov8n.pt")
VIDEO_PATH = "data/samples/Recording 2026-01-28 174518.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)

# -----------------------------
# Tracker
# -----------------------------
tracker = sv.ByteTrack()

# -----------------------------
# Counting Line (GLOBAL)
# -----------------------------
LINE_Y = 180  # initial position

def move_line(event, x, y, flags, param):
    global LINE_Y
    if event == cv2.EVENT_LBUTTONDOWN:
        LINE_Y = y
    elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
        LINE_Y = y

# -----------------------------
# Tracking Memory
# -----------------------------
track_history = {}
counted_ids = set()

in_count = 0
out_count = 0

# -----------------------------
# Window + Mouse Callback
# -----------------------------
WINDOW_NAME = "Entry / Exit Counting"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, move_line)

# -----------------------------
# Main Loop
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # -----------------------------
    # Frame Skipping (FPS boost)
    # -----------------------------
    frame_count += 1
    if frame_count % CONFIG["frame_skip"] != 0:
        continue

    frame = cv2.resize(
        frame,
        (CONFIG["frame_width"], CONFIG["frame_height"])
    )

    # -----------------------------
    # YOLO Detection
    # -----------------------------
    results = model(
        frame,
        conf=CONFIG["confidence"],
        classes=[0]
    )[0]

    detections = sv.Detections.from_ultralytics(results)

    # -----------------------------
    # Tracking
    # -----------------------------
    tracked = tracker.update_with_detections(detections)

    # -----------------------------
    # Draw counting line
    # -----------------------------
    cv2.line(
        frame,
        (0, LINE_Y),
        (CONFIG["frame_width"], LINE_Y),
        (0, 0, 255),
        2
    )

    for box, track_id in zip(tracked.xyxy, tracked.tracker_id):
        x1, y1, x2, y2 = map(int, box)

        cy = (y1 + y2) // 2

        if track_id not in track_history:
            track_history[track_id] = cy
            continue

        prev_cy = track_history[track_id]

        # -----------------------------
        # Entry / Exit Logic
        # -----------------------------
        if track_id not in counted_ids:
            if prev_cy < LINE_Y and cy >= LINE_Y:
                in_count += 1
                counted_ids.add(track_id)
            elif prev_cy > LINE_Y and cy <= LINE_Y:
                out_count += 1
                counted_ids.add(track_id)

        track_history[track_id] = cy

        # Draw box + ID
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

    # -----------------------------
    # Display Counts
    # -----------------------------
    cv2.putText(frame, f"IN: {in_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {out_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # -----------------------------
    # Logging (per minute)
    # -----------------------------
    if time.time() - last_log_time > 60:
        print(f"[LOG] IN={in_count}, OUT={out_count}")
        last_log_time = time.time()

    cv2.imshow(WINDOW_NAME, frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()



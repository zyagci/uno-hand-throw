import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "../hand_landmarker.task"
PINCH_RATIO_THRESHOLD = 0.28  # normalized by palm/hand scale

# 21-landmark connections for drawing a lightweight skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
]


def is_hand_open(lms):
    """Returns True when index, middle, ring, and pinky tips are extended past PIP joints."""
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    extended = sum(1 for tip, pip in zip(tips, pips) if lms[tip].y < lms[pip].y)
    return extended >= 3


def pinch_state(lms, w, h):
    """Returns (is_pinched, mid_x, mid_y) using distance normalized by wrist-to-middle-MCP."""
    wrist = lms[0]
    mid_mcp = lms[9]
    thumb_tip = lms[4]
    index_tip = lms[8]

    hand_scale = math.hypot((mid_mcp.x - wrist.x) * w, (mid_mcp.y - wrist.y) * h)
    if hand_scale < 1e-5:
        return False, int(thumb_tip.x * w), int(thumb_tip.y * h)

    pinch_dist = math.hypot((index_tip.x - thumb_tip.x) * w, (index_tip.y - thumb_tip.y) * h)
    ratio = pinch_dist / hand_scale
    mx = int((thumb_tip.x + index_tip.x) * 0.5 * w)
    my = int((thumb_tip.y + index_tip.y) * 0.5 * h)
    return ratio < PINCH_RATIO_THRESHOLD, mx, my


base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

start_time = time.monotonic()

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.monotonic() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        for idx, hand_lms in enumerate(result.hand_landmarks):
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]

            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (180, 180, 180), 2)
            for px, py in pts:
                cv2.circle(frame, (px, py), 4, (0, 255, 200), -1)

            open_palm = is_hand_open(hand_lms)
            pinched, mx, my = pinch_state(hand_lms, w, h)

            label_parts = [f"Hand {idx + 1}"]
            if open_palm:
                label_parts.append("OPEN PALM")
            if pinched:
                label_parts.append("PINCH")
                cv2.circle(frame, (mx, my), 10, (0, 220, 255), -1)

            cv2.putText(
                frame,
                " | ".join(label_parts),
                (pts[0][0] - 30, max(25, pts[0][1] - 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255) if pinched else (255, 255, 255),
                2,
            )

        cv2.imshow("Two-Hand Tracking Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
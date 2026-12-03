import math
import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

MODEL_PATH = "hand_landmarker.task"

# Pinch thresholds (normalized by hand size)
PINCH_START_RATIO = 0.34
PINCH_RELEASE_RATIO = 0.42

# Sleeker card proportions
DECK_SCALE = 0.36
HOLD_SCALE = 0.42
SLAM_HEIGHT_RATIO = 0.48

# Lilac skeleton palette (BGR)
LILAC_MAIN = (242, 162, 214)
LILAC_SOFT = (215, 122, 185)
LILAC_BRIGHT = (255, 215, 242)
PINCH_MINT = (170, 245, 215)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
]
FINGERTIPS = {4, 8, 12, 16, 20}


# ---------------------------------------------------------------------------
# Procedural RGBA Card Art (auto-used if assets/*.png are not provided)
# ---------------------------------------------------------------------------
def make_rounded_mask(w, h, radius):
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
    cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
    for cx, cy in [(radius, radius), (w - radius, radius), (radius, h - radius), (w - radius, h - radius)]:
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def create_card_back(w=240, h=360):
    img = np.zeros((h, w, 4), dtype=np.uint8)
    card = np.full((h, w, 3), (24, 24, 28), dtype=np.uint8)

    cv2.rectangle(card, (10, 10), (w - 10, h - 10), (245, 245, 245), 6)
    cv2.rectangle(card, (22, 22), (w - 22, h - 22), (35, 35, 42), -1)

    cv2.ellipse(card, (w // 2, h // 2), (82, 132), 28, 0, 360, (35, 42, 225), -1)
    cv2.ellipse(card, (w // 2, h // 2), (82, 132), 28, 0, 360, (255, 220, 60), 5)

    cv2.putText(card, "UNO", (46, h // 2 + 18), cv2.FONT_HERSHEY_DUPLEX, 1.85, (15, 15, 15), 9, cv2.LINE_AA)
    cv2.putText(card, "UNO", (42, h // 2 + 14), cv2.FONT_HERSHEY_DUPLEX, 1.85, (255, 225, 55), 5, cv2.LINE_AA)

    img[:, :, :3] = card
    img[:, :, 3] = make_rounded_mask(w, h, 24)
    return img


def draw_reverse_arrows(canvas, cx, cy, scale, color):
    pts1 = np.array([
        [cx - int(36 * scale), cy - int(10 * scale)],
        [cx + int(14 * scale), cy - int(55 * scale)],
        [cx + int(14 * scale), cy - int(34 * scale)],
        [cx + int(44 * scale), cy - int(34 * scale)],
        [cx + int(14 * scale), cy - int(2 * scale)],
        [cx + int(14 * scale), cy - int(22 * scale)],
        [cx - int(20 * scale), cy + int(8 * scale)],
    ], dtype=np.int32)

    pts2 = np.array([
        [cx + int(36 * scale), cy + int(10 * scale)],
        [cx - int(14 * scale), cy + int(55 * scale)],
        [cx - int(14 * scale), cy + int(34 * scale)],
        [cx - int(44 * scale), cy + int(34 * scale)],
        [cx - int(14 * scale), cy + int(2 * scale)],
        [cx - int(14 * scale), cy + int(22 * scale)],
        [cx + int(20 * scale), cy - int(8 * scale)],
    ], dtype=np.int32)

    cv2.fillPoly(canvas, [pts1, pts2], color, lineType=cv2.LINE_AA)


def create_reverse_card(w=240, h=360):
    img = np.zeros((h, w, 4), dtype=np.uint8)
    red = (42, 46, 232)
    card = np.full((h, w, 3), red, dtype=np.uint8)

    cv2.rectangle(card, (10, 10), (w - 10, h - 10), (250, 250, 250), 8)
    cv2.ellipse(card, (w // 2, h // 2), (82, 134), 28, 0, 360, (250, 250, 250), -1)

    draw_reverse_arrows(card, w // 2 + 4, h // 2 + 5, 1.15, (25, 25, 30))
    draw_reverse_arrows(card, w // 2, h // 2, 1.15, red)

    draw_reverse_arrows(card, 42, 48, 0.34, (250, 250, 250))
    draw_reverse_arrows(card, w - 42, h - 48, 0.34, (250, 250, 250))

    img[:, :, :3] = card
    img[:, :, 3] = make_rounded_mask(w, h, 24)
    return img


def load_or_create_cards():
    back_path = os.path.join("assets", "card_back.png")
    rev_path = os.path.join("assets", "reverse_card.png")

    if os.path.exists(back_path):
        back = cv2.imread(back_path, cv2.IMREAD_UNCHANGED)
        if back is not None and back.shape[2] == 3:
            back = cv2.cvtColor(back, cv2.COLOR_BGR2BGRA)
    else:
        back = create_card_back()

    if os.path.exists(rev_path):
        rev = cv2.imread(rev_path, cv2.IMREAD_UNCHANGED)
        if rev is not None and rev.shape[2] == 3:
            rev = cv2.cvtColor(rev, cv2.COLOR_BGR2BGRA)
    else:
        rev = create_reverse_card()

    return back, rev


# ---------------------------------------------------------------------------
# Rendering Helpers
# ---------------------------------------------------------------------------
def overlay_rgba(frame, rgba_img, cx, cy, scale=1.0, angle_deg=0.0, alpha_mult=1.0):
    h, w = rgba_img.shape[:2]
    new_w = max(4, int(w * scale))
    new_h = max(4, int(h * scale))
    resized = cv2.resize(
        rgba_img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )

    diag = int(math.hypot(new_w, new_h)) + 4
    padded = np.zeros((diag, diag, 4), dtype=np.uint8)
    ox = (diag - new_w) // 2
    oy = (diag - new_h) // 2
    padded[oy:oy + new_h, ox:ox + new_w] = resized

    rot_mat = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        padded,
        rot_mat,
        (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    x1 = int(cx - diag // 2)
    y1 = int(cy - diag // 2)
    x2 = x1 + diag
    y2 = y1 + diag

    fh, fw = frame.shape[:2]
    ix1, iy1 = max(0, x1), max(0, y1)
    ix2, iy2 = min(fw, x2), min(fh, y2)
    if ix1 >= ix2 or iy1 >= iy2:
        return

    sx1, sy1 = ix1 - x1, iy1 - y1
    sx2, sy2 = sx1 + (ix2 - ix1), sy1 + (iy2 - iy1)

    crop = rotated[sy1:sy2, sx1:sx2]
    alpha = (crop[:, :, 3:4].astype(np.float32) / 255.0) * alpha_mult
    fg = crop[:, :, :3].astype(np.float32)
    bg = frame[iy1:iy2, ix1:ix2].astype(np.float32)

    frame[iy1:iy2, ix1:ix2] = (fg * alpha + bg * (1.0 - alpha)).astype(np.uint8)


def draw_lilac_skeleton(frame, hands_info, t_now):
    """Slightly thicker, clean lilac skeleton with joint rings and pinch marker."""
    for info in hands_info:
        pts = info["pts"]
        pinched = info["pinched"]
        pinch_ratio = info["pinch_ratio"]
        peace = info["peace"]

        line_color = LILAC_MAIN if not info["is_deck"] else LILAC_SOFT

        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], line_color, 3, cv2.LINE_AA)

        if pinch_ratio < 0.62:
            bridge_col = PINCH_MINT if pinched else LILAC_BRIGHT
            cv2.line(frame, pts[4], pts[8], bridge_col, 3 if pinched else 2, cv2.LINE_AA)

        for idx, (px, py) in enumerate(pts):
            if idx in FINGERTIPS:
                cv2.circle(frame, (px, py), 6, LILAC_BRIGHT, -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 6, LILAC_SOFT, 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, (px, py), 4, LILAC_BRIGHT, -1, cv2.LINE_AA)

        if pinched:
            mx, my = info["pinch_pos"]
            r = int(11 + 2 * math.sin(t_now * 12.0))
            cv2.circle(frame, (mx, my), r, PINCH_MINT, 2, cv2.LINE_AA)

        if peace:
            wx, wy = pts[0]
            cv2.putText(
                frame,
                "PEACE",
                (wx - 28, max(26, wy - 14)),
                cv2.FONT_HERSHEY_DUPLEX,
                0.6,
                LILAC_BRIGHT,
                2,
                cv2.LINE_AA,
            )


def draw_huge_reverse_banner(frame, w, h, elapsed):
    """Draws bold 'UNO REVERSE!' text with a punchy pop-in and clean outline."""
    pop = min(1.0, elapsed / 0.14)
    scale = 1.35 + 0.35 * math.sin(pop * math.pi * 0.5)
    text = "UNO REVERSE!"

    font = cv2.FONT_HERSHEY_DUPLEX
    thickness = 5
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    tx = max(16, (w - tw) // 2)
    ty = min(h - 24, int(h * 0.84))

    cv2.putText(frame, text, (tx + 4, ty + 4), font, scale, (18, 18, 22), thickness + 5, cv2.LINE_AA)
    cv2.putText(frame, text, (tx, ty), font, scale, (25, 25, 30), thickness + 4, cv2.LINE_AA)
    cv2.putText(frame, text, (tx, ty), font, scale, (75, 225, 255), thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Hand Gesture Geometry
# ---------------------------------------------------------------------------
def is_hand_open(lms):
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    extended = sum(1 for tip, pip in zip(tips, pips) if lms[tip].y < lms[pip].y)
    return extended >= 3


def is_peace_sign(lms, w, h):
    """Index and middle extended and spread; ring and pinky curled."""
    index_up = lms[8].y < lms[6].y
    middle_up = lms[12].y < lms[10].y
    ring_down = lms[16].y > lms[14].y
    pinky_down = lms[20].y > lms[18].y

    if not (index_up and middle_up and ring_down and pinky_down):
        return False

    wrist = lms[0]
    mid_mcp = lms[9]
    hand_scale = math.hypot((mid_mcp.x - wrist.x) * w, (mid_mcp.y - wrist.y) * h)
    spread = math.hypot((lms[8].x - lms[12].x) * w, (lms[8].y - lms[12].y) * h)
    return hand_scale > 1e-5 and (spread / hand_scale) > 0.14


def analyze_hand(lms, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
    wrist, mid_mcp = lms[0], lms[9]
    thumb_tip, index_tip = lms[4], lms[8]

    hand_scale = math.hypot((mid_mcp.x - wrist.x) * w, (mid_mcp.y - wrist.y) * h)
    pinch_dist = math.hypot((index_tip.x - thumb_tip.x) * w, (index_tip.y - thumb_tip.y) * h)
    ratio = (pinch_dist / hand_scale) if hand_scale > 1e-5 else 1.0

    mx = int((thumb_tip.x + index_tip.x) * 0.5 * w)
    my = int((thumb_tip.y + index_tip.y) * 0.5 * h)

    palm_ids = [0, 5, 9, 13, 17]
    palm_x = int(sum(pts[i][0] for i in palm_ids) / len(palm_ids))
    palm_y = int(sum(pts[i][1] for i in palm_ids) / len(palm_ids))

    return {
        "pts": pts,
        "open": is_hand_open(lms),
        "peace": is_peace_sign(lms, w, h),
        "pinch_ratio": ratio,
        "pinch_pos": (mx, my),
        "palm_pos": (palm_x, palm_y),
        "hand_scale": hand_scale,
        "pinched": False,
        "is_deck": False,
    }


# ---------------------------------------------------------------------------
# Main Application Loop
# ---------------------------------------------------------------------------
def main():
    card_back, reverse_card = load_or_create_cards()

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

    # States: IDLE -> HOLDING -> SLAMMING -> STUCK -> SLIDING -> FINALE
    state = "IDLE"
    state_start = 0.0
    was_pinched = False
    corner_deck_mode = False
    show_skeleton = True

    deck_pos = None
    deck_visible = False

    card_pos = [0.0, 0.0]
    card_angle = 0.0
    card_scale = HOLD_SCALE
    slam_start_pos = [0.0, 0.0]
    slam_start_scale = HOLD_SCALE
    slam_target_angle = -11.0
    slide_vy = 0.0

    shake_until = 0.0
    flash_alpha = 0.0

    start_time = time.monotonic()
    prev_time = start_time

    print("Controls: [d] toggle corner deck | [s] toggle skeleton | [q] quit")

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.monotonic()
            dt = max(1e-4, min(0.05, now - prev_time))
            prev_time = now

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int((now - start_time) * 1000))

            hands = [analyze_hand(lms, w, h) for lms in result.hand_landmarks]
            any_peace = any(hd["peace"] for hd in hands)
            both_palms_open = len(hands) >= 2 and all(hd["open"] and not hd["pinched"] for hd in hands[:2])

            thresh = PINCH_RELEASE_RATIO if was_pinched else PINCH_START_RATIO
            for hd in hands:
                hd["pinched"] = hd["pinch_ratio"] < thresh

            deck_hand = None
            action_hand = None

            if corner_deck_mode:
                deck_target = (w - 105, h - 125)
                deck_visible = True
                if hands:
                    action_hand = hands[0]
            else:
                open_hands = [hd for hd in hands if hd["open"] and not hd["pinched"] and not hd["peace"]]
                pinching_hands = [hd for hd in hands if hd["pinched"]]

                if pinching_hands:
                    action_hand = pinching_hands[0]
                    other_open = [hd for hd in open_hands if hd is not action_hand]
                    if other_open:
                        deck_hand = other_open[0]
                elif open_hands:
                    deck_hand = open_hands[0]
                    others = [hd for hd in hands if hd is not deck_hand]
                    if others:
                        action_hand = others[0]
                elif hands:
                    action_hand = hands[0]

                if deck_hand is not None:
                    deck_hand["is_deck"] = True
                    px, py = deck_hand["palm_pos"]
                    deck_target = (px, py - int(deck_hand["hand_scale"] * 0.42))
                    deck_visible = True
                else:
                    deck_visible = False

            if deck_visible:
                if deck_pos is None:
                    deck_pos = [float(deck_target[0]), float(deck_target[1])]
                else:
                    deck_pos[0] += (deck_target[0] - deck_pos[0]) * 0.35
                    deck_pos[1] += (deck_target[1] - deck_pos[1]) * 0.35
            elif state != "HOLDING":
                deck_pos = None

            pinching_now = action_hand is not None and action_hand["pinched"]

            if state == "IDLE":
                if deck_visible and deck_pos is not None and pinching_now:
                    px, py = action_hand["pinch_pos"]
                    if math.hypot(px - deck_pos[0], py - deck_pos[1]) < 165:
                        state = "HOLDING"
                        state_start = now
                        card_pos = [float(px), float(py)]
                        card_scale = HOLD_SCALE
                        card_angle = 0.0

            elif state == "HOLDING":
                if both_palms_open:
                    state = "SLAMMING"
                    state_start = now
                    slam_start_pos = list(card_pos)
                    slam_start_scale = card_scale
                    slam_target_angle = -10.0
                elif pinching_now:
                    px, py = action_hand["pinch_pos"]
                    vx = (px - card_pos[0]) / dt
                    card_pos[0] += (px - card_pos[0]) * 0.45
                    card_pos[1] += (py - card_pos[1]) * 0.45
                    target_angle = max(-24.0, min(24.0, -vx * 0.014))
                    card_angle += (target_angle - card_angle) * 0.25
                else:
                    # Unpinched without opening both palms -> return card to idle
                    state = "IDLE"

            elif state == "SLAMMING":
                slam_dur = 0.16
                p = min(1.0, (now - state_start) / slam_dur)
                ease = p * p * (3.0 - 2.0 * p)
                target_scale = (h * SLAM_HEIGHT_RATIO) / reverse_card.shape[0]

                card_pos[0] = slam_start_pos[0] + (w * 0.5 - slam_start_pos[0]) * ease
                card_pos[1] = slam_start_pos[1] + (h * 0.5 - slam_start_pos[1]) * ease
                card_scale = slam_start_scale + (target_scale - slam_start_scale) * ease
                card_angle = card_angle + (slam_target_angle - card_angle) * ease

                if p >= 1.0:
                    state = "STUCK"
                    state_start = now
                    shake_until = now + 0.18
                    flash_alpha = 0.35

            elif state == "STUCK":
                if any_peace:
                    state = "FINALE"
                    state_start = now
                elif now - state_start >= 1.15:
                    state = "SLIDING"
                    state_start = now
                    slide_vy = 90.0

            elif state == "SLIDING":
                if any_peace:
                    state = "FINALE"
                    state_start = now
                else:
                    slide_vy += 1700.0 * dt
                    card_pos[1] += slide_vy * dt
                    card_angle += 14.0 * dt
                    if card_pos[1] - (reverse_card.shape[0] * card_scale * 0.6) > h:
                        state = "IDLE"

            elif state == "FINALE":
                if now - state_start >= 1.25:
                    state = "IDLE"

            was_pinched = pinching_now

            # Render Scene
            if show_skeleton:
                draw_lilac_skeleton(frame, hands, now)

            if deck_visible and deck_pos is not None:
                dx, dy = int(deck_pos[0]), int(deck_pos[1])
                bob = math.sin(now * 4.5) * 3.0
                overlay_rgba(frame, card_back, dx - 4, dy + 4 + bob, scale=DECK_SCALE, angle_deg=-4)
                overlay_rgba(frame, card_back, dx - 2, dy + 2 + bob, scale=DECK_SCALE, angle_deg=-2)
                overlay_rgba(frame, card_back, dx, dy + bob, scale=DECK_SCALE, angle_deg=0)

                if state == "IDLE":
                    cv2.putText(
                        frame,
                        "PINCH TO DRAW",
                        (dx - 52, dy + 82),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        LILAC_BRIGHT,
                        1,
                        cv2.LINE_AA,
                    )

            if state in ("HOLDING", "SLAMMING", "STUCK", "SLIDING", "FINALE"):
                overlay_rgba(
                    frame,
                    reverse_card,
                    int(card_pos[0]),
                    int(card_pos[1]),
                    scale=card_scale,
                    angle_deg=card_angle,
                )

            if state == "FINALE":
                draw_huge_reverse_banner(frame, w, h, now - state_start)

            if flash_alpha > 0.01:
                white = np.full_like(frame, 255)
                cv2.addWeighted(white, flash_alpha, frame, 1.0 - flash_alpha, 0, frame)
                flash_alpha *= 0.72

            if now < shake_until:
                mag = int(11 * ((shake_until - now) / 0.18))
                sx = int(math.sin(now * 95.0) * mag)
                sy = int(math.cos(now * 110.0) * mag)
                M = np.float32([[1, 0, sx], [0, 1, sy]])
                frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)

            mode_txt = "Deck: Corner [d]" if corner_deck_mode else "Deck: Open Palm [d]"
            cv2.putText(frame, mode_txt, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, LILAC_BRIGHT, 1, cv2.LINE_AA)

            cv2.imshow("UNO Reverse Screen-Slap", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("d"):
                corner_deck_mode = not corner_deck_mode
            elif key == ord("s"):
                show_skeleton = not show_skeleton

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
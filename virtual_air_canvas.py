"""
================================================================================
  VIRTUAL AIR CANVAS — OpenCV + MediaPipe
================================================================================
  Features:
    • Hand tracking via MediaPipe Hands (index finger = pen)
    • Selection Mode: Index + Middle finger up  → hover toolbar to pick color/eraser
    • Drawing Mode:  Only Index finger up       → draw smooth lines
    • Persistent canvas overlaid on live webcam feed
    • Distance-based smoothing for fluid lines
    • Horizontal mirror so movements feel natural
    • Press 's' to save canvas  |  'c' to clear canvas  |  'q' to quit

  Requirements:
    pip install opencv-python mediapipe numpy
================================================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
WEBCAM_INDEX      = 0          # Change if you have multiple cameras
FRAME_WIDTH       = 1280
FRAME_HEIGHT      = 720

HEADER_HEIGHT     = 100        # Height of the toolbar/header strip
SMOOTHING_FACTOR  = 0.65       # EMA weight for smoothing (0 = no smooth, 1 = no draw)
MIN_DRAW_DIST     = 5          # Min pixel distance before a new segment is drawn
BRUSH_THICKNESS   = 10         # Drawing brush radius
ERASER_THICKNESS  = 50         # Eraser radius
FINGERTIP_RADIUS  = 12         # Circle drawn at fingertip in drawing mode

# Toolbar color boxes  (label, BGR color, box x-start, box x-end)
TOOLBAR_ITEMS = [
    {"label": "RED",    "color": (0,   0,   220), "x1":   0, "x2": 320},
    {"label": "BLUE",   "color": (220, 50,   0 ), "x1": 320, "x2": 640},
    {"label": "GREEN",  "color": (0,  200,  50 ), "x1": 640, "x2": 960},
    {"label": "ERASER", "color": (255, 255, 255), "x1": 960, "x2": 1280},
]

FONT            = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE      = 1.1
FONT_THICKNESS  = 2

# ─────────────────────────────────────────────
#  MEDIAPIPE SETUP
# ─────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
)

# ─────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────

def draw_toolbar(frame: np.ndarray, active_color: tuple, is_eraser: bool) -> np.ndarray:
    """
    Renders the toolbar header at the top of the frame.
    Highlights the currently selected tool with a bright border.
    """
    overlay = frame.copy()

    for item in TOOLBAR_ITEMS:
        x1, x2 = item["x1"], item["x2"]
        color   = item["color"]
        label   = item["label"]
        is_active = (is_eraser and label == "ERASER") or \
                    (not is_eraser and color == active_color and label != "ERASER")

        # Draw filled box
        cv2.rectangle(overlay, (x1, 0), (x2, HEADER_HEIGHT), color, -1)

        # Draw a subtle dark gradient feel with a bottom border
        cv2.rectangle(overlay, (x1, HEADER_HEIGHT - 8), (x2, HEADER_HEIGHT),
                      (30, 30, 30), -1)

        # Active item glowing border
        if is_active:
            cv2.rectangle(overlay, (x1 + 4, 4), (x2 - 4, HEADER_HEIGHT - 4),
                          (255, 255, 255), 5)

        # Label text (centered)
        text_size, _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
        tx = x1 + (x2 - x1 - text_size[0]) // 2
        ty = (HEADER_HEIGHT + text_size[1]) // 2 - 4
        # Shadow
        cv2.putText(overlay, label, (tx + 2, ty + 2), FONT,
                    FONT_SCALE, (0, 0, 0), FONT_THICKNESS + 1, cv2.LINE_AA)
        # Main text
        txt_color = (0, 0, 0) if label == "ERASER" else (255, 255, 255)
        cv2.putText(overlay, label, (tx, ty), FONT,
                    FONT_SCALE, txt_color, FONT_THICKNESS, cv2.LINE_AA)

        # Separator line between boxes
        if x2 < FRAME_WIDTH:
            cv2.line(overlay, (x2, 0), (x2, HEADER_HEIGHT), (50, 50, 50), 2)

    # Blend for slight transparency
    cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
    return frame


def get_finger_states(hand_landmarks, frame_w: int, frame_h: int):
    """
    Returns a dict with positions and finger states.
    Landmark indices:
      4  = Thumb tip          8  = Index tip
      12 = Middle tip         16 = Ring tip   20 = Pinky tip
      6  = Index PIP (joint)  10 = Middle PIP
    A finger is 'up' if its tip y < its PIP joint y (in image coords).
    """
    lm = hand_landmarks.landmark

    def px(lm_point):
        return int(lm_point.x * frame_w), int(lm_point.y * frame_h)

    index_tip   = px(lm[8])
    middle_tip  = px(lm[12])
    index_pip   = px(lm[6])
    middle_pip  = px(lm[10])

    index_up  = lm[8].y  < lm[6].y   # tip higher than PIP → finger is up
    middle_up = lm[12].y < lm[10].y

    return {
        "index_tip":  index_tip,
        "middle_tip": middle_tip,
        "index_up":   index_up,
        "middle_up":  middle_up,
    }


def smooth_point(prev: tuple, curr: tuple, alpha: float) -> tuple:
    """
    Exponential Moving Average (EMA) smoothing.
    alpha = SMOOTHING_FACTOR (higher = more smoothing, slower response)
    """
    if prev is None:
        return curr
    sx = int(alpha * prev[0] + (1 - alpha) * curr[0])
    sy = int(alpha * prev[1] + (1 - alpha) * curr[1])
    return (sx, sy)


def point_distance(p1: tuple, p2: tuple) -> float:
    """Euclidean distance between two 2-D points."""
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


def pick_toolbar_item(x: int):
    """
    Given an x-coordinate in the header zone, return the matching toolbar item
    or None if no match.
    """
    for item in TOOLBAR_ITEMS:
        if item["x1"] <= x < item["x2"]:
            return item
    return None


def overlay_canvas(frame: np.ndarray, canvas: np.ndarray) -> np.ndarray:
    """
    Merge the drawing canvas onto the webcam frame.
    Pixels on the canvas that are NOT black get blended/painted onto the frame.
    """
    # Create a mask where the canvas has any non-zero content
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
    mask_inv  = cv2.bitwise_not(mask)

    frame_bg  = cv2.bitwise_and(frame,  frame,  mask=mask_inv)  # frame where no drawing
    canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)       # drawing pixels only
    combined  = cv2.add(frame_bg, canvas_fg)
    return combined


def draw_hud(frame: np.ndarray, mode: str, color: tuple,
             is_eraser: bool, fps: float) -> None:
    """
    Draws a small HUD (Heads Up Display) at the bottom-left of the frame
    showing current mode, active color, and FPS.
    """
    h = frame.shape[0]
    hud_y = h - 20

    # Mode badge
    mode_color  = (0, 255, 180) if mode == "DRAWING" else (0, 180, 255)
    mode_label  = f"Mode: {mode}"
    cv2.putText(frame, mode_label, (15, hud_y), FONT, 0.65,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, mode_label, (15, hud_y), FONT, 0.65,
                mode_color, 2, cv2.LINE_AA)

    # FPS
    fps_label = f"FPS: {fps:.0f}"
    cv2.putText(frame, fps_label, (FRAME_WIDTH - 130, hud_y), FONT, 0.65,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, fps_label, (FRAME_WIDTH - 130, hud_y), FONT, 0.65,
                (220, 220, 0), 2, cv2.LINE_AA)

    # Color swatch
    if not is_eraser:
        cv2.rectangle(frame, (220, hud_y - 16), (246, hud_y + 4), color, -1)
        cv2.rectangle(frame, (220, hud_y - 16), (246, hud_y + 4), (200, 200, 200), 1)


# ─────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────

def main():
    # --- Camera setup ---
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check WEBCAM_INDEX.")
        return

    # Persistent drawing canvas (black background, BGR)
    canvas = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

    # State
    draw_color      = TOOLBAR_ITEMS[0]["color"]  # default: RED
    is_eraser       = False
    prev_point      = None      # last smoothed drawing point
    smoothed_point  = None      # current smoothed fingertip position

    prev_time       = time.time()

    print("=" * 55)
    print("  Virtual Air Canvas — Ready!")
    print("  Controls:")
    print("    Index + Middle UP  → Selection Mode (toolbar)")
    print("    Only Index UP      → Drawing Mode")
    print("    's'                → Save canvas to PNG")
    print("    'c'                → Clear canvas")
    print("    'q' / ESC          → Quit")
    print("=" * 55)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        # Mirror horizontally for natural feel
        frame = cv2.flip(frame, 1)
        frame_h, frame_w = frame.shape[:2]

        # Convert to RGB for MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results   = hands_detector.process(rgb_frame)
        rgb_frame.flags.writeable = True

        # ── FPS calculation ──────────────────────────────────────────
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time

        # ── Hand Landmark Processing ─────────────────────────────────
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                # Draw subtle skeleton on the frame
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                fingers = get_finger_states(hand_landmarks, frame_w, frame_h)
                index_tip  = fingers["index_tip"]
                index_up   = fingers["index_up"]
                middle_up  = fingers["middle_up"]

                # EMA Smoothing on the fingertip position
                smoothed_point = smooth_point(smoothed_point, index_tip,
                                              SMOOTHING_FACTOR)
                sx, sy = smoothed_point

                # ── SELECTION MODE: both index + middle up ────────────
                if index_up and middle_up:
                    mode = "SELECT"
                    prev_point = None  # reset drawing anchor

                    # Draw a "cursor" indicator between the two fingertips
                    mid_tip = fingers["middle_tip"]
                    cx = (sx + mid_tip[0]) // 2
                    cy = (sy + mid_tip[1]) // 2
                    cv2.circle(frame, (cx, cy), 10, (255, 255, 0), cv2.FILLED)
                    cv2.circle(frame, (cx, cy), 12, (200, 200, 0), 2)

                    # Toolbar interaction — only when cursor is in header zone
                    if sy < HEADER_HEIGHT:
                        item = pick_toolbar_item(sx)
                        if item:
                            if item["label"] == "ERASER":
                                is_eraser  = True
                            else:
                                draw_color = item["color"]
                                is_eraser  = False

                # ── DRAWING MODE: only index finger up ────────────────
                elif index_up and not middle_up:
                    mode = "DRAWING"

                    # Show fingertip circle
                    tip_color = (255, 255, 255) if is_eraser else draw_color
                    radius    = ERASER_THICKNESS if is_eraser else FINGERTIP_RADIUS
                    cv2.circle(frame, (sx, sy), radius, tip_color, cv2.FILLED)
                    cv2.circle(frame, (sx, sy), radius + 2, (80, 80, 80), 2)

                    # Only draw BELOW the toolbar
                    if sy > HEADER_HEIGHT:
                        if prev_point is None:
                            prev_point = (sx, sy)  # anchor first point

                        # Distance gate: avoid drawing micro-jitter dots
                        dist = point_distance(prev_point, (sx, sy))
                        if dist >= MIN_DRAW_DIST:
                            if is_eraser:
                                # Eraser: draw black circle on canvas
                                cv2.circle(canvas, (sx, sy),
                                           ERASER_THICKNESS, (0, 0, 0), -1)
                            else:
                                # Draw a line from previous to current point
                                cv2.line(canvas, prev_point, (sx, sy),
                                         draw_color, BRUSH_THICKNESS,
                                         lineType=cv2.LINE_AA)
                                # Optional: filled circle at joints for smoother look
                                cv2.circle(canvas, (sx, sy),
                                           BRUSH_THICKNESS // 2,
                                           draw_color, -1)
                            prev_point = (sx, sy)
                    else:
                        # Finger in toolbar zone → do not draw, reset anchor
                        prev_point = None

                else:
                    # No recognised gesture
                    mode       = "IDLE"
                    prev_point = None

        else:
            # No hand detected
            mode       = "IDLE"
            prev_point = None

        # ── Composite: webcam + canvas overlay ──────────────────────
        combined = overlay_canvas(frame, canvas)

        # ── Render toolbar on top ────────────────────────────────────
        combined = draw_toolbar(combined, draw_color, is_eraser)

        # ── HUD ──────────────────────────────────────────────────────
        draw_hud(combined, mode if results.multi_hand_landmarks else "NO HAND",
                 draw_color, is_eraser, fps)

        # ── Key Handling ─────────────────────────────────────────────
        cv2.imshow("Virtual Air Canvas  |  s=Save  c=Clear  q=Quit", combined)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):          # 'q' or ESC → quit
            print("[INFO] Quitting.")
            break

        elif key == ord('c'):              # 'c' → clear canvas
            canvas = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            prev_point     = None
            smoothed_point = None
            print("[INFO] Canvas cleared.")

        elif key == ord('s'):              # 's' → save canvas to file
            filename = f"air_canvas_{time.strftime('%Y%m%d_%H%M%S')}.png"
            save_path = os.path.join(os.getcwd(), filename)
            cv2.imwrite(save_path, canvas)
            print(f"[INFO] Canvas saved → {save_path}")

    # ── Cleanup ──────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()
    print("[INFO] Resources released. Goodbye!")


# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()

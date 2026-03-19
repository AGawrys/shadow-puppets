from __future__ import annotations

import os
import time
from pathlib import Path

import cv2

_cache_dir = Path(__file__).resolve().parent / ".cache" / "matplotlib"
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_dir))

import mediapipe as mp
import numpy as np

from animals import Bunny, Dog


def _to_px(lm, w: int, h: int) -> tuple[int, int]:
    return int(lm.x * w), int(lm.y * h)


def finger_extended(hand_lms, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    """
    Heuristic: finger is "extended" if the tip is higher (smaller y)
    than PIP and MCP in image coords (origin at top-left).
    """
    tip = hand_lms.landmark[tip_idx]
    pip = hand_lms.landmark[pip_idx]
    mcp = hand_lms.landmark[mcp_idx]
    return (tip.y < pip.y) and (pip.y < mcp.y)


def finger_curled(hand_lms, tip_idx: int, pip_idx: int) -> bool:
    tip = hand_lms.landmark[tip_idx]
    pip = hand_lms.landmark[pip_idx]
    return tip.y > pip.y


def is_peace_sign(hand_lms) -> bool:
    # MediaPipe Hands landmark indices
    # https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
    idx_ext = finger_extended(hand_lms, tip_idx=8, pip_idx=6, mcp_idx=5)
    mid_ext = finger_extended(hand_lms, tip_idx=12, pip_idx=10, mcp_idx=9)
    ring_curled = finger_curled(hand_lms, tip_idx=16, pip_idx=14)
    pinky_curled = finger_curled(hand_lms, tip_idx=20, pip_idx=18)
    return idx_ext and mid_ext and ring_curled and pinky_curled


def _dist(a, b) -> float:
    return float(np.hypot(a.x - b.x, a.y - b.y))


def is_sideways_thumb_up_tucked_index(hand_lms) -> bool:
    """
    Sideways hand + thumb up + index bent/tucked (others tucked).
    Heuristic (works best with palm roughly facing camera):
    - Palm is sideways: index MCP to pinky MCP is mostly horizontal
    - Thumb extended "up": thumb tip higher than thumb IP (y smaller)
    - Index curled and near palm
    - Middle/ring/pinky curled
    """
    lm = hand_lms.landmark
    wrist = lm[0]
    idx_mcp = lm[5]
    pinky_mcp = lm[17]

    palm_dx = abs(idx_mcp.x - pinky_mcp.x)
    palm_dy = abs(idx_mcp.y - pinky_mcp.y)
    sideways = palm_dx > (palm_dy * 1.3)

    thumb_tip = lm[4]
    thumb_ip = lm[3]
    thumb_up = (thumb_tip.y < thumb_ip.y) and (thumb_tip.y < wrist.y)

    index_curled = finger_curled(hand_lms, tip_idx=8, pip_idx=6)
    index_tucked = _dist(lm[8], wrist) < 0.22  # normalized distance

    mid_curled = finger_curled(hand_lms, tip_idx=12, pip_idx=10)
    ring_curled = finger_curled(hand_lms, tip_idx=16, pip_idx=14)
    pinky_curled = finger_curled(hand_lms, tip_idx=20, pip_idx=18)

    return sideways and thumb_up and index_curled and index_tucked and mid_curled and ring_curled and pinky_curled


def draw_hand_skeleton(frame: np.ndarray, hand_lms) -> None:
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    mp_hands = mp.solutions.hands
    mp_drawing.draw_landmarks(
        frame,
        hand_lms,
        mp_hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style(),
    )

def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera (cv2.VideoCapture(0)).")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    bunny = Bunny()
    dog = Dog()
    last_time = time.time()
    peace_last_seen = 0.0
    peace_hold_s = 0.12  # debounce to reduce flicker
    bunny_cooldown_s = 1.0
    dog_cooldown_s = 1.2
    last_bunny_trigger = -999.0
    last_dog_trigger = -999.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        now = time.time()
        dt = now - last_time
        last_time = now

        peace = False
        dog_gesture = False
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if res.multi_hand_landmarks:
            hand_lms = res.multi_hand_landmarks[0]
            draw_hand_skeleton(frame, hand_lms)
            peace = is_peace_sign(hand_lms)
            dog_gesture = is_sideways_thumb_up_tucked_index(hand_lms)

        if peace:
            peace_last_seen = now

        peace_stable = (now - peace_last_seen) <= peace_hold_s
        can_bunny = (now - last_bunny_trigger) >= bunny_cooldown_s
        can_dog = (now - last_dog_trigger) >= dog_cooldown_s

        if peace_stable and can_bunny and not bunny.active:
            bunny.start(frame_w=w, base_y=int(h * 0.88))
            last_bunny_trigger = now

        if dog_gesture and can_dog and not dog.active:
            dog.start(frame_w=w, frame_h=h)
            last_dog_trigger = now

        bunny.update(dt, frame_w=w)
        if bunny.active:
            bunny.draw(frame, mirrored=True)

        dog.update(dt)
        if dog.active:
            dog.draw(frame)

        label = "PEACE: ON" if peace else "PEACE: off"
        label2 = "DOG: ON" if dog_gesture else "DOG: off"
        cv2.putText(
            frame,
            f"{label}  {label2}  (q to quit)",
            (14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 0) if peace else (220, 220, 220),
            2,
            lineType=cv2.LINE_AA,
        )

        cv2.imshow("shadow-puppet", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    hands.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


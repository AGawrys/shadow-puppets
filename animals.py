from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


def _circle(img, center, r, color, thickness=-1):
    cv2.circle(img, center, r, color, thickness, lineType=cv2.LINE_AA)


def _ellipse(img, center, axes, angle, start, end, color, thickness=-1):
    cv2.ellipse(img, center, axes, angle, start, end, color, thickness, lineType=cv2.LINE_AA)


def composite_bgr_on_frame(frame: np.ndarray, overlay_rgba: np.ndarray, x0: int, y0: int) -> None:
    """
    Alpha-composite an RGBA overlay onto a BGR frame at (x0, y0).
    Overlay is clipped to the frame bounds.
    """
    fh, fw = frame.shape[:2]
    oh, ow = overlay_rgba.shape[:2]

    x1 = max(0, x0)
    y1 = max(0, y0)
    x2 = min(fw, x0 + ow)
    y2 = min(fh, y0 + oh)
    if x2 <= x1 or y2 <= y1:
        return

    ox1 = x1 - x0
    oy1 = y1 - y0
    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)

    roi = frame[y1:y2, x1:x2]
    patch = overlay_rgba[oy1:oy2, ox1:ox2]
    alpha = (patch[:, :, 3:4].astype(np.float32)) / 255.0
    rgb = patch[:, :, :3].astype(np.float32)
    roi_f = roi.astype(np.float32)
    roi[:] = (roi_f * (1.0 - alpha) + rgb * alpha).astype(np.uint8)


def _overlay_canvas(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w, h = size
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    return canvas, alpha


def _mark_alpha(alpha: np.ndarray, mask_img: np.ndarray) -> None:
    gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    alpha[:] = np.maximum(alpha, gray)


@dataclass
class Bunny:
    x: float = -200.0
    y: float = 0.0
    vx: float = -420.0  # px/s (right -> left)
    t: float = 0.0
    active: bool = False
    started_at: float = 0.0

    def start(self, frame_w: int, base_y: float) -> None:
        self.x = frame_w + 220
        self.y = base_y
        self.t = 0.0
        self.active = True
        self.started_at = time.time()

    def update(self, dt: float, frame_w: int) -> None:
        if not self.active:
            return
        self.t += dt
        self.x += self.vx * dt
        if self.x < -220:
            self.active = False

    def draw(self, frame: np.ndarray, mirrored: bool = False) -> None:
        hop_phase = (self.t * 2.4) % 1.0
        draw_bunny(frame, int(self.x), int(self.y), hop_phase=hop_phase, mirrored=mirrored)


def draw_bunny(frame: np.ndarray, x: int, y: int, hop_phase: float, mirrored: bool = False) -> None:
    bob = int(18 * np.sin(hop_phase * 2 * np.pi))
    y0 = y - bob

    ow, oh = 170, 170
    canvas, alpha = _overlay_canvas((ow, oh))

    lx, ly = 20, oh - 15

    body_color = (245, 245, 245)
    outline = (40, 40, 40)
    pink = (190, 160, 220)

    body_center = (lx + 70, ly - 45)
    tmp = np.zeros_like(canvas)
    _ellipse(tmp, body_center, (58, 40), 0, 0, 360, (255, 255, 255), -1)
    _mark_alpha(alpha, tmp)
    _ellipse(canvas, body_center, (58, 40), 0, 0, 360, body_color, -1)
    _ellipse(canvas, body_center, (58, 40), 0, 0, 360, outline, 2)

    head_center = (lx + 25, ly - 70)
    tmp = np.zeros_like(canvas)
    _circle(tmp, head_center, 30, (255, 255, 255), -1)
    _mark_alpha(alpha, tmp)
    _circle(canvas, head_center, 30, body_color, -1)
    _circle(canvas, head_center, 30, outline, 2)

    ear1_center = (lx + 10, ly - 120)
    ear2_center = (lx + 40, ly - 125)
    tmp = np.zeros_like(canvas)
    _ellipse(tmp, ear1_center, (12, 40), 10, 0, 360, (255, 255, 255), -1)
    _ellipse(tmp, ear2_center, (12, 42), -10, 0, 360, (255, 255, 255), -1)
    _mark_alpha(alpha, tmp)
    _ellipse(canvas, ear1_center, (12, 40), 10, 0, 360, body_color, -1)
    _ellipse(canvas, ear2_center, (12, 42), -10, 0, 360, body_color, -1)
    _ellipse(canvas, ear1_center, (12, 40), 10, 0, 360, outline, 2)
    _ellipse(canvas, ear2_center, (12, 42), -10, 0, 360, outline, 2)
    _ellipse(canvas, ear1_center, (6, 26), 10, 0, 360, pink, -1)
    _ellipse(canvas, ear2_center, (6, 28), -10, 0, 360, pink, -1)

    tail_center = (lx + 120, ly - 55)
    tmp = np.zeros_like(canvas)
    _circle(tmp, tail_center, 14, (255, 255, 255), -1)
    _mark_alpha(alpha, tmp)
    _circle(canvas, tail_center, 14, body_color, -1)
    _circle(canvas, tail_center, 14, outline, 2)

    foot1 = (lx + 60, ly - 10)
    foot2 = (lx + 95, ly - 10)
    tmp = np.zeros_like(canvas)
    _ellipse(tmp, foot1, (18, 10), 0, 0, 360, (255, 255, 255), -1)
    _ellipse(tmp, foot2, (18, 10), 0, 0, 360, (255, 255, 255), -1)
    _mark_alpha(alpha, tmp)
    _ellipse(canvas, foot1, (18, 10), 0, 0, 360, body_color, -1)
    _ellipse(canvas, foot2, (18, 10), 0, 0, 360, body_color, -1)
    _ellipse(canvas, foot1, (18, 10), 0, 0, 360, outline, 2)
    _ellipse(canvas, foot2, (18, 10), 0, 0, 360, outline, 2)

    eye1 = (head_center[0] - 10, head_center[1] - 6)
    eye2 = (head_center[0] + 10, head_center[1] - 6)
    _circle(canvas, eye1, 3, outline, -1)
    _circle(canvas, eye2, 3, outline, -1)
    nose = (head_center[0], head_center[1] + 6)
    _circle(canvas, nose, 3, (120, 120, 160), -1)

    overlay = np.dstack([canvas, alpha])
    if mirrored:
        overlay = cv2.flip(overlay, 1)

    x0 = x - lx
    y0_top = y0 - ly
    composite_bgr_on_frame(frame, overlay, x0, y0_top)


@dataclass
class Dog:
    t: float = 0.0
    active: bool = False
    started_at: float = 0.0
    duration_s: float = 1.6
    x: float = 0.0
    base_y: float = 0.0

    def start(self, frame_w: int, frame_h: int) -> None:
        self.t = 0.0
        self.active = True
        self.started_at = time.time()
        self.x = frame_w * 0.5
        self.base_y = frame_h * 0.86

    def update(self, dt: float) -> None:
        if not self.active:
            return
        self.t += dt
        if self.t >= self.duration_s:
            self.active = False

    def draw(self, frame: np.ndarray) -> None:
        if not self.active:
            return
        draw_dog_popup(frame, int(self.x), int(self.base_y), t=self.t, duration_s=self.duration_s)


def _ease_in_out(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 - 0.5 * np.cos(np.pi * u)


def draw_dog_popup(frame: np.ndarray, x: int, base_y: int, t: float, duration_s: float) -> None:
    """
    Dog pops up from bottom, wags tail, then drops back down.
    """
    ow, oh = 240, 220
    canvas, alpha = _overlay_canvas((ow, oh))

    # Timeline: up (0-0.35), hold/wag (0.35-0.75), down (0.75-1.0)
    u = t / max(duration_s, 1e-6)
    if u < 0.35:
        p = _ease_in_out(u / 0.35)
    elif u < 0.75:
        p = 1.0
    else:
        p = 1.0 - _ease_in_out((u - 0.75) / 0.25)

    # p=0 hidden, p=1 fully visible
    rise_px = 170
    y0 = int(base_y + (1.0 - p) * rise_px)

    lx, ly = 30, oh - 20

    fur = (90, 135, 170)  # warm brown-ish (BGR)
    fur2 = (70, 105, 135)
    outline = (30, 30, 30)
    tongue = (120, 110, 210)

    def stamp(mask_draw_fn):
        tmp = np.zeros_like(canvas)
        mask_draw_fn(tmp)
        _mark_alpha(alpha, tmp)

    # Body
    body_center = (lx + 110, ly - 60)
    stamp(lambda img: _ellipse(img, body_center, (80, 48), 0, 0, 360, (255, 255, 255), -1))
    _ellipse(canvas, body_center, (80, 48), 0, 0, 360, fur, -1)
    _ellipse(canvas, body_center, (80, 48), 0, 0, 360, outline, 2)

    # Head
    head_center = (lx + 55, ly - 85)
    stamp(lambda img: _circle(img, head_center, 34, (255, 255, 255), -1))
    _circle(canvas, head_center, 34, fur, -1)
    _circle(canvas, head_center, 34, outline, 2)

    # Ear
    ear_center = (lx + 32, ly - 120)
    stamp(lambda img: _ellipse(img, ear_center, (18, 40), 20, 0, 360, (255, 255, 255), -1))
    _ellipse(canvas, ear_center, (18, 40), 20, 0, 360, fur2, -1)
    _ellipse(canvas, ear_center, (18, 40), 20, 0, 360, outline, 2)

    # Legs
    for dx in (80, 120, 150):
        leg_top = (lx + dx, ly - 25)
        leg_bot = (lx + dx, ly)
        stamp(lambda img, a=leg_top, b=leg_bot: cv2.line(img, a, b, (255, 255, 255), 14, lineType=cv2.LINE_AA))
        cv2.line(canvas, leg_top, leg_bot, fur2, 14, lineType=cv2.LINE_AA)
        cv2.line(canvas, leg_top, leg_bot, outline, 2, lineType=cv2.LINE_AA)

    # Tail wag
    wag = np.sin(t * 16.0) * 28.0
    tail_base = (lx + 185, ly - 80)
    tail_end = (int(tail_base[0] + 55 * np.cos(np.deg2rad(wag))), int(tail_base[1] - 55 * np.sin(np.deg2rad(wag))))
    stamp(lambda img: cv2.line(img, tail_base, tail_end, (255, 255, 255), 12, lineType=cv2.LINE_AA))
    cv2.line(canvas, tail_base, tail_end, fur2, 12, lineType=cv2.LINE_AA)
    cv2.line(canvas, tail_base, tail_end, outline, 2, lineType=cv2.LINE_AA)

    # Face
    _circle(canvas, (head_center[0] - 10, head_center[1] - 6), 4, outline, -1)
    _circle(canvas, (head_center[0] + 10, head_center[1] - 6), 4, outline, -1)
    snout = (head_center[0] + 12, head_center[1] + 14)
    stamp(lambda img: _ellipse(img, snout, (20, 16), 0, 0, 360, (255, 255, 255), -1))
    _ellipse(canvas, snout, (20, 16), 0, 0, 360, (210, 220, 230), -1)
    _ellipse(canvas, snout, (20, 16), 0, 0, 360, outline, 2)
    _circle(canvas, (snout[0] + 6, snout[1] - 2), 4, outline, -1)

    # Tongue (quick "bark" vibe)
    bark_pulse = 0.5 + 0.5 * np.sin(t * 10.0)
    tongue_len = int(10 + 10 * bark_pulse)
    tongue_center = (snout[0] + 6, snout[1] + 10)
    stamp(lambda img: _ellipse(img, tongue_center, (8, tongue_len), 0, 0, 360, (255, 255, 255), -1))
    _ellipse(canvas, tongue_center, (8, tongue_len), 0, 0, 360, tongue, -1)

    overlay = np.dstack([canvas, alpha])
    x0 = int(x - (ow / 2))
    y0_top = int(y0 - oh)
    composite_bgr_on_frame(frame, overlay, x0, y0_top)


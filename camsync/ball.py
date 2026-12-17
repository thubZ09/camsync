from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class BallParams:
    hsv_lo: tuple = (20, 60, 60)
    hsv_hi: tuple = (50, 255, 255)
    diff: int = 14
    bg_rate: float = 0.02
    min_area: float = 6.0
    max_area: float = 40000.0
    gate: float = 0.25
    memory: int = 3

class BallTracker:
    def __init__(self, params, scale):
        self.p = params
        self.scale = scale
        self.bg = None
        self.obs = []
        self.last = None
        self.age = 10**9
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    def update(self, rgb, gray):
        p = self.p
        if self.bg is None:
            self.bg = gray.astype(np.float32)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        color = cv2.inRange(hsv, p.hsv_lo, p.hsv_hi)
        motion = (cv2.absdiff(gray, cv2.convertScaleAbs(self.bg)) > p.diff).astype(np.uint8) * 255
        motion = cv2.dilate(motion, self.kernel)
        cv2.accumulateWeighted(gray, self.bg, p.bg_rate)
        mask = cv2.morphologyEx(cv2.bitwise_and(color, motion), cv2.MORPH_OPEN, self.kernel)
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
        best, best_score = None, -np.inf
        diag = np.hypot(*gray.shape)
        Hs, Ws = gray.shape
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            x0, y0, bw, bh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
            if x0 <= 0 or y0 <= 0 or x0 + bw >= Ws or y0 + bh >= Hs:
                continue
            if not p.min_area * self.scale**2 <= a <= p.max_area * self.scale**2:
                continue
            score = float(a)
            if self.last is not None and self.age <= p.memory:
                d = np.hypot(*(cen[k] - self.last)) / diag
                if d > p.gate:
                    continue
                score = -d
            if score > best_score:
                best, best_score = k, score
        if best is None:
            self.obs.append((np.nan, np.nan, np.nan))
            self.age += 1
            return
        ys, xs = np.nonzero(lab == best)
        cx, cy = xs.mean() + 0.5, ys.mean() + 0.5
        self.obs.append((cx, cy, np.sqrt(len(xs) / np.pi)))
        self.last = np.array([cx, cy])
        self.age = 0
    def result(self):
        return np.asarray(self.obs, float).reshape(-1, 3)

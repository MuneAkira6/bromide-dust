"""Simulated scans: one print, dust on the glass that changes with every scan, dust stuck to the print that does not."""
import cv2
import numpy as np


def make_print(height=1500, width=1100, seed=0):
    """Something to scan: a dark backdrop with a few soft bright shapes and fine detail to align on."""
    r = np.random.default_rng(seed)
    img = np.full((height, width, 3), (46, 34, 30), np.float32)
    for _ in range(14):
        c = int(r.integers(80, width - 80)), int(r.integers(height // 3, height - 60))
        axes = int(r.integers(30, 150)), int(r.integers(20, 110))
        cv2.ellipse(img, c, axes, float(r.uniform(0, 180)), 0, 360, r.uniform(60, 220, 3).tolist(), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    for _ in range(260):
        p = r.integers((40, height // 3), (width - 40, height - 40), 2)
        q = p + r.integers(-45, 45, 2)
        cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), r.uniform(20, 230, 3).tolist(), int(r.integers(2, 5)), cv2.LINE_AA)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


def add_dust(img, count, r, area=None):
    """White specks and curled fibres. Returns (image, mask). area: (y0, y1, x0, x1) to stay inside."""
    H, W = img.shape[:2]
    y0, y1, x0, x1 = area or (20, H - 20, 20, W - 20)
    layer = np.zeros((H, W), np.float32)
    for i in range(count):
        x, y = r.uniform(x0, x1), r.uniform(y0, y1)
        if i % 5:
            cv2.circle(layer, (int(x * 16), int(y * 16)), int(r.uniform(0.9, 2.4) * 16), float(r.uniform(0.35, 0.8)), -1, cv2.LINE_AA, 4)
        else:
            turn = np.cumsum(r.normal(0, 0.35, 14)) + r.uniform(0, 6.3)
            pts = np.cumsum(np.stack([np.cos(turn), np.sin(turn)], 1) * 2.2, 0) + (x, y)
            cv2.polylines(layer, [np.int32(pts * 16)], False, float(r.uniform(0.35, 0.7)), 1, cv2.LINE_AA, 4)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.6)[..., None]
    return img * (1 - layer) + 235 * layer, layer[..., 0] > 0.08


def scan(img, r, angle=0.0, shift=(0, 0), upside_down=False, dust=60, jpeg=95):
    """Lay the print on the glass and scan it. Returns (scan, where the dust on the glass is)."""
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    M[:, 2] += shift
    img = cv2.warpAffine(img.astype(np.float32), M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if upside_down:
        img = img[::-1, ::-1]
    img, mask = add_dust(img, dust, r)
    img = np.clip(img + r.normal(0, 1.6, img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR), mask

"""Is a bright speck dust? A small gradient-boosted tree model for specks that show on every scan.

The labels needed no hand work: a speck on one scan and missing on the others is dust, one that every scan has is
the picture. model.npz holds the trees as plain arrays (no pickle).
"""
from pathlib import Path

import cv2
import numpy as np

from .core import components, ellipse, gradient, heal, luma

_model = None


def score(X):
    """Probability of dust for each row of features."""
    global _model
    if _model is None:
        with np.load(Path(__file__).with_name("model.npz")) as z:
            _model = {k: z[k] for k in z.files}
    m, X = _model, X.astype(np.float64)
    at = np.repeat(m["root"][None], len(X), 0)    # one position per row and tree
    rows = np.arange(len(X))[:, None]
    while (inner := ~m["leaf"][at]).any():
        step = np.where(X[rows, m["feature"][at]] <= m["threshold"][at], m["left"][at], m["right"][at])
        at = np.where(inner, step, at)
    return 1 / (1 + np.exp(-(m["base"] + m["value"][at].sum(1))))


def candidates(img, size=15):
    """Small bright things: a white top-hat with hysteresis. Returns (mask, top-hat, background, noise)."""
    y = luma(img)
    bg = cv2.morphologyEx(y, cv2.MORPH_OPEN, ellipse(size))
    hat = y - bg
    rest = np.abs(hat - cv2.blur(hat, (5, 5)))
    small = cv2.resize(rest, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    med = cv2.medianBlur(np.clip(small * 8, 0, 255).astype(np.uint8), 17).astype(np.float32) / 8
    noise = cv2.resize(med, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR) * 1.4826 + 0.5
    n, lab = cv2.connectedComponents((hat > np.maximum(6, 2.5 * noise)).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[hat > np.maximum(10, 4 * noise)])] = True
    keep[0] = False
    return keep[lab], hat, bg, noise


def features(img, mask, hat, bg, noise):
    """20 numbers per speck: size and shape, strength, sharpness, colour, and what surrounds it."""
    n, lab, st, _ = components(mask)
    if n <= 1:
        return np.zeros((0, 20), np.float32), lab, n
    y, f = luma(img), img.astype(np.float32)
    ground = np.stack([cv2.morphologyEx(f[..., c], cv2.MORPH_OPEN, ellipse(15)) for c in range(3)], -1)
    mean = cv2.blur(bg, (31, 31))
    y8 = np.clip(y, 0, 255).astype(np.uint8)
    m3 = cv2.medianBlur(y8, 3).astype(np.float32)
    # L.A.Cosmic's sharpness ratio (van Dokkum 2001): dust on the glass is in focus, sharper than anything printed.
    fine = np.maximum(m3 - cv2.medianBlur(m3.astype(np.uint8), 7).astype(np.float32), 0.5)
    maps = dict(
        hat=hat, bg=bg, noise=noise, res=f - ground,
        texture=np.sqrt(np.maximum(cv2.blur(bg * bg, (31, 31)) - mean * mean, 0)),
        lap=np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=3)),
        narrow=y - cv2.morphologyEx(y, cv2.MORPH_OPEN, ellipse(5)),
        edge=cv2.distanceTransform((cv2.Canny(np.clip(bg, 0, 255).astype(np.uint8), 20, 60) == 0).astype(np.uint8), cv2.DIST_L2, 3),
        crowd=cv2.blur(mask.astype(np.float32), (61, 61)),
        sat=cv2.cvtColor(np.clip(ground, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32),
        around=cv2.dilate(y, ellipse(31)),
        sharp=np.maximum(-cv2.Laplacian(y, cv2.CV_32F, ksize=1), 0) / fine)
    maps = {k: v.reshape(-1, *v.shape[2:]) for k, v in maps.items()}
    order = np.argsort(lab.ravel(), kind="stable")
    ends = np.searchsorted(lab.ravel()[order], np.arange(n + 1))
    out = np.zeros((n - 1, 20), np.float32)
    for i in range(1, n):
        ii = order[ends[i]:ends[i + 1]]
        m = {k: v[ii] for k, v in maps.items()}
        _, _, w, h, area = st[i]
        yy, xx = np.divmod(ii, mask.shape[1])
        cov = np.cov(np.vstack([xx, yy])) if area > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov + 1e-3 * np.eye(2)))
        peak, r = m["hat"].max(), m["res"].mean(0)
        out[i - 1] = [area, w, h, np.sqrt(ev[1] / ev[0]), peak, m["hat"].mean(), peak / m["noise"].mean(),
                      m["bg"].mean(), m["texture"].mean(), m["lap"].max() / (peak + 1), m["narrow"].max() / (peak + 1),
                      r[0], r[1], r[2], (r.max() - r.min()) / (abs(r).mean() + 1),
                      m["edge"].min(), m["crowd"].mean(), m["sat"].mean(),
                      m["around"].max() - peak - m["bg"].mean(), m["sharp"].max()]
    return out, lab, n


def classify(img, opt):
    """Fix bright specks on dark, even ground that score high enough. Returns (cleaned, changed, flagged)."""
    mask, hat, bg, noise = candidates(img, opt.size)
    X, lab, n = features(img, mask, hat, bg, noise)
    if n <= 1:
        none = np.zeros(mask.shape, bool)
        return img, none, none.copy()
    p = np.concatenate([[0.0], score(X)])
    area = np.bincount(lab.ravel(), minlength=n)
    safe = (cv2.blur(bg, (15, 15)) < opt.dark + 20) & (gradient(bg) < 25)
    auto = (p >= opt.p_auto) & (np.bincount(lab[safe].ravel(), minlength=n) >= 0.9 * area) & (area <= opt.max_area)
    auto[0] = False
    clean, changed = heal(img, auto[lab], avoid=mask)
    return clean, changed, ((p >= 0.5) & ~auto)[lab]

"""The second pass: list what the first pass could not decide as numbered crops, then fix the numbers you give it.

The first pass misses dust that stuck to the print and is on every scan, fibres lying on an outline, and stuck dust
that is darker than the picture (the classifier only looks for bright specks).
"""
import math

import cv2
import numpy as np

from .core import components, dilate, hats, heal, luma, shift_explains, visibility

CELL = 132             # crop size on the sheets, px
MAX_ERROR = 8          # refuse a patch whose surroundings are off by more than this many grey levels
AROUND = [(dy, dx) for dy in range(-36, 37, 3) for dx in range(-36, 37, 3) if max(abs(dy), abs(dx)) >= 9]


def suspects(clean, copies, most=36):
    """Kind A: on this scan, not on another one. Kind B: on every scan, but standing out; the best `most` of them.
    B is ranked by strength / (3 + detail nearby) * narrowness, as dust is narrower than anything printed."""
    y, own = luma(clean), hats(clean)
    both = np.maximum(*own)
    others = [(luma(im), hats(im), v) for _, im, v in copies]
    A, B = [], []
    for side, op in ((0, cv2.MORPH_TOPHAT), (1, cv2.MORPH_BLACKHAT)):
        h = own[side]
        narrow = cv2.morphologyEx(y, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        least = np.full(h.shape, np.inf, np.float32)    # how strong it is, within 3 px, on the cleanest other scan
        for _, theirs, v in others:
            near = cv2.dilate(theirs[side], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            least = np.minimum(least, np.where(v, near, np.inf))
        extra = np.where(np.isfinite(least), h - least, 0)
        for kind, out, mask, seed in (("A", A, extra > 5, extra > 9), ("B", B, h > 7, h > 12)):
            n, lab, st, cen = components(mask)
            hit = np.zeros(n, bool)
            hit[np.unique(lab[seed])] = True
            hit[0] = False
            for i in np.nonzero(hit)[0]:
                x, y0, w, hh, area = st[i]
                if not 4 <= area <= 400 or max(w, hh) > 70:
                    continue
                box = max(0, y0 - 14), min(y.shape[0], y0 + hh + 14), max(0, x - 14), min(y.shape[1], x + w + 14)
                cut = np.s_[box[0]:box[1], box[2]:box[3]]
                spot = lab[cut] == i
                if kind == "A" and any(v[cut][spot].all() and shift_explains(y, yo, box, spot) for yo, _, v in others):
                    continue
                detail = float(np.percentile(both[cut][~dilate(spot, 7)], 85))
                out.append(dict(kind=kind, x=int(cen[i][0]), y=int(cen[i][1]), parts=[(cut, spot)],
                                score=float(narrow[cut][spot].max()) / (3 + detail)))
    out = []
    for r in sorted(A, key=lambda r: -r["score"]) + sorted(B, key=lambda r: -r["score"])[:2 * most]:
        near = next((o for o in out if abs(o["x"] - r["x"]) < 14 and abs(o["y"] - r["y"]) < 14), None)
        if near:                                  # pieces of one fibre
            near["parts"] += r["parts"]
        elif r["kind"] == "A" or sum(o["kind"] == "B" for o in out) < most:
            out.append(r)
    return out


def whole_spot(clean, parts):
    """Grow the pieces that were found to the whole speck or fibre, by at most 12 px."""
    m = np.zeros(clean.shape[:2], bool)
    for cut, spot in parts:
        m[cut] |= spot
    yy, xx = np.nonzero(m)
    cut = np.s_[max(0, yy.min() - 30):yy.max() + 31, max(0, xx.min() - 30):xx.max() + 31]
    near = dilate(m[cut], 25)
    for h in hats(clean[cut]):
        s = m[cut].copy()
        if (peak := float(h[s].max())) > 8:
            n, lab, _, _ = components((h > max(4, 0.3 * peak)) & near)
            ok = np.zeros(n, bool)
            ok[np.unique(lab[s & (h > 0.6 * peak)])] = True
            ok[0] = False
            m[cut] |= ok[lab]
    return m


def measure(lab_img, m):
    """(diameter in px, difference in lightness, difference in colour) against what is around the spot."""
    yy, xx = np.nonzero(m)
    cut = np.s_[max(0, yy.min() - 9):yy.max() + 10, max(0, xx.min() - 9):xx.max() + 10]
    p, s = lab_img[cut], m[cut]
    d = p - np.median(p[~dilate(s, 7)], axis=0)
    L = np.where(s, np.abs(d[..., 0]), 0)
    k = np.unravel_index(L.argmax(), L.shape)
    return 2 * math.sqrt((L > 0.5 * L.max()).sum() / math.pi), float(d[k][0]), float(np.hypot(*d[k][1:]))


def number_suspects(clean, copies, ppd, min_visibility):
    """Returns (ids, [(number, kind, diameter, dL, dC), ...]); ids holds each pixel's number, 0 for none."""
    lab_img = cv2.cvtColor(clean.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    ids, rows = np.zeros(clean.shape[:2], np.uint16), []
    for r in suspects(clean, copies):
        m = whole_spot(clean, r["parts"])
        size = measure(lab_img, m)
        # Skip what already has a number, and thick things on every scan: those are lettering and the picture.
        if (ids[m] > 0).mean() > 0.3 or (r["kind"] == "B" and size[0] > 10):
            continue
        rows.append((len(rows) + 1, r["kind"], *size))
        ids[m & (ids == 0)] = len(rows)
    levels, lab = visibility(clean, ids > 0, ppd)
    return ids, [r for r in rows if (at := ids == r[0]).any() and levels[lab[at]].max() >= min_visibility]


def place(m):
    """(x, y, half width of a crop that shows it)"""
    yy, xx = np.nonzero(m)
    return (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2, max(32, max(np.ptp(xx), np.ptp(yy)) / 2 + 12)


def crop(img, x, y, r, circle=False):
    p = cv2.warpAffine(img, np.float32([[1, 0, r - x], [0, 1, r - y]]), (int(2 * r), int(2 * r)), borderValue=(90, 90, 90))
    if p.mean() < 90:
        p = np.clip(p.astype(np.float32) * 2.2, 0, 255).astype(np.uint8)
    p = cv2.resize(p, (CELL, CELL), interpolation=cv2.INTER_AREA if r > CELL / 2 else cv2.INTER_CUBIC)
    return cv2.circle(p, (CELL // 2, CELL // 2), 11, (255, 120, 0), 1) if circle else p


def sheet(rows, columns):
    """One picture from [(caption, [crops]), ...]."""
    n, cells = max(len(c) for _, c in rows), []
    for text, c in rows:
        p = np.hstack(c + [np.full((CELL, CELL, 3), 30, np.uint8)] * (n - len(c)))
        p = cv2.copyMakeBorder(p, 17, 3, 2, 8, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cells.append(cv2.putText(p, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA))
    cells += [np.full_like(cells[0], 30)] * (-len(cells) % columns)
    return np.vstack([np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)])


def patch(img, m, copies, avoid):
    """Cover one spot. Returns (image, source, error); source is None when nothing fits and the image is unchanged.
    1. Another scan, if it is clean where the two differ and brings nothing new.
    2. Nearby on the same scan.
    3. Another scan again, less strictly: on an outline or lashes both scans are full of contrast and fail 1."""
    grown = dilate(m, 5)
    yy, xx = np.nonzero(grown)
    w = np.s_[max(0, yy.min() - 10):yy.max() + 11, max(0, xx.min() - 10):xx.max() + 11]
    t, dst = grown[w], img[w].astype(np.float32)
    ring = dilate(t, 15) & ~dilate(t, 5)
    own, strict, loose = np.maximum(*hats(img[w])), [], []
    for name, im, v in copies:
        s = im[w].astype(np.float32)
        s += np.median((dst - s)[ring], axis=0)
        err, d = float(np.abs(dst - s)[ring].mean()), np.abs(dst - s).max(2) * t
        core = d > max(8, 0.5 * d.max())
        if not v[w][t].all() or err > MAX_ERROR or not core.any():
            continue
        theirs = np.maximum(*hats(im[w]))
        a, b, new = theirs[core].mean(), own[core].mean(), ((theirs - own)[t] > 6).sum()
        if a <= 0.6 * b and new < 3:
            strict.append((err, name, s))
        elif b - a >= 6 and new < 0.1 * t.sum():
            loose.append((err, name, s))
    if not strict:
        errors = []
        healed, _ = heal(img, m, avoid=avoid, offsets=AROUND, errors=errors)
        if max(errors, default=math.inf) <= MAX_ERROR:
            return healed, "nearby", max(errors)
        if not loose:
            return img, None, max(errors, default=math.inf)
    err, name, s = min(strict or loose, key=lambda c: c[0])
    alpha = np.maximum(cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.2), t)[..., None]
    out = img.copy()
    out[w] = np.clip(dst * (1 - alpha) + s * alpha, 0, 255).round().astype(np.uint8)
    return out, name, err


def pixels_in_box(img, box):
    x0, y0, x1, y1 = box
    m = np.zeros(img.shape[:2], bool)
    h = np.maximum(*hats(img))[y0:y1, x0:x1]
    m[y0:y1, x0:x1] = h > max(4, 0.35 * h.max())
    return m

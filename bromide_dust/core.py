"""Find dust by comparing several scans of the same print, and cover it with pixels from another scan.

Nothing is generated: every pixel written comes from a real scan, either another scan of the same print or a
clean spot nearby in the same scan. Images are 8-bit BGR arrays, as OpenCV reads them.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Options:
    view: str = "whole"        # viewing condition, see pixels_per_degree()
    min_visibility: float = 1.62   # Blackwell visibility level; below this a spot is left alone
    size: int = 15             # diameter of the top-hat kernel in px, wider than any dust or fibre
    dark: float = 70.0         # a background darker than this counts as dark
    max_area: int = 400        # largest spot the classifier may fix by itself, px
    p_auto: float = 0.8        # classifier score needed to fix without asking
    noise_k: float = 3.5       # multi-scan threshold: this many sigmas ...
    margin: float = 4.0        # ... plus this many grey levels
    haze: float = 0.22         # share of brighter pixels that makes a patch count as haze (noise gives about 0.07)


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def luma(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def dilate(mask, k):
    return cv2.dilate(mask.astype(np.uint8), ellipse(k)) > 0


def components(mask):
    return cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)


def hats(img, size=15):
    """(how much brighter, how much darker) each pixel is than its surroundings."""
    y = luma(img)
    return (y - cv2.morphologyEx(y, cv2.MORPH_OPEN, ellipse(size)),
            cv2.morphologyEx(y, cv2.MORPH_CLOSE, ellipse(size)) - y)


def gradient(y):
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)
    return cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 2)


def sigma_by_level(x, level, bins=12):
    """Noise of x as a function of brightness. Dust covers few pixels, so it does not move the medians."""
    edges = np.quantile(level[::7, ::7], np.linspace(0, 1, bins + 1))
    edges[-1] += 1
    idx = np.clip(np.searchsorted(edges, level, side="right") - 1, 0, bins - 1)
    ax = np.abs(x)
    sig = np.array([np.median(ax[idx == b][::5]) * 1.4826 if (idx == b).any() else 3.0 for b in range(bins)])
    return np.maximum(sig[idx], 1.0).astype(np.float32)


# ---------- visibility ----------

def pixels_per_degree(view, height, width, dpi=600.0):
    """Image pixels per degree of visual angle. Smaller is stricter.
    whole:   the whole print fitted to a 27-inch 4K screen at 60 cm
    archive: 100 % on screen, the check archives use (Metamorfoze, NDL)
    print:   the print itself at 30 cm
    phone:   as wide as a phone at 30 cm
    or a number."""
    def degrees(size_cm, distance_cm):
        return 2 * math.degrees(math.atan(size_cm / 2 / distance_cm))
    if view == "whole":
        return max(height, width) / degrees(31.3, 60)
    if view == "archive":
        return 67.0
    if view == "print":
        return dpi / 2.54 * 30 * math.tan(math.radians(1))
    if view == "phone":
        return min(height, width) / degrees(7.29, 30)
    return float(view)


def contrast_threshold(B, area_sr):
    """Threshold contrast for a disc on background B (cd/m2): Crumey 2014's fit to Blackwell 1946."""
    B = max(B, 0.0708)
    R = (1.772e-4 * B ** -0.25 + 7.167e-5) ** 2
    if B >= 3.40:
        q = 1.146 - 0.0885 * math.log10(B)
    elif B >= 0.193:
        q = 0.8861 + 0.4 * math.log10(B)
    else:
        q = 0.6
    return ((R / area_sr) ** q + 2.72e-3 ** q) ** (1 / q)


def visibility(img, mask, ppd, white=150.0, flare=0.3):
    """Visibility level of each connected spot in mask: 1 = seen half the time, 1.62 = seen with confidence.
    Small spots are judged by their total extra light (Ricco's law) against the mean of the 0.5 degree around them.
    Returns (levels, labels); level 0 belongs to the background."""
    x = img[..., ::-1].astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    L = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]) * white + flare
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(1, np.float32), lab
    keep = (~dilate(mask, 7)).astype(np.float32)
    k = ellipse(2 * max(3, int(round(0.25 * ppd))) + 1).astype(np.float32)
    around = (cv2.filter2D(L * keep, -1, k, borderType=cv2.BORDER_REFLECT)
              / np.maximum(cv2.filter2D(keep, -1, k, borderType=cv2.BORDER_REFLECT), 1e-3))
    idx, Lf = lab.ravel(), L.ravel()
    area = np.bincount(idx, minlength=n)
    B = np.bincount(idx, weights=around.ravel(), minlength=n) / np.maximum(area, 1)
    more = np.bincount(idx, weights=np.maximum(Lf - B[idx], 0), minlength=n)
    less = np.bincount(idx, weights=np.maximum(B[idx] - Lf, 0), minlength=n)
    px = (math.pi / 180 / ppd) ** 2
    out = np.zeros(n, np.float32)
    for i in range(1, n):
        a = area[i] * px
        out[i] = max(more[i], less[i]) * px / B[i] / (contrast_threshold(B[i], a) * a)
    return out, lab


# ---------- covering a spot from the same scan ----------

NEAR = [(dy, dx) for r in (10, 16, 24, 34) for dy, dx in
        [(0, r), (0, -r), (r, 0), (-r, 0), (r, r), (-r, -r), (r, -r), (-r, r)]]


def heal(img, mask, avoid=None, offsets=NEAR, errors=None):
    """Cover each spot with the nearby patch whose surroundings fit best, like a healing brush without the blending.
    avoid: more pixels not to copy from. errors: a list that gets, per spot, how badly the surroundings fit
    (inf when there was no clean patch and the median of the ring was used)."""
    out, f = img.copy(), img.astype(np.float32)
    H, W = mask.shape
    grown = dilate(mask, 5)                       # 2 px wider than the spot, to cover JPEG ringing
    dirty = dilate(mask if avoid is None else (avoid | mask), 5)
    n, lab, st, _ = components(grown)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        xa, ya, xb, yb = max(0, x - 6), max(0, y - 6), min(W, x + w + 6), min(H, y + h + 6)
        spot = lab[ya:yb, xa:xb] == i
        ring = dilate(spot, 7) & ~dirty[ya:yb, xa:xb]
        if ring.sum() < 8:
            continue
        best, scale = None, max(1, max(w, h) / 10)
        for dy, dx in offsets:
            dy, dx = int(dy * scale), int(dx * scale)
            if ya + dy < 0 or xa + dx < 0 or yb + dy > H or xb + dx > W:
                continue
            if dirty[ya + dy:yb + dy, xa + dx:xb + dx][spot | ring].any():
                continue
            src = f[ya + dy:yb + dy, xa + dx:xb + dx]
            d = f[ya:yb, xa:xb][ring] - src[ring]
            shift = d.mean(0)
            cost = ((d - shift) ** 2).mean() + 0.05 * (shift ** 2).sum()
            if best is None or cost < best[0]:
                best = (cost, src, shift)
        if errors is not None:
            errors.append(math.inf if best is None else
                          float(np.sqrt(((f[ya:yb, xa:xb][ring] - best[1][ring] - best[2]) ** 2).mean())))
        fill = np.median(f[ya:yb, xa:xb][ring], axis=0) if best is None else best[1][spot] + best[2]
        out[ya:yb, xa:xb][spot] = np.clip(fill, 0, 255).astype(np.uint8)
    return out, grown


# ---------- comparing scans ----------

def register(ref, img):
    """Warp another scan of the same print onto ref. Returns (warped, valid pixels)."""
    g1, g2 = luma(ref).astype(np.uint8), luma(img).astype(np.uint8)
    sift = cv2.SIFT_create(6000)
    (k1, d1), (k2, d2) = sift.detectAndCompute(g1, None), sift.detectAndCompute(g2, None)
    good = [a for a, b in cv2.BFMatcher().knnMatch(d2, d1, k=2) if a.distance < 0.7 * b.distance]
    M, _ = cv2.findHomography(np.float32([k2[a.queryIdx].pt for a in good]),
                              np.float32([k1[a.trainIdx].pt for a in good]), cv2.RANSAC, 2.0)
    H, W = ref.shape[:2]
    warped = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpPerspective(np.ones(img.shape[:2], np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    # The carriage does not move evenly, so add a smooth optical flow. It is blurred enough not to "align" dust.
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g1, luma(warped).astype(np.uint8), None)
    flow = cv2.GaussianBlur(flow, (0, 0), 25)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    warped = cv2.remap(warped, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    for c in range(3):                            # match brightness and colour, channel by channel
        a = warped[..., c][valid][::50]
        coef, *_ = np.linalg.lstsq(np.vstack([a, np.ones_like(a)]).T, ref[..., c][valid][::50].astype(np.float32), rcond=None)
        warped[..., c] = warped[..., c] * coef[0] + coef[1]
    return np.clip(warped, 0, 255).astype(np.uint8), cv2.erode(valid.astype(np.uint8), ellipse(15)) > 0


def shift_explains(y, other, box, spot, r=3):
    """Does moving the other scan by up to r px make the difference go away? Then it is an edge, not dust."""
    ya, yb, xa, xb = box
    H, W = y.shape
    a = y[ya:yb, xa:xb][spot]
    before = best = float(np.median(np.abs(a - other[ya:yb, xa:xb][spot])))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dy or dx) and ya + dy >= 0 and xa + dx >= 0 and yb + dy <= H and xb + dx <= W:
                best = min(best, float(np.median(np.abs(a - other[ya + dy:yb + dy, xa + dx:xb + dx][spot]))))
    return best < 0.5 * before and best < 6


def compare(ref, others, valids, opt):
    """What ref has and the other scans do not. Returns (cleaned, changed pixels)."""
    H, W = ref.shape[:2]
    y = luma(ref)
    med = others[0] if len(others) == 1 else np.median(np.stack(others), axis=0).astype(np.uint8)
    ys = np.stack([luma(o) for o in others])
    agreed = ys[0] if len(others) == 1 else np.median(ys, axis=0)
    everywhere = np.stack(valids).all(0)
    grad = gradient(agreed)
    rf, mf = ref.astype(np.float32), med.astype(np.float32)
    # Work on the channel that differs most: bluish or yellowish specks barely show in the luma.
    diff = rf - mf
    diff -= cv2.GaussianBlur(diff, (0, 0), 8)
    diff = np.take_along_axis(diff, np.abs(diff).argmax(2)[..., None], 2)[..., 0]
    sd = sigma_by_level(diff, agreed)
    tol = np.maximum(opt.noise_k * sd, 0.35 * grad)
    bright, dark = hats(ref, opt.size)
    seed = np.abs(diff) > tol + opt.margin
    grow = np.abs(diff) > 0.5 * tol + 2
    found = np.zeros((H, W), bool)
    # With only two scans, a white speck on the other one looks like ref being darker; the hats rule that out.
    for side in ((diff > 0) & (bright > np.maximum(3, sd)), (diff < 0) & (dark > np.maximum(3, sd))):
        n, lab = cv2.connectedComponents((grow & side).astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[np.unique(lab[seed & side & everywhere])] = True
        keep[0] = False
        found |= keep[lab]
    # Haze: patches of specks each too faint to pass, but far too many of them.
    flat = cv2.erode((grad < 6).astype(np.uint8), ellipse(21)) > 0
    share = cv2.GaussianBlur((diff > 1.5 * sd).astype(np.float32), (0, 0), 10)
    found |= cv2.morphologyEx(((share > opt.haze) & flat & everywhere).astype(np.uint8), cv2.MORPH_OPEN, ellipse(9)) > 0
    found = _keep_safe(found, y, agreed, others, grad, flat, np.abs(diff), np.maximum(bright, dark), opt)
    return _copy_from_others(ref, rf, mf, others, found, np.maximum(bright, dark), opt)


def _keep_safe(found, y, agreed, others, grad, flat, amount, own, opt):
    """Keep spots on dark or flat ground, and fibres across an edge when the scans line up well around them."""
    n, lab, st, _ = components(found)
    if n <= 1:
        return found
    H, W = y.shape
    ground = cv2.blur(cv2.morphologyEx(agreed, cv2.MORPH_OPEN, ellipse(opt.size)), (15, 15))
    safe = ((ground < opt.dark + 20) & (grad < 25)) | flat
    total = np.bincount(lab.ravel(), minlength=n)
    keep = np.bincount(lab[safe].ravel(), minlength=n) >= 0.9 * total
    keep[0] = False
    near_edge = dilate(grad >= 25, 9)
    theirs = [np.maximum(*hats(o, opt.size)) for o in others]
    for k in range(1, n):
        if total[k] > 3000:
            continue
        x, y0, w, h = st[k, :4]
        box = max(0, y0 - 8), min(H, y0 + h + 8), max(0, x - 8), min(W, x + w + 8)
        cut = np.s_[box[0]:box[1], box[2]:box[3]]
        spot = lab[cut] == k
        if keep[k]:
            keep[k] = not (near_edge[cut][spot].any() and shift_explains(y, agreed, box, spot))
            continue
        strength = own[cut][spot]
        if strength.max() < 25 or max(float(np.mean(t[cut][spot] < 0.5 * strength)) for t in theirs) < 0.7:
            continue
        ring = dilate(spot, 11) & ~dilate(spot, 5)
        if ring.sum() < 10 or np.median(np.abs(y - agreed)[cut][ring]) >= 5:
            continue
        keep[k] = not shift_explains(y, agreed, box, spot)
    return keep[lab]


def _copy_from_others(ref, rf, mf, others, found, own, opt):
    """Cover each spot with one whole patch from the scan closest to the median, which keeps that scan's grain."""
    grown = dilate(found, 5)
    H, W = grown.shape
    stack = np.stack([o.astype(np.float32) for o in others])
    theirs = np.stack([np.maximum(*hats(o, opt.size)) for o in others])
    clean, leftover = rf.copy(), np.zeros((H, W), bool)
    n, lab, st, _ = components(grown)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        cut = np.s_[max(0, y - 6):min(H, y + h + 6), max(0, x - 6):min(W, x + w + 6)]
        spot = lab[cut] == i
        ring = dilate(spot, 7) & ~grown[cut]
        patches = stack[(slice(None), *cut)]
        err = np.abs(patches[:, spot] - mf[cut][spot]).mean(axis=(1, 2))
        dirty = (theirs[(slice(None), *cut)][:, spot] > np.maximum(12, 0.5 * own[cut][spot])).mean(axis=1) > 0.3
        k = int((err + 1e3 * dirty).argmin())
        if dirty[k]:                              # dirty on every scan: take it from nearby instead
            leftover[cut] |= spot
            continue
        shift = np.clip(np.median(rf[cut][ring] - patches[k][ring], axis=0), -6, 6) if ring.sum() >= 8 else 0
        clean[cut][spot] = patches[k][spot] + shift
    alpha = np.maximum(cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 1.2), grown)[..., None]
    clean = np.clip(rf * (1 - alpha) + clean * alpha, 0, 255).astype(np.uint8)
    if leftover.any():
        clean, _ = heal(clean, leftover & found, avoid=grown)
    return clean, grown


def clean_scan(ref, others, opt=Options()):
    """Clean one scan. others: more scans of the same print, in any position (may be empty).
    Returns (cleaned, changed pixels, suspicious pixels left alone, number of spots fixed)."""
    from .classifier import classify
    clean, changed = ref, np.zeros(ref.shape[:2], bool)
    if others:
        pairs = [register(ref, o) for o in others]
        clean, changed = compare(ref, [p[0] for p in pairs], [p[1] for p in pairs], opt)
    clean, more, flagged = classify(clean, opt)   # dust on dark ground that every scan has
    changed |= more
    levels, lab = visibility(ref, changed, pixels_per_degree(opt.view, *ref.shape[:2]))
    keep = levels >= opt.min_visibility
    keep[0] = False
    changed = keep[lab]
    out = ref.copy()
    out[changed] = clean[changed]
    return out, changed, flagged, int(keep.sum())


# ---------- sorting a folder ----------

def is_halftone(img, dpi=600.0, T=256):
    """Magazine pages and other offset prints have a screen that looks like dust to this tool.
    Look for a slanted peak at 100-300 lpi that is the same in several flat patches."""
    y = luma(img)
    H, W = y.shape
    if min(H, W) < T * 2:
        return False
    hp, lo = y - cv2.GaussianBlur(y, (0, 0), 3), cv2.GaussianBlur(y, (0, 0), 8)
    std = np.sqrt(np.maximum(cv2.blur(lo * lo, (T, T)) - cv2.blur(lo, (T, T)) ** 2, 0))
    mean = cv2.blur(y, (T, T))
    best = {}                                     # the flattest patch in each cell of a 3 x 3 grid
    for yy in range(T // 2, H - T // 2, T // 4):
        for xx in range(T // 2, W - T // 2, T // 4):
            cell = min(2, yy * 3 // H), min(2, xx * 3 // W)
            if 50 < mean[yy, xx] < 225 and (cell not in best or std[yy, xx] < best[cell][0]):
                best[cell] = std[yy, xx], yy, xx
    if len(best) < 3:
        return False
    fy, fx = np.meshgrid(np.fft.fftfreq(T), np.fft.fftfreq(T), indexing="ij")
    r, angle = np.hypot(fx, fy), np.degrees(np.arctan2(np.abs(fy), np.abs(fx)))
    band = (r > 100 / dpi) & (r < min(0.48, 300 / dpi)) & (angle > 8) & (angle < 82)
    if not band.any():
        return False
    win = np.outer(np.hanning(T), np.hanning(T))
    score, freq = [], []
    for _, yy, xx in best.values():
        b = np.abs(np.fft.fft2(hp[yy - T // 2:yy + T // 2, xx - T // 2:xx + T // 2] * win))[band]
        score.append(np.sort(b)[-4:].mean() / (np.median(b) + 1e-6))
        freq.append(r[band][np.argmax(b)])
    score, freq = np.array(score), np.array(freq)

    def steady(sel):
        return np.std(freq[sel]) <= 0.05 * np.mean(freq[sel]) + 1e-3
    strong = score >= 40
    weak = (score >= 15) & (freq >= 120 / dpi) & (freq <= 270 / dpi)
    return bool((strong.any() and (strong.sum() >= 3 or strong.mean() >= 0.5) and steady(strong))
                or (weak.sum() >= 3 and steady(weak)))


def same_print(images, min_inliers=80):
    """Group scans of the same print. Returns lists of indices.
    Matching features is not enough, as prints of one set share their logo and caption; the whole picture has to
    correlate after alignment."""
    sift, small, feats = cv2.SIFT_create(1500), [], []
    for img in images:
        g = luma(img)
        s = 800 / max(g.shape)
        small.append(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.uint8))
        feats.append(sift.detectAndCompute(small[-1], None))
    group = list(range(len(images)))
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            (k1, d1), (k2, d2) = feats[i], feats[j]
            if group[i] == group[j] or d1 is None or d2 is None or min(len(k1), len(k2)) < 10:
                continue
            good = [m[0] for m in cv2.BFMatcher().knnMatch(d2, d1, k=2) if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
            if len(good) < min_inliers:
                continue
            M, inl = cv2.findHomography(np.float32([k2[a.queryIdx].pt for a in good]),
                                        np.float32([k1[a.trainIdx].pt for a in good]), cv2.RANSAC, 3.0)
            if M is None or inl.sum() < min_inliers or abs(np.hypot(M[0, 0], M[1, 0]) - 1) > 0.05:
                continue
            size = small[i].shape[1], small[i].shape[0]
            v = cv2.warpPerspective(np.ones_like(small[j]), M, size) > 0
            a, b = small[i][v].astype(np.float32), cv2.warpPerspective(small[j], M, size)[v].astype(np.float32)
            if ((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-6) > 0.9:
                group = [group[i] if g == group[j] else g for g in group]
    return [[i for i, g in enumerate(group) if g == k] for k in dict.fromkeys(group)]


def draw_review(img, changed, flagged):
    """Dark parts brightened; red rings = changed, yellow rings = suspicious, left alone."""
    out = np.clip(img.astype(np.float32) * 2.2, 0, 255).astype(np.uint8)
    for mask, colour in ((changed, (0, 0, 255)), (flagged, (0, 220, 255))):
        out[dilate(mask, 7) & ~dilate(mask, 5)] = colour
    return out

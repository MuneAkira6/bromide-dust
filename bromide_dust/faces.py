"""Mole or dust? Look at the same spot on the same person's face in another photo.

This only finds the spot and shows it. Automatic mole detectors are not good enough to decide (Park & Jain 2010
report precision and recall between 30 %/60 % and 54 %/16 %), and a mole should not be removed by mistake.

The two InsightFace models are not included; their licence allows non-commercial research only. See the README.
"""
from pathlib import Path

import cv2
import numpy as np

MODELS = Path.home() / ".insightface" / "models" / "buffalo_l"
SAME_PERSON = 0.50     # cosine similarity; two different people in one photo reached 0.45 in my scans
# Where the eyes, nose tip and mouth corners go in the 112 x 112 crop ArcFace expects (from InsightFace).
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])


def similarity_transform(src, dst):
    """The 2 x 3 rotation, scale and shift that best maps src points to dst points (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d.T @ s / len(src))
    flip = np.array([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ np.diag(flip) @ Vt
    scale = (S * flip).sum() / ((s ** 2).sum() / len(src))
    return np.hstack([scale * R, (md - scale * R @ ms)[:, None]])


class Faces:
    def __init__(self, folder=MODELS):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        self.detector, self.recogniser = (ort.InferenceSession(str(Path(folder) / f), providers=["CPUExecutionProvider"])
                                          for f in ("det_10g.onnx", "w600k_r50.onnx"))

    def _detect(self, img, side, threshold=0.5):
        """SCRFD: five landmarks per face, best first."""
        h, w = img.shape[:2]
        s = min(1.0, side / max(h, w))
        small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x = np.zeros((int(np.ceil(h * s / 32)) * 32, int(np.ceil(w * s / 32)) * 32, 3), np.float32)
        x[:small.shape[0], :small.shape[1]] = small[..., ::-1]
        out = self.detector.run(None, {self.detector.get_inputs()[0].name: ((x - 127.5) / 128).transpose(2, 0, 1)[None]})
        found = []
        for k, stride in enumerate((8, 16, 32)):
            gy, gx = np.mgrid[:x.shape[0] // stride, :x.shape[1] // stride]
            centre = np.repeat(np.stack([gx, gy], -1).reshape(-1, 2) * stride, 2, axis=0)
            for i in np.nonzero(out[k][:, 0] >= threshold)[0]:
                found.append((float(out[k][i, 0]), (centre[i] + out[k + 6][i].reshape(5, 2) * stride) / s))
        return [marks for _, marks in sorted(found, key=lambda f: -f[0])]

    def find(self, img):
        """[(five landmarks, embedding), ...]. Prints get scanned sideways and upside down, and landmarks found
        on a turned face are wrong, so try four directions and keep faces whose mouth is below the eyes."""
        h, w = img.shape[:2]
        turns = [(None, lambda x, y: (x, y)), (cv2.ROTATE_90_CLOCKWISE, lambda x, y: (y, h - x)),
                 (cv2.ROTATE_180, lambda x, y: (w - x, h - y)), (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda x, y: (w - y, x))]
        faces = []
        for side in (640, 1600):                  # small faces in a group photo need 1600, a close-up needs 640
            for code, back in turns:
                for m in self._detect(img if code is None else cv2.rotate(img, code), side):
                    dx, dy = (m[3] + m[4] - m[0] - m[1]) / 2
                    if dy <= abs(dx):
                        continue
                    m = np.stack(back(m[:, 0], m[:, 1]), 1)
                    if all(np.hypot(*(m[2] - f[2])) > 0.5 * np.hypot(*(m[1] - m[0])) for f in faces):
                        faces.append(m)
        return [(m, self._embed(img, m)) for m in faces]

    def _embed(self, img, marks):
        T = similarity_transform(marks, TEMPLATE)
        # Shrink first: warpAffine does not average, and a large face would alias.
        k = max(1, int(1 / np.hypot(T[0, 0], T[1, 0]) / 2))
        small = cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else img
        T = T.copy()
        T[:, :2] *= k
        crop = cv2.warpAffine(small, T, (112, 112))[..., ::-1].astype(np.float32)
        e = self.recogniser.run(None, {self.recogniser.get_inputs()[0].name: ((crop - 127.5) / 127.5).transpose(2, 0, 1)[None]})[0][0]
        return e / np.linalg.norm(e)


def face_at(x, y, faces):
    """The face whose 112 x 112 crop contains the point, or None."""
    for f in faces:
        u, v = similarity_transform(f[0], TEMPLATE) @ (x, y, 1)
        if 0 <= u <= 112 and 0 <= v <= 112:
            return f
    return None


def same_spot(x, y, face, photos, most=2):
    """The same spot on the same person elsewhere. photos: [(name, faces), ...].
    Returns [(name, x, y, scale, similarity), ...], most similar first. Five landmarks do not follow a turned head
    exactly: expect to be off by up to a tenth of the distance between the eyes."""
    out = []
    for name, faces in photos:
        if not faces:
            continue
        marks, e = max(faces, key=lambda f: float(f[1] @ face[1]))
        if (sim := float(e @ face[1])) >= SAME_PERSON:
            T = similarity_transform(face[0], marks)
            out.append((name, *(T @ (x, y, 1)), float(np.hypot(T[0, 0], T[1, 0])), sim))
    return sorted(out, key=lambda t: -t[4])[:most]

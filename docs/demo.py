"""Make before-after.jpg: a photo, printed 9 cm wide and scanned twice, all in simulation. Run: uv run python docs/demo.py

cat.jpg is by Min An, CC0: https://stocksnap.io/photo/cat-dark-8OXCIXKU0N
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "tests"))
from simulate import add_dust, scan                       # noqa: E402

from bromide_dust.core import clean_scan, components, luma    # noqa: E402


def left_over(clean, scanned, truth, mask):
    """(dust spots that show on the scan, how many of them still show after cleaning)"""
    n, lab, _, _ = components(mask)
    before, after = np.abs(luma(scanned) - luma(truth)), np.abs(luma(clean) - luma(truth))
    seen = [i for i in range(1, n) if before[lab == i].max() > 25]
    return len(seen), sum(after[lab == i].max() >= 12 for i in seen)


def main():
    photo = cv2.resize(cv2.imread(str(HERE / "cat.jpg")), (2126, 2126), interpolation=cv2.INTER_CUBIC)    # 9 cm at 600 dpi
    stuck, _ = add_dust(photo.astype(np.float32), 25, np.random.default_rng(9))    # on the print, so on both scans
    one, mask = scan(stuck, np.random.default_rng(1), dust=350)
    two, _ = scan(stuck, np.random.default_rng(2), angle=0.4, shift=(23, 17), upside_down=True, dust=350)
    truth, _ = scan(stuck, np.random.default_rng(1), dust=0)
    single, *_ = clean_scan(one, [])
    both, *_ = clean_scan(one, [two])
    for label, img in (("one scan", single), ("two scans", both)):
        n, left = left_over(img, one, truth, mask)
        print(f"{label}: {n - left} of {n} specks on the glass removed ({(n - left) / n:.0%})")
    cut = np.s_[680:1250, 1240:1830]
    panels = []
    for text, img in (("first scan", one[cut]), ("second scan, turned 180 degrees", cv2.rotate(two, cv2.ROTATE_180)[cut]), ("cleaned", both[cut])):
        img = np.clip(img.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
        panels.append(cv2.putText(img, text, (14, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA))
        panels.append(np.full((img.shape[0], 8, 3), 255, np.uint8))
    cv2.imwrite(str(HERE / "before-after.jpg"), np.hstack(panels[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])


main()

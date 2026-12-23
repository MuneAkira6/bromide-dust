"""bromide-dust clean SCANS, look at SCANS/dedust/compare.html, then check and fix what is left."""
import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

from . import core, faces, review
from .page import page

TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def read(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)    # imread fails on non-ASCII paths on Windows
    if img is None:
        sys.exit(f"Cannot read {path}")
    return img


def write(path, img, like=None):
    """like: the scan whose resolution and colour profile the PNG should carry."""
    info = {}
    if like:
        with Image.open(like) as im:
            info = {k: im.info[k] for k in ("dpi", "icc_profile") if im.info.get(k)}
    img = img.astype(np.uint8) * 255 if img.dtype == bool else img
    Image.fromarray(img if img.ndim == 2 else img[..., ::-1]).save(path, quality=90, **info)


class Folder:
    """A folder of scans and its dedust/ subfolder."""
    def __init__(self, path):
        self.path, self.out = Path(path), Path(path) / "dedust"
        self.scans = {p.stem: p for p in sorted(self.path.iterdir()) if p.suffix.lower() in TYPES and not p.name.startswith(".")}

    def groups(self):
        try:
            return json.loads((self.out / "groups.json").read_text("utf-8"))
        except FileNotFoundError:
            sys.exit(f"Run bromide-dust clean {self.path} first.")

    def file(self, name, kind):
        return self.out / f"{name}_{kind}"

    def copies(self, name, clean):
        """The other scans of the same print, warped onto this one."""
        group = next((g for g in self.groups() if name in g), None)
        if group is None:
            sys.exit(f"No cleaned scan called {name}.")
        return [(o, *core.register(clean, read(self.scans[o]))) for o in group if o != name]

    def save(self, name, clean, changed, flagged):
        write(self.file(name, "clean.png"), clean, like=self.scans[name])
        write(self.file(name, "mask.png"), changed)
        write(self.file(name, "review.jpg"), core.draw_review(read(self.scans[name]), changed, flagged))


def cmd_clean(a):
    d, opt = Folder(a.scans), core.Options(view=a.view, min_visibility=a.min_visibility)
    images = {}
    for name, p in d.scans.items():
        img = read(p)
        with Image.open(p) as im:
            dpi = float(im.info.get("dpi", (600, 600))[0]) or 600.0
        if core.is_halftone(img, dpi):
            print(f"{name}: skipped, looks like a magazine page or another halftone print")
        else:
            images[name] = img
    if not images:
        sys.exit("No scans to clean.")
    names = list(images)
    groups = [[names[i] for i in g] for g in core.same_print(list(images.values()))]
    d.out.mkdir(exist_ok=True)
    (d.out / "groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=1), "utf-8")
    for g in groups:
        for name in g:
            others = [images[o] for o in g if o != name]
            clean, changed, flagged, n = core.clean_scan(images[name], others, opt)
            d.save(name, clean, changed, flagged)
            print(f"{name}: {n} spots fixed, " + (f"compared with {', '.join(o for o in g if o != name)}" if others else "only one scan"))
    (d.out / "compare.html").write_text(page([(n, "../" + quote(d.scans[n].name)) for g in groups for n in g]), "utf-8")
    print(d.out / "compare.html")


def portraits(folders, keep, models):
    """One cleaned scan per print, with its faces: [(folder, name, image, faces), ...]"""
    if not (Path(models) / "w600k_r50.onnx").exists():
        print("No face models, so dark specks on faces are not compared with other photos (see the README).")
        return []
    finder, out = faces.Faces(models), []
    for d in folders:
        for g in d.groups():
            name = next((n for n in g if n in keep), g[0])
            img = read(d.file(name, "clean.png"))
            out.append((d, name, img, finder.find(img)))
    return out


def cmd_check(a):
    d, sheets = Folder(a.scans), Path(a.scans) / "dedust" / "check"
    sheets.mkdir(exist_ok=True)
    keep = a.keep.split(",") if a.keep else [g[0] for g in d.groups()]
    people = portraits([d] + [Folder(r) for r in a.refs], keep, a.face_models)
    for name in keep:
        clean = read(d.file(name, "clean.png"))
        copies = d.copies(name, clean)
        ppd = core.pixels_per_degree(a.view, *clean.shape[:2])
        ids, rows = review.number_suspects(clean, copies, ppd, a.min_visibility)
        mine = next((f for e, n, _, f in people if e is d and n == name), [])
        others = [((e, n), f) for e, n, _, f in people if not (e is d and n == name)]
        photo = {(e, n): im for e, n, im, _ in people}
        on_face, rest = [], []
        for i, kind, size, dl, dc in rows:
            x, y, r = review.place(ids == i)
            crops = [review.crop(im, x, y, r) for im in [clean] + [c for _, c, _ in copies[:3]]]
            text = f"#{i} {kind} ({int(x)},{int(y)}) d{size:.0f} L{dl:+.0f} C{dc:.0f}"
            face = faces.face_at(x, y, mine) if dl < 0 else None         # moles are darker than skin
            if face is None:
                rest.append((text, crops))
                continue
            r = 0.28 * float(np.hypot(*(face[0][1] - face[0][0])))
            crops.append(review.crop(clean, x, y, r, circle=True))
            for key, x2, y2, scale, sim in faces.same_spot(x, y, face, others):
                crops.append(review.crop(photo[key], x2, y2, r * scale, circle=True))
                text += f" | {key[1]} {sim:.2f}"
            on_face.append((text, crops))
        np.savez_compressed(sheets / f"{name}.npz", ids=ids, clean=clean, mask=read(d.file(name, "mask.png"))[..., 0])
        for old in [*sheets.glob(f"{name}_face*.jpg"), *sheets.glob(f"{name}_other*.jpg")]:
            old.unlink()
        for tag, cells, columns in (("face", on_face, 2), ("other", rest, 3)):
            for p in range(0, len(cells), 24):
                write(sheets / f"{name}_{tag}{p // 24 + 1}.jpg", review.sheet(cells[p:p + 24], columns))
        print(f"{name}: {len(rows)} to look at, {len(on_face)} of them dark specks on a face")
    print(sheets)


def numbers(text):
    return [i for part in text.split(",") if part for i in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)]


def cmd_fix(a):
    d, sheets = Folder(a.scans), Path(a.scans) / "dedust" / "check"
    try:
        with np.load(sheets / f"{a.name}.npz") as z:
            before, ids, mask = z["clean"], z["ids"], z["mask"] > 0
    except FileNotFoundError:
        sys.exit(f"Run bromide-dust check {a.scans} --keep {a.name} first.")
    spots = [(f"#{i}", ids == i) for i in numbers(a.numbers)]
    spots += [(f"box {b}", review.pixels_in_box(before, [int(v) for v in b.split(",")])) for b in a.box]
    copies, out, rows = d.copies(a.name, before), before, []
    for label, m in spots:
        if not m.any():
            print(f"{label}: nothing there")
            continue
        fixed, source, err = review.patch(out, m, copies, ids > 0)
        x, y, r = review.place(m)
        if source is None:
            print(f"{label} at ({int(x)},{int(y)}): left alone, nothing fits (error {err:.0f})")
            continue
        rows.append((f"{label} {source} {err:.1f}", [review.crop(out, x, y, r), review.crop(fixed, x, y, r)]))
        out = fixed
    new = (out != before).any(2)
    d.save(a.name, out, mask | new, (ids > 0) & ~new)
    print(f"{a.name}: {len(rows)} spots fixed")
    if rows:
        write(sheets / f"{a.name}_fixed.jpg", review.sheet(rows, 5))
        print(sheets / f"{a.name}_fixed.jpg")


def main():
    ap = argparse.ArgumentParser(prog="bromide-dust", description="Remove dust from flatbed scans of photo prints.")
    sub = ap.add_subparsers(required=True)

    def command(name, run, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        p.add_argument("scans", help="folder with the scans")
        return p

    def visibility(p):
        p.add_argument("--view", default="whole", help="whole (default), archive, print, phone, or pixels per degree")
        p.add_argument("--min-visibility", type=float, default=1.62, help="1 = seen half the time, 1.62 = seen with confidence (default), 0 = everything")

    visibility(command("clean", cmd_clean, "Group the scans of each print, compare them and write the cleaned versions to SCANS/dedust."))
    p = command("check", cmd_check, "List what is left as numbered crops in SCANS/dedust/check.")
    p.add_argument("--keep", metavar="NAME,NAME", help="which scan of each print to finish (default: the first)")
    p.add_argument("--refs", nargs="*", default=[], metavar="FOLDER", help="more cleaned folders with photos of the same people")
    p.add_argument("--face-models", default=faces.MODELS, metavar="FOLDER", help=f"default: {faces.MODELS}")
    visibility(p)
    p = command("fix", cmd_fix, "Fix the numbers you give. Always starts from the last check, so list all of them each time.")
    p.add_argument("name", help="scan name without extension")
    p.add_argument("numbers", nargs="?", default="", help="for example 1-3,7,12")
    p.add_argument("--box", action="append", default=[], metavar="X0,Y0,X1,Y1", help="something check did not list")
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()

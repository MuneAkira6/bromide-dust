import json
import sys

import cv2
import numpy as np
import pytest

from bromide_dust import cli, core, review
from simulate import add_dust, make_print, scan


def spots(mask):
    n, lab, _, _ = core.components(mask)
    return [lab == i for i in range(1, n)]


def share_removed(img, clean, truth, mask, limit=12):
    """Share of the dust spots that no longer stand out from the dust-free scan."""
    left = np.abs(core.luma(clean) - core.luma(truth))
    seen = [s for s in spots(mask) if np.abs(core.luma(img) - core.luma(truth))[s].max() > 25]
    return np.mean([left[s].max() < limit for s in seen])


@pytest.fixture(scope="module")
def pair():
    p = make_print()
    a, mask = scan(p, np.random.default_rng(1), dust=80)
    b, _ = scan(p, np.random.default_rng(2), angle=0.3, shift=(14, 9), upside_down=True, dust=80)
    truth, _ = scan(p, np.random.default_rng(1), dust=0)
    return a, b, truth, mask


def test_second_scan_removes_dust_on_the_glass(pair):
    a, b, truth, mask = pair
    clean, changed, _, n = core.clean_scan(a, [b])
    assert share_removed(a, clean, truth, mask) > 0.85
    assert (clean[~changed] == a[~changed]).all()          # nothing else is touched
    assert changed.mean() < 0.02


def test_a_clean_scan_stays_as_it_is(pair):
    _, b, truth, _ = pair
    _, changed, _, n = core.clean_scan(truth, [b])
    assert changed.mean() < 0.001


def test_groups_by_picture():
    one, two = make_print(seed=0), make_print(seed=5)
    r = np.random.default_rng(3)
    images = [scan(p, r, upside_down=u, dust=20)[0] for p, u in ((one, False), (two, False), (one, True))]
    assert core.same_print(images) == [[0, 2], [1]]


def test_stuck_dust_is_listed_and_fixed():
    p = make_print()
    stuck, mask = add_dust(p, 8, np.random.default_rng(7), area=(60, 420, 60, 1040))
    a, _ = scan(stuck, np.random.default_rng(1), dust=0)
    b, _ = scan(stuck, np.random.default_rng(2), upside_down=True, dust=0)
    copies = [("b", *core.register(a, b))]
    ids, rows = review.number_suspects(a, copies, core.pixels_per_degree("whole", *a.shape[:2]), 1.62)
    assert np.mean([ids[s].any() for s in spots(mask)]) > 0.8
    speck = next(s for s in spots(mask) if ids[s].any())
    m = ids == ids[speck].max()
    out, source, _ = review.patch(a, m, copies, ids > 0)
    assert source == "nearby"                              # the other scan has the same speck
    assert core.luma(out)[speck].max() < core.luma(a)[speck].max() - 15


def test_command_line(tmp_path, monkeypatch, capsys):
    p, folder = make_print(), tmp_path / "スキャン"          # scanners save to folders like this
    folder.mkdir()
    for name, seed, turned in (("a", 1, False), ("b", 2, True)):
        img, _ = scan(p, np.random.default_rng(seed), upside_down=turned, dust=40)
        cli.write(folder / f"{name}.png", img)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["bromide-dust", *map(str, args)])
        cli.main()
    run("clean", folder)
    assert json.loads((folder / "dedust" / "groups.json").read_text("utf-8")) == [["a", "b"]]
    run("check", folder, "--face-models", tmp_path / "none")
    run("fix", folder, "a", "", "--box", "100,100,180,180")
    assert (folder / "dedust" / "compare.html").exists()
    assert cv2.imdecode(np.fromfile(folder / "dedust" / "a_clean.png", np.uint8), 1).shape == p.shape

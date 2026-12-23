# bromide-dust

Removes dust from flatbed scans of photo prints. You scan each print twice, in different places on the glass. Dust
on the glass changes between the scans and the picture does not, so what is on only one of them is dust. It is
covered with the pixels of the other scan. Nothing is generated.

*Bromide* (ブロマイド) is the Japanese name for photo prints of idols and actors, which is what I scan.

![A print before and after, with every removed speck circled on the left](docs/hero.jpg)

<sub>One of my prints, scanned twice at 600 dpi. Everything that was removed is circled on the left.</sub>

![Six pairs of close-ups: fibres on hair, next to lettering, on skin and on fabric, and the same places clean](docs/details.jpg)

<sub>Close-ups from the same print. The dark ones are brightened, the same on both sides.</sub>

On this print the tool fixed 22 spots by itself. The numbered crops described below turned up 41 more: dust that sticks
to the print is on every scan, so you have to say that it is dust.

## Usage

Install it with [uv](https://docs.astral.sh/uv/):

```sh
uv tool install git+https://github.com/MuneAkira6/bromide-dust
```

1. **Scan every print twice** into one folder; file names do not matter. For the second scan, lift the print, blow
   the print and the glass with an air bulb, turn the print 180° and lay it down a centimetre or more away. Turn off
   sharpening and dust reduction in the scanner software.
2. **Clean the folder.**

   ```sh
   bromide-dust clean scans/
   ```

   It finds out which scans show the same print and writes a cleaned PNG of each to `scans/dedust/`. Your scans are
   not changed. Open `scans/dedust/compare.html` and press the space bar to flip between before and after.
3. **Look at what is left.** Pick the scan of each print you want to keep:

   ```sh
   bromide-dust check scans/ --keep IMG_0001,IMG_0004
   ```

   This writes sheets of numbered crops to `scans/dedust/check/`: the cleaned scan first, then the same place on the
   other scans. **A** means that another scan does not have it, which is nearly always dust. **B** means that every
   scan has it: stuck dust, but also lettering, jewellery and moles.

   ![Nine numbered crops, each showing the same place on two scans](docs/check.jpg)

   Here 1, 2, 4 and 14 to 17 are dust; 12 and 13 are lettering.
4. **Fix the numbers that are dust.**

   ```sh
   bromide-dust fix scans/ IMG_0001 1-3,7,12 --box 940,420,960,440
   ```

   `--box` is for something the sheets do not list. Every run starts again from the last `check`, so list all numbers
   each time; leave one out to undo it. If no patch fits, the spot is left alone and you are told.

With a single scan per print the tool still works, but it only fixes bright specks on dark, even areas.

## Mole or dust?

A dark speck on a face that is on every scan can be either. If another photo in the folder shows the same person,
`check` puts the same spot on that face next to it. A mole is there too, dust is not. The tool only shows the crops
and never decides: published detectors for marks on faces are wrong too often
([Park & Jain 2010](https://doi.org/10.1109/TIFS.2010.2049842)).

This part is optional. It needs two [InsightFace](https://github.com/deepinsight/insightface) models, which are **for
non-commercial research only** and not included:

```sh
uv tool install "bromide-dust[faces] @ git+https://github.com/MuneAkira6/bromide-dust"
```

Download [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) and put
`det_10g.onnx` and `w600k_r50.onnx` in `~/.insightface/models/buffalo_l/`, or point `--face-models` at them. Photos
from other folders can be added with `--refs`. Everything runs on your computer.

## How it works

- **Alignment.** SIFT features and a homography, then a smooth optical flow, because the scanner's carriage does not
  move evenly. Colours are matched channel by channel.
- **Comparison.** A pixel is suspicious if it differs from the other scans by more than the noise at that brightness.
  Spots on dark or even areas are fixed. On an outline, a spot is fixed only if the scans line up well around it and
  moving one of them by up to 3 px does not explain the difference.
- **Dust that every scan has.** A small tree model looks for bright specks on dark areas. Its training labels came
  from the comparison itself, on 26 scans. It is stored as plain arrays, not as a pickle.
- **Covering a spot.** One whole patch is copied from another scan, or from nearby if every scan is dirty there. It
  is blended in at the rim only, so the grain stays.
- **Only what you can see.** Each spot gets a visibility level from Blackwell's 1946 contrast thresholds, in the form
  given by [Crumey 2014](https://arxiv.org/abs/1405.4209). Spots nobody would notice when looking at the whole print
  are left as they are. `--view archive` judges at 100 % zoom instead.

## Limits

- Tested on one scanner only, a Canon LiDE 400 at 600 dpi, with glossy prints. The tree model was trained on scans from
  the same scanner.
- Not for magazines, posters and other halftone prints. Their dots look like dust, so `clean` skips them.
- Fine texture all over the picture hides dust. On a photo of a cracked oil painting, two simulated scans removed only
  3 % of the specks.
- Output is 8-bit.
- About 6 seconds per 6-megapixel scan on an Apple M2.

For film, look at [film dust](https://github.com/magholmes/film-dust) (Photoshop plugin),
[film-dedust](https://github.com/gradusnikov/film-dedust) (desktop app) or
[film-dust-removal](https://github.com/miyamorikyu/film-dust-removal) (skill for AI agents).

## Licence

MIT for the code. The face landmark template comes from InsightFace (code under MIT). The photo in the examples is
© KADOKAWA CORPORATION / プロジェクトイキヅライブ!

# Crossdate

**Numbered papyrus sheets for Scroll 1 (PHercParis4). With them villa's spiral fit, the program that unrolls a scroll, scores 9 to 19 points higher on the organisers' hidden points than with the automatic fibres alone: in the mean over the kinds of hidden points, at the five heights that had no part in choosing the recipe.**

**At a glance**

- **+9 to +19 points** over the automatic fibres alone, in the mean over the kinds of hidden points, at the five heights that had no part in choosing the recipe. Crossdate is ahead at all seven heights, with both random starts, on every kind of point.
- **+13 to +37 points on the marks,** the hidden points that count turns from sheet to sheet, at the same five heights.
- **1,116 cm2 of sheets that are sure,** in the format of VC3D's segments: the number of turns between two places 1 to 3 cm apart is wrong in only 3.1% of the tests.
- **38 mm of the scroll in one fit,** in 2 h 20 min on one graphics card, and within 1 point of five separate fits in the mean of their heights.

A spiral fit sees papyrus everywhere but not which turn a sheet belongs to. Where it slips by one sheet, everything outside of that place lies on the neighbour, and a line of text breaks off there. Crossdate counts the sheets along the organisers' winding rays, straight lines across the scroll: outward the number rises from sheet to sheet, and where neighbouring rays meet the same sheet it stays the same. Solved for all rays from z 7,400 to 17,600 at once, this gives the sheets their turns. The fit gets the turns; from turn 58 outward every point carries a grade as well.

![Score on the organisers' hidden points at seven heights, with the automatic fibres alone and with Crossdate](docs/pictures/lead.svg)

**Look at the sheets in the browser,** turn by turn, laid flat: https://rahuljayanofficial-cpu.github.io/crossdate/show/ (or here: `python -m http.server -d docs/show`)

<img src="docs/pictures/section.jpg" width="560" alt="One cross-section of the scroll with the numbered sheets, coloured by grade">

*The numbered sheets at z 14,500: turns 15 to 141 here, up to 146 at other heights.*

**The sheets** are in the format of VC3D's segments. What is called sure is the number of turns from place to place; the number counted from the middle of the scroll is still open beyond about turn 76. A mistake is a wrong number of turns between two places 1 to 3 cm apart on a hand-checked piece kept back.

| Sheets | File | Area, cm2 | Mistakes at 1-3 cm | In `marked.tif` |
|---|---|---|---|---|
| **sure,** turns 100 to 145 | [sheets_sure.zip](https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/sheets_sure.zip) | 1,116 | 3.1% (0.8 to 6.2) | 1 |
| **likely,** turns 80 to 146 | in [sheets.zip](https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/sheets.zip) | 1,206 | 4.2 to 10.0% | 2, 3 |
| **uncertain,** turns 58 to 146 | in [sheets.zip](https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/sheets.zip) | 1,938 | 29.7 to 45.4% at turns 58-99 below z 12,100; elsewhere, where tested, 9.9 to 35.9% ([in detail](docs/REPRODUCE.md#the-sheets-error-rates)) | 5, 6 |
| **inner,** turns 15 to 57 | [sheets_inner.zip](https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/sheets_inner.zip) | 1,041 | 0.6 to 5.4%, depending on the height | no such file |

`sheets.zip` holds all 4,260 cm2 from turn 58 up, the sure ones too. Of `sheets_inner.zip`, turns 48 to 57 below z 14,100 (157 cm2, not counted in the table) are partly one turn off; this leaves them out: `python -m crossdate.release.keep sheets_inner.zip --without 48 57 14100 --out sheets_inner`.

- **To annotate from today:**
  1. Unzip `sheets_sure.zip` into the segment folder of your volume package for scan 20260411134726.
  2. The name of a folder is its turn, `w100` to `w145`, in Crossdate's own count: `w140` is about the published winding 122. Up to about 76 both agree; at the published windings 90, 106 and 122 Crossdate has 5, 11 and 18 turns more ([how they compare](docs/REPRODUCE.md#the-turn-numbers-against-the-published-ones)).
  3. For the likely ones, too: `pip install .` here, then `python -m crossdate.release.keep sheets.zip --marked 1 2 3 --out sheets_likely`.
- **In the fit:** [ready input](https://github.com/rahuljayanofficial-cpu/crossdate/releases/tag/v1.0) for every height of the table and for 38 mm in one piece, [one command](#run-it), one graphics card.

**The score** is the mean over the kinds of hidden points: marks, arcs and hand-traced fibres, set by people, published by the organisers and kept out of both fits. At the five heights the marks, which count turns from sheet to sheet, gain 13 to 37 points, the arcs, at the two heights that have them, 10 to 19, single fibres 1 to 5. Over all points together, most of them on single fibres, Crossdate leads by 2 to 5. ([Every kind at every height](docs/REPRODUCE.md#the-main-table-by-kind-of-point).)

The count of the outer turns starts from the coordinates of the published unrolling, which was itself fitted with these points. Without those coordinates Crossdate still leads in the mean over the kinds, by 7.6 points at 8,000-9,000 and by 18.0 at 13,400-14,400, where the recipe was chosen ([the control, by every way of counting](#the-control)).

## The result

| Scan height (z) | Crossdate, random starts 1 and 2 | Automatic fibres alone | Lead of start 2 (range) | Second judge: Crossdate | Second judge: fibres alone |
|---|---|---|---|---|---|
| 8,000-9,000 | 71.6, 72.3 | 55.9 | +16.4 (13.0 to 19.4) | 71.5 | 65.3 |
| 12,400-13,400 | 64.0, 64.2 | 54.9 | +9.4 (4.3 to 14.7) | 74.5 | 62.9 |
| 13,400-14,400 | 76.5, 77.8 | 52.3 | +25.5 (19.6 to 30.3) | 71.8 | 65.0 |
| 14,175-15,175 | 69.6, 70.4 | 59.0 | +11.4 (6.1 to 17.9) | | |
| 15,000-16,000 | 67.3, 66.6 | 47.4 | +19.3 (15.7 to 23.1) | | |
| 15,360-16,360 | 64.9, 66.7 | 49.1 | +17.6 (13.5 to 21.9) | | |
| 16,300-17,400 | 66.8, 67.6 | 53.3 | +14.3 (10.8 to 21.2) | 86.7 (18 pieces) | 50.0 |

- **The recipe** was chosen at 13,400-14,400, with a look at the second judge at 16,300-17,400. The other five heights had no part in it; one of them, 14,175-15,175, shares 225 slices with the height where it was chosen.
- **Columns 2 to 4, the score:** the share of hidden points, in %, that villa's own satisfaction test finds on one turn, as the mean over the kinds. The four heights from 14,175 up have no arcs, so compare along a row, not down a column. From 13,400 up each height shares 60 to 640 slices with the next; the seven cover 6,000 different slices. The lead is that of start 2, which [the command](#run-it) makes; of start 1 at 15,360-16,360 only the shares were kept. Differences are taken before rounding, and all ranges on this page are 90% ranges.
- **Automatic fibres alone:** villa's defaults with the organisers' automatic fibres of 1 cm and longer as lines (`fibers.afv`), not as the published strips of surface, at the step where they score highest.
- **Last two columns, a second judge,** the share of steps that are right, read on start 1: a step is two places 1 to 3 cm apart on one hand-checked piece (turns 58 and up), right when the unrolling has the right number of turns between them. The count never used these pieces, except once, to choose among six settings; the other half of the hand-checked pieces ties it together. This judge was read at four heights. [Pieces, pairs and ranges](docs/REPRODUCE.md#hand-checked-pieces-kept-back).
- **Settings:** Crossdate runs in its own. The fibres alone run in villa's defaults, where they score higher: 52.3 at 13,400-14,400, against 43.1 in Crossdate's. [How the table was run](docs/REPRODUCE.md#how-the-main-table-was-run).

**Check it yourself:** `python -m crossdate.score --counts docs/scores.csv` computes the table with its ranges in a second, from how many points hold on every hidden line in every fit. The same program [scores any finished fit](docs/REPRODUCE.md#score-a-fit).

### The control

The published unrolling was fitted with the files that the hidden points come from ([its notes](docs/REPRODUCE.md#what-peoples-work-goes-in)), and Crossdate's count of turns 58 up starts from its coordinates. So the points could reach our fits indirectly. The control closes that path: the fit gets the automatic fibres and only inner sheets, turns 15 to 57, which an automatic count chose, numbered and placed without those coordinates and without hand-checked pieces. It was run at two heights.

- **In the mean over the kinds it leads by 7.6 points at 8,000-9,000 and by 18.0 at 13,400-14,400, where the recipe was chosen:** 63.4 against 55.9 (+7.6, 3.5 to 10.9) and 70.3 against 52.3 (+18.0, 11.3 to 22.7).
- **Over all points together it doesn't lead:** 43.7 against 47.7 and 43.9 against 44.3. Nor on hand-checked pieces of turns 58 up, where it has no sheets: 58.6 against 65.3 (-6.7, -10.6 to -2.4) and 63.2 against 65.0 (-1.8, -5.2 to 1.5).

The winding rays are the same for both sides. They were drawn on a fit of July 2026 whose inputs aren't published.

### 38 mm of the scroll in one fit

One fit over z 12,400 to 16,360 reaches 68.2 in the mean of the five heights it covers; five separate fits reach 68.5 (start 1) and 69.1 (start 2). So it stays within 1 point of both in the mean ([height by height](docs/REPRODUCE.md#the-counts-behind-the-tables)). It took 2 h 20 min on one NVIDIA L4.

![Turn 120 of the 38 mm fit laid flat, about 10 cm wide](docs/pictures/turn120.jpg)

*Turn 120 of this fit laid flat: the scan's own texture.*

## Run it

You need Linux and an NVIDIA card of 16 GB. Crossdate runs villa's spiral fit, so it goes into villa's environment: **[docs/UNROLL.md](docs/UNROLL.md) has every step from an empty machine**, and how to run another height. After steps 1 and 2 there:

    python -m crossdate.unroll.fetch --z 15360 16360 --out scroll1
    curl -fL --remote-name-all https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/fit_input_15360-16360.npz https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/SHA256SUMS
    sha256sum --check --ignore-missing SHA256SUMS
    python -m crossdate.unroll --ready fit_input_15360-16360.npz \
        --villa villa/spiral-fitting --inputs scroll1/spiral-inputs.json --axis scroll1/umbilicus.json \
        --object-store scroll1/p4.vcobj --object-store-author you --cache cache \
        --fibres scroll1/fibers.afv --hidden scroll1/eval_fibers/ --out out/

The first line fetches about 15 GB from the open bucket. The last one made start 2 at all seven heights, each in about 1 h 45 min on a 16 GB NVIDIA T4 or 1 h 15 min on an L4. The unrolled surfaces are in `out/fit/*/meshes/fitted/`, one tifxyz folder per winding (`w010` to `w179`) in the fit's own count: at these heights Crossdate's turn plus 22. Crossdate's sheets end at turn 146; outside of it the fit has only the automatic fibres. Everything else in this repository needs only Python 3.11 or newer and `pip install .`

## More on the sheets

One tifxyz folder per winding, in the coordinates of the 9.6 um level of scan 20260411134726.

- **Turns 58 to 146** (`sheets.zip`) lie at z 7,400 to 17,600. Filter turns 58 to 99 by `marked.tif`: below z 12,100 all of them are uncertain. At z 12,100-13,200 no sheet is called sure. In `marked.tif`, 0 is no surface, and 4 isn't used.
- **Turns 15 to 57** (`sheets_inner.zip`) lie at z 7,900 to 9,300 and 12,000 to 17,600. They have no `marked.tif`, because its grades were calibrated on the outer turns. They run only through crossings to which the count gives a certainty of 80 or more; the 0.6 to 5.4% of mistakes were read on the half of the hand-checked pieces that this count never saw.

## What went into the numbers

- **Turns 58 up:** half of the organisers' hand-checked pieces tie the count together, and the published unrolling picked which links between rays were tried. The other half judges; 641 of its pieces also fitted the certainty curve and are left out of every figure.
- **Turns 15 to 57, the released sheets:** the same half ties this count together, and at windings 15 to 17 it keeps the published numbers.
- **Turns 15 to 57 in the fits:** the fits use an inner sheet only where two counts agree; one of the two rests on hand-checked pieces. The other is automatic and gives the number and the place; one published number, on one small patch at turn 16, tells it where counting starts.
- **Indirectly** people's work enters both counts through the published axis of the scroll, the surface detectors, which their makers trained on labels, and a few settings of our solver.
- **The fit** gets none of the hidden points, and no hand-checked piece except through the sheets' numbers.

How the count is made: [METHOD](docs/METHOD.md). All commands in order and what was checked: [REPRODUCE](docs/REPRODUCE.md).

## Data and licences

Code: MIT ([LICENSE](LICENSE)). Sheets, crossings, fit input and pictures: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), because they are made from the open data of the Vesuvius Challenge:

> Vesuvius Challenge - CT Scans of Herculaneum Papyri (Angelotti et al.), CC BY-NC 4.0

If you use the code or any of these files, please credit: Rahul Jayan, Crossdate (2026), as in [CITATION.cff](CITATION.cff). Scroll 1 has terms of its own on top of that, on [its page in the data browser](https://scrollprize.org/data_browser/PHercParis4). Every input, its source and what was changed: [docs/DATA.md](docs/DATA.md). Copied MIT code: [NOTICE](NOTICE).

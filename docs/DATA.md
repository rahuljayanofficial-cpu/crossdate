# Data: what Crossdate reads, who made it, and under which terms

No scroll data lies in this repository. Every step reads what it needs from the addresses below while it runs. Licences were looked up at
their sources on 24 December 2026.

Two short forms are used here:

- `P4/` = `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/`, Scroll 1 in the Vesuvius Challenge's open bucket.
- `SPIRAL/` = `P4/representations/spiral/20260411134726-spiral-dataset-20261019084150/`, the open spiral dataset of that scroll.

**The licence of the open bucket is CC BY-NC 4.0:** its own [LICENSE.txt](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt),
the [data page](https://scrollprize.org/data#licenses) ("unless otherwise noted for specific assets"), and the entry of the scan
20260411134726 in the bucket's [metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json), under which the
predictions and the spiral dataset are listed. None of the inputs below is noted otherwise.

**Scroll 1 has terms of its own on top of that.** They stand on its [page in the data browser](https://scrollprize.org/data_browser/PHercParis4). The data may
be studied and tested, but until 25 June 2027 scholarly publication that rests on them, or on anything derived from them, needs permission: from the
Vesuvius Challenge, from the institution that keeps the scroll, or from the research teams chosen for it. This means claims, transcriptions,
translations, editions, interpretations and formal analyses. The page has the exact wording, also on how the period ends. The page of
[PHerc0332](https://scrollprize.org/data_browser/PHerc0332) has no such notice. This repository holds no text of the scroll, no reading of it and no interpretation.

## Inputs from the open bucket (CC BY-NC 4.0)

| Input | Address | Made by | What Crossdate takes from it | Passed on? |
|---|---|---|---|---|
| **Scan**, 2.4 um, ESRF Grenoble, 2026 | `P4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/` | Vesuvius Challenge | grey values in small cubes along the winding rays and beside marks (at 9.6 um), and around the places that are drawn | only as small cuts in pictures |
| **Surface prediction m7** | `P4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/` | Vesuvius Challenge, with the [m7 model](https://huggingface.co/scrollprize/surface_m7_nnunet) (Apache-2.0), which comes from the [1st-place solution](https://kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su) of the Kaggle competition "Vesuvius Challenge - Surface Detection" | where a sheet lies along a ray or a surface, and which crossings of neighbouring rays one sheet joins | no |
| **Surface prediction "recto"** | `P4/representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr/` | Vesuvius Challenge | the predicted sheets as a reference for the ink measure | no |
| **Lasagna cosine** | `P4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c_cos.ome.zarr/` | Vesuvius Challenge, with the [lasagna model](https://huggingface.co/scrollprize/lasagna) (MIT) | one wave for every sheet, as a further witness of a count | no |
| **3D ink predictions** | `P4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr/` and `.../20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/` | Vesuvius Challenge | how much predicted ink lies along a surface; `crossdate.ink` gives sums only, never a picture | no |
| **Published unrolling "generation 19"**, mesh and fit | `P4/segments/20260926044226-spiral-output-generation-19/`, in it `mesh/intermediate/tifxyz_normalized/` and `mesh/spiral-fit/` | Vesuvius Challenge ([notes of the fit's author](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/20260926044226-spiral-output-generation-19/mesh/spiral-fit/FIT_NOTES.md)) | the coordinates the count is written in (angle, height), which links are tried from turn 58 up, the turn number at windings 15 to 17 and just inside 57.5, the shape of a sheet between two crossings, and its grid | **yes, changed:** see "What we publish" |
| **Published unrolling of July 2026**, 28 strips | `P4/segments/20260701183124-w010-027/` to `P4/segments/20260701183151-w128-129/`, in each `mesh/intermediate/tifxyz_original/` | Vesuvius Challenge | a second unrolling to compare with | no |
| **Winding rays** | `SPIRAL/winding_inference/` | Vesuvius Challenge, with a winding model of its own | place and direction of every ray, the winding it was drawn for, and the published count to compare ours with | **place and direction, yes,** with our own counts on them |
| **Axis of the scroll** | `SPIRAL/umbilicus.json` | Vesuvius Challenge | the middle of the scroll at every height | no |
| **People's marks across the sheets** | `SPIRAL/relative_windings.json` | Vesuvius Challenge, set by hand | to measure an unrolling (`crossdate.judge`), to choose places by a rule and to draw rings in pictures (`crossdate.pictures`) | single marks as rings in pictures; the file, no |
| **Hand-checked pieces of sheet** | `SPIRAL/verified_patches/` | Vesuvius Challenge, verified by hand | half of them to number the crossings of the released sheets, turns 15 to 146: which of them lie on one sheet. The other half to measure an unrolling: points on the pieces and the area each stands for | no |
| **Traced papyrus fibres**, 645 files | `SPIRAL/eval_fibers/` | Vesuvius Challenge, traced by hand by one person, whom the files name "anon", between 15 August and 15 September 2026 | to measure the numbers of the turns (`crossdate.judge.fibres`): a fibre lies in one sheet, so its number stays the same along it | no |
| **Automatic fibres**, `fibers.afv` | `SPIRAL/fibers.afv` | Vesuvius Challenge | input of the unrolling (`crossdate.unroll`), and the run it is compared with | no |

villa's spiral fit reads further parts of the same dataset, such as normals and the outer shell. It can also take the traced fibres and people's marks; in
Crossdate's settings both are off, and they only judge. Its
[README](https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/README.md) lists them. They stay on the machine that runs the fit.

A copy of the spiral dataset also lies on the project's own server, `dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/`. There a separate
[agreement](https://dl.ash2txt.org/LICENSE.txt) applies, which doesn't allow the data to be passed on. Crossdate reads the copy in the open bucket.

## Model and code that are fetched while it runs

| Input | Address | Made by | Licence at the source | Passed on? |
|---|---|---|---|---|
| **Winding surface model v3**, weights | [scrollprize/winding_surface_model_v3](https://huggingface.co/scrollprize/winding_surface_model_v3) | Vesuvius Challenge | none stated: the page has no model card and no licence | no, it is fetched from there |
| **Network code of that model**, 13 files | [villa](https://github.com/ScrollPrize/villa) at commit `4aedfb25892acd8f2b662b6e6d50cc845df5335c` | Vesuvius Challenge; parts by Meta and DKFZ | MIT; four files under Apache-2.0 or the DINOv3 License, named in [NOTICE](../NOTICE) | no, it is fetched from there |

## What we publish

- **Code: MIT** ([LICENSE](../LICENSE)).
- **Pictures in `docs/pictures/`: CC BY-NC 4.0.** They show small cuts through the scan and places laid flat. Changed against the source:
  cropped, contrast stretched, turns, marks and scale bars drawn on them. They show papyrus, not writing.
- **The page in `docs/show/`: CC BY-NC 4.0.** The released sheets laid flat in the grey values of the scan, one pixel to 77 um, with their turn numbers
  and marks.
- **Sheets and crossings in a release: CC BY-NC 4.0,** because they are made from the data above. The sheets are surfaces through the places where
  m7 finds a sheet along the published rays, with Crossdate's turn numbers, those of turns 58 up with a certainty at every point.

Whoever uses them gives the credit below, says what they changed, and doesn't use them commercially
([licence text](https://creativecommons.org/licenses/by-nc/4.0/)). The terms for Scroll 1 above hold for them too, because they are derived from its data.

## Credit

If you use Crossdate, its code or its sheets, crossings, fit input or pictures, please credit: Rahul Jayan, Crossdate (2026), https://github.com/rahuljayanofficial-cpu/crossdate. They are made from the open data,
so its credit goes with it:

> Vesuvius Challenge - CT Scans of Herculaneum Papyri (Angelotti et al.), CC BY-NC 4.0

In full, as the [data page](https://scrollprize.org/data#how-to-cite) asks for: Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael
Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader,
C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri.* Vesuvius Challenge.

Older scans of the same scroll, made before 2025, belong to EduceLab-Scrolls. Crossdate doesn't read them; work that does cites: Parsons, S.,
Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using
X-ray CT.* [arXiv:2304.02084](https://arxiv.org/abs/2304.02084).

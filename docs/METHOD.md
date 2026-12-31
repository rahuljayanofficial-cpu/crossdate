# How Crossdate works

A scroll is one long sheet, wound up more than a hundred times. A surface fitted to it can be smooth, lie close to papyrus everywhere, and still have
counted wrong: where it has jumped over one sheet, every turn outside of that place is on its neighbour's sheet, and a fit does not find the way back
by small steps. Crossdate therefore counts the sheets with all heights together (z 7,400 to 17,600) before any surface is laid, and hands the counts to the fit.

```
winding rays + m7 ──► crossings ──► turn numbers + certainty ──► sheets (tifxyz) ─┐
                                          ▲                  └─► pairs, points ───┼─► villa's spiral fit ──► unrolled surfaces
              half A of the checked pieces                    automatic fibres ───┘
```

## 1. Count

Every place where a published winding ray meets a sheet of the m7 surface prediction is a *crossing*. Along a ray, turn numbers rise from crossing to
crossing. Between neighbouring rays, crossings that lie on one sheet should carry one number. Both kinds of statement get a price, and the whole
numbers with the lowest total price are found exactly, for all crossings at once. Half A of the organisers' hand-checked pieces of sheet ties its
crossings together, and the published unrolling picked which links between rays were tried. Several counts with different settings and witnesses
(among them the winding surface model v3) are then compared. Where they agree, and the links around a crossing hold, it gets a high certainty.

The two rules behind the certainty classes are in the package: the certainty of a count's numbers, from the links around each crossing
([certainty.py](../crossdate/number/certainty.py) with `certainty_weights.json`), and the stricter mark, where three counts and their vote hold
together ([mark.py](../crossdate/number/mark.py) with `mark_weights.json`).

## 2. Sheets

Crossings of certainty 80 and more are joined into one surface per turn. Every grid point carries its certainty class (`marked.tif`): sure, likely or
uncertain. The classes were set from the share of wrong steps measured on half B, separately by turn and height.

## 3. Unroll

`python -m crossdate.unroll` gives villa's spiral fit:

- **numbered sheets:** the sheets, cut into pieces of an eighth of a turn, each with its number as an absolute winding;
- **single points:** sure crossings away from the strictly marked parts of the sheets, 4,800 a step, at the weight of the absolute-winding loss;
- **pairs:** for every pair of places that villa draws from its winding rays, one pair of crossings with a known number of turns between them, in the
  same loss. Half go straight across the sheets (3 to 7 turns), half are slanted (1 to 7 turns, 1.5 mm to 3 cm along the sheet);
- **the organisers' automatic fibres**, as lines that each lie on one turn.

The ready inputs (`--ready`) hold the inner sheets, too, turns 15 to 57. The fits use an inner sheet only where two counts agree; one of the two, the
released count, rests on hand-checked pieces. The other is automatic and gives the number and the place. These sheets take their area's share of the
draws, and the draws of points and pairs grow with the area, so that the outer sheets pull as hard as without them.

No hand-checked piece goes into the fit. One whole number ties Crossdate's numbering to the fit's; it is read off the plain starting spiral. The
settings are in [settings.json](../crossdate/unroll/settings.json); the fit runs 30,000 steps. With
`--fast` the course takes 10,000 steps, whole turns are pulled in from step 6,000, the bending has a grid of 16 voxels instead of 32, and loose lines
pull with a radius weight of 2 instead of 6 ([settings_fast.json](../crossdate/unroll/settings_fast.json)).

## 4. Judge

The pieces that people checked were split by lot into half A and half B, block by block of the scroll. Half B is never an input. On it, two places 1 to
3 cm apart on one piece are a *step*; an unrolling keeps the step if it puts the two places the right number of turns apart. Ranges come from
resampling whole pieces, because the steps of one piece are not independent. The main table of the README uses the organisers' hidden points: hand-drawn
arcs, hand-traced fibres and marks, each read with villa's satisfaction test (`satisfaction_metrics.py`), then the mean over the kinds. Hand-traced fibres that are kept back give a second measure
(`crossdate.judge.fibres_fair`), and automatic fibres that nearly copy one of them are left out of the inputs.

## Where the programs are

The released count, the choice of crossings, the laying and the merge are in `crossdate/release`; the order, the inputs and what was checked are in
[REPRODUCE.md](REPRODUCE.md).

## References

- Paul Henderson, *Virtually Unrolling the Herculaneum Papyri by Diffeomorphic Spiral Fitting*, arXiv:2512.04927.
- villa, https://github.com/ScrollPrize/villa

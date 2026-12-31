# Rebuild the results

## The page

`python docs/build.py` fills the links from [results.json](results.json) into README.md and UNROLL.md. All addresses come from the one
value `FILES_URL`. The cross-section and the sure part of the sheets are made from the released files:

```bash
python -m crossdate.pictures.section sheets.zip sheets_inner.zip --z 14500 --out docs/pictures/section.jpg
python -m crossdate.release.keep sheets.zip --marked 1 --turns 100 146 --out sheets_sure
```

## The unrolling

Set up villa and fetch the scan's data as in [UNROLL.md](UNROLL.md), download the ready inputs, and run the command in the
[README](../README.md#run-it). One file belongs to each row of the main table:

| File | Row |
|---|---|
| `fit_input_8000-9000.npz`, `12400-13400`, `13400-14400`, `14175-15175`, `15000-16000`, `15360-16360`, `16300-17400` | the seven heights |
| `fit_input_12400-16360.npz` | 38 mm in one fit |

Without `--fast` the command runs the course of the main table: 30,000 steps with random seed 1, which is the table's start 2. Start 1 had seed 0: add
`optimizer_random_seed` 0 to the settings for it. With `--fast` it runs [the fast course](#the-fast-course). The command leaves out up to 7 of the 1,696 to
2,296 pieces that start 1 had: beside angle 0 it sets aside one more column of cells than start 1 did before it asks for 20 cells, and the pieces that miss
this hold 20 to 25 cells each, under 0.07% of all cells at any height. For the fibres alone, run villa itself with its default settings and the fibres as input.

```bash
pytest tests/test_unroll.py tests/test_unroll_ready.py   # the inputs and settings, on a made-up scroll; needs no download
```

## The main table by kind of point

The score at a height is the mean over the kinds of points there. Start 1 of Crossdate / fibres alone at the step used in the main table, in %:

| Height | Arcs | Hand-traced fibres | Marks | Lines (points): arcs, fibres, marks | All points together |
|---|---|---|---|---|---|
| 8,000-9,000 | 87.4 / 68.2 (+19.2) | 47.1 / 46.5 (+0.7) | 80.3 / 52.9 (+27.4) | 46 (1,528), 194 (25,895), 32 (361) | 49.8 / 47.7 |
| 12,400-13,400 | 63.1 / 54.4 (+8.7) | 49.7 / 44.5 (+5.2) | 79.2 / 65.8 (+13.4) | 6 (195), 291 (34,597), 26 (149) | 49.9 / 44.7 |
| 13,400-14,400 | 91.6 / 66.3 (+25.3) | 48.2 / 44.1 (+4.1) | 89.6 / 46.5 (+43.1) | 8 (273), 272 (33,242), 19 (144) | 48.8 / 44.3 |
| 14,175-15,175 | | 49.7 / 47.4 (+2.3) | 89.4 / 70.6 (+18.8) | 260 (28,586), 15 (85) | 49.8 / 47.5 |
| 15,000-16,000 | | 51.9 / 50.3 (+1.6) | 82.7 / 44.4 (+38.3) | 233 (24,528), 41 (324) | 52.3 / 50.2 |
| 15,360-16,360 | | 53.2 / 50.4 (+2.8) | 76.5 / 47.8 (+28.7) | 213 (23,176), 35 (230) | 53.4 / 50.3 |
| 16,300-17,400 | | 46.3 / 43.4 (+2.9) | 87.3 / 63.3 (+24.1) | 180 (14,398), 5 (79) | 46.5 / 43.5 |

**How it is read:** arcs are the collections of the dataset's `same_windings.json`, marks those of `relative_windings.json`, traced fibres the files of
`eval_fibers/`. Each line is cut to its longest run inside the heights and set at points 16 voxels apart (villa's `longest_run_in_z_window` and
`regular_unattached_strip`), arcs and fibres without a number, marks with their relative one. villa's `get_unattached_pcl_satisfied_counts`
(`satisfaction_metrics.py`) then gives for every line the points that hold and all its points. The share of a kind is the sum of the first over the sum
of the second. "All points together" sums over the kinds in the same way; there the many points of the traced fibres decide.

### The counts behind the tables

[scores.csv](scores.csv) holds, for every hidden line at every height, its kind, its number or file name in the organisers' dataset, its points, and for
every fit how many of them hold. It holds no coordinates. One command computes the tables from it, with their ranges, in a second and without a card:

```bash
python -m crossdate.score --counts docs/scores.csv
```

It prints both starts of Crossdate, the fibres alone in villa's settings and in Crossdate's, the control, the 38 mm fit and both starts of the fast
course. Of start 1 at 15,360-16,360 only the shares were kept, so its lead (+15.8, 11.6 to 19.6) can't be computed again; that of start 2 is
+17.6 (13.5 to 21.9). The 38 mm fit against the fits of single heights:

| Height | 38 mm in one fit | Single fit, starts 1 and 2 |
|---|---|---|
| 12,400-13,400 | 63.3 | 64.0, 64.2 |
| 13,400-14,400 | 75.0 | 76.5, 77.8 |
| 14,175-15,175 | 68.9 | 69.6, 70.4 |
| 15,000-16,000 | 67.7 | 67.3, 66.6 |
| 15,360-16,360 | 66.3 | 64.9, 66.7 |
| **Mean of the figures above** | **68.2** | **68.5, 69.1** |

### How the main table was run

30,000 steps; two random starts for Crossdate, one for the fibres alone. At 15,000-16,000 the fibres had two starts, and the better one is shown. Their
figure is the one at the step where they score highest; at 12,400-13,400 only step 30,000 was read. That step was picked on the same points, which favours
the fibres. Leads, 90% ranges (from drawing whole lines or pieces again) and the second judge belong to start 1 of Crossdate; at 15,360-16,360 the lead
is that of start 2, because only the shares of start 1 were kept.

Both sides read the same scan, normals, rays and fibres. They run in different settings: the fibres alone in villa's defaults, Crossdate in
[its own](../crossdate/unroll/settings.json). In Crossdate's settings the fibres alone reach 43.1 at 13,400-14,400, against 52.3 in villa's, so the table
shows their better run ([numbers and settings apart](#numbers-and-settings-apart)).

**The recipe was chosen at two heights:** the settings and the inner sheets at 13,400-14,400, on the hidden points and on the pieces kept back; which outer
sheets and single crossings go in, at 16,300-17,400, on the pieces kept back. The other five heights had no part in it.

**What "automatic fibres alone" means:** the organisers' automatic fibres from `fibers.afv`, all of 1 cm and longer that cross the heights, each as one line
that lies on one turn, without a number and without links from fibre to fibre (18,936 at 13,400-14,400). Those that nearly copy a hidden fibre are left out.
No tracks and no patches go in. The organisers also publish narrow strips of surface along such fibres, which a fit takes in place of patches; the table's
fibres are the lines.

### Hand-checked pieces kept back

The last two columns of the main table: start 1 of Crossdate and the fibres alone, turns 58 up, without the 641 pieces of the certainty curve. A pair is
two places 1 to 3 cm apart on one piece; the ranges (90%) come from drawing whole pieces again:

| Height | Pieces | Pairs | Crossdate / fibres | Lead |
|---|---|---|---|---|
| 8,000-9,000 | 61 | 16,385 | 71.5 / 65.3 | +6.2 (0.1 to 12.1) |
| 12,400-13,400 | 61 | 16,102 | 74.5 / 62.9 | +11.7 (4.6 to 18.1) |
| 13,400-14,400 | 52 | 16,543 | 71.8 / 65.0 | +6.8 (0.7 to 12.5) |
| 16,300-17,400 | 18 | 3,936 | 86.7 / 50.0 | +36.7 (19.5 to 52.9) |

The program that read these columns is not part of the package.

### Numbers and settings apart

At 13,400-14,400 the fibres alone were also run in Crossdate's settings (30,000 steps, one start, read at the last step; only the pull to whole turns in
the last 5,000 steps was off):

| Input | Settings | Arcs | Fibres | Marks | Mean |
|---|---|---|---|---|---|
| Automatic fibres alone | villa's defaults (main table) | 66.3 | 44.1 | 46.5 | 52.3 |
| Automatic fibres alone | Crossdate's | 44.0 | 43.8 | 41.7 | 43.1 |
| Crossdate, start 1 | Crossdate's | 91.6 | 48.2 | 89.6 | 76.5 |

In the same settings the numbered sheets are worth +33.3 (27.0 to 39.0). The main table uses the fibres' better run, +24.2.

### The fast course

`--fast` puts the whole course of the fit into 10,000 steps, with a finer grid for the bending and less pull from loose lines
([settings_fast.json](../crossdate/unroll/settings_fast.json)). It takes about half the time on the same card, because a step on the finer grid is slower.
Two random starts each:

| Scroll and height | 30,000 steps | `--fast`, 10,000 steps |
|---|---|---|
| Scroll 1, 8,000-9,000 | 71.6, 72.3 | 71.2, 71.9 |
| Scroll 1, 12,400-13,400 | 64.0, 64.2 | 62.2, 59.1 |
| Scroll 1, 14,175-15,175 | 69.6, 70.4 | 70.0, 68.6 |
| Scroll 1, 15,360-16,360 | 64.9, 66.7 | 66.8, 66.8 |
| **Mean** | **68.0** | **67.1** |

These settings were chosen at 13,400-14,400, which is why that height isn't in the table.

**The settings on a second scroll, PHerc0139.** The numbering was not tried there, only the settings, and nothing was tuned there. Three fits over
z 8,000 to 11,000, one start each: villa's defaults reach 26.8% (24.1 to 29.9) in 30,000 steps, the fast settings 29.0% (26.6 to 31.6) in 10,000. The two
ranges overlap: as good, not better. Villa's defaults squeezed into 10,000 steps reach only 18.3%, so what the fast settings gain over that (+10.7, 8.3 to
12.9) comes from the settings, not from the shorter course.

These ranges are 95% ranges, and the score is another one than in the tables above: the share of points on hand-traced fibres that lie within a quarter turn
of their place, with a sheet on both sides. The input is the open scan's normals and density, the centre line, and pieces of sheet without turn numbers from
cleanpieces, a separate December entry; the 30,000-step fit was run for that entry, the other two for this one. The sampling of the pieces (2,880 of 100
points a step) was changed from villa's default, alike in all three. This scroll has no fibre directions in the open data, so that one loss is off.

**The settings alone** work with any spiral fit: [settings_any_scroll.json](../crossdate/unroll/settings_any_scroll.json) holds the 44 fields as they ran on
PHerc0139, with nothing in them that belongs to one scroll. Give it to villa as it is:

```bash
FIT_SPIRAL_CONFIG_OVERRIDES="$(cat crossdate/unroll/settings_any_scroll.json)" python fit_spiral.py ...
```

Where a scroll has fibre directions, set `loss_weight_fiber_directions` to 4, as on Scroll 1.

### Score a fit

In the environment of [UNROLL.md](UNROLL.md), with any finished fit of Scroll 1, yours or this one:

```bash
python -m crossdate.score --villa villa/spiral-fitting --axis scroll1/umbilicus.json --fit out/ --against fibres_alone/
CROSSDATE_VILLA=$PWD/villa/spiral-fitting pytest crossdate/tests/test_score.py      # the same way through villa's test, with made-up points
```

It reads the hidden points from the public bucket and prints for each kind the lines, points, points that hold and the share, then the mean over the
kinds and the share over all points, each with its 90% range (whole lines drawn again, 4,000 times). `--against` is optional: a second fit of the same
heights, and the difference with its range from the same draws, as in the main table. For a fit that villa's `fit_spiral.py` made without Crossdate
add `--villas-axis against` (or `fit`): there the scroll's axis is smoothed within the fit's own heights only.

The main table was read on graphics cards. Read again on a processor, where villa evaluates the flow in another way, two of its fits (start 2) gave
64.2 for 64.2 at 12,400-13,400 and 66.8 for 66.6 at 15,000-16,000: 3 of 34,597 and of 24,528 fibre points and one of 324 marks fall on the other side of
the line.

## The crossings file

`crossings.npz` (9,453,073 crossings, turns 14 to 146, 57.6 MB) is made from the count's own output: its rows, its rays, the numbered crossings of
certainty 80 and of the stricter mark, and the inner solve.

```bash
python -m crossdate.unroll.crossings --tables "tables/table_*.npz" --rays "rays/rays_m7*.npz" --sure "sheets/loose_*.npz" \
    --mark sheets/clean_whole.npz --inner numbers_A.npz --axis umbilicus.json --out crossings.npz
```

## The released count and sheets, step by step

From the scan to the numbered sheets, in the order they ran. `python -m crossdate.release.run` (no step) lists what every step reads and writes.
Every step takes `--in`, one folder that holds (anywhere below it) what it reads, and `--out`. Put the outputs of the earlier steps below `--in`.
The programs are the ones of the measured runs; what differs is that folders are arguments.

### Where the inputs come from

Everything is in the open bucket `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/`:

- the published fit: `segments/20260926044226-spiral-output-generation-19/mesh/spiral-fit/checkpoint_autosave.ckpt` (1.29 GB), and its mesh in
  `.../mesh/intermediate/tifxyz_normalized/` (650 MB);
- the axis: `representations/spiral/20260411134726-spiral-dataset-20261019084150/umbilicus.json`;
- the scan, the surface prediction m7, the organisers' winding rays and hand-checked pieces: read by the programs while they run.

### What people's work goes in

- Half of the hand-checked pieces (half A) tie crossings in every count of turns 58 up and in the inner solve (`inner-solve`), which `sheets_inner.zip`
  and the inner part of `crossings.npz` come from. The other half judges.
- The outer counts keep the published number for the crossings inside winding 57.5 that lie within 0.3 of a whole winding. The inner solve keeps it
  at windings 15 to 17.
- The inner sheets in the ready fit inputs come from a second, automatic count over each height alone: the same solver without half A and without
  published numbers. One patch of one sheet at turn 16 gets a number, which only says from where to count. At 13,400-14,400 it gives 96.1% of the inner
  solve's sure crossings of turns 15 to 47 the same number. The fits use an inner sheet only where the two counts agree, laid through the crossings both
  agree on; one of the two, the inner solve, rests on hand-checked pieces.
- The outer counts, turn 58 up, take their coordinates (angle, height, and which links are tried) from the published fit "generation 19". Its
  [notes](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/20260926044226-spiral-output-generation-19/mesh/spiral-fit/FIT_NOTES.md)
  list `eval_fibers/` and `relative_windings.json` among its inputs, its checkpoint also `same_windings.json`: the files the hidden points of the main
  table come from. So they reach the outer turns of Crossdate indirectly, and the fibres alone don't have that.
- The two inner counts don't. They take the angle about the scroll's published axis and the height in the scan, and link crossings by their distance and
  by a walk along m7 (`crossdate/release/inner/world.py`, `slab_links.py`). Of generation 19 they use only which crossings lie outside its turn 14.5, so
  belong to the range at all, and the numbers they start from: windings 15 to 17 for the inner solve, the one patch at turn 16 for the automatic count.
- How much hangs on it: with the automatic fibres and only the inner sheets that the automatic count chose, numbered and placed by itself (no outer
  sheet, no hand-checked piece, no published number but the start), the score is 70.3 at 13,400-14,400 (+18.0 over the fibres alone, 11.3 to 22.7) and 63.4 at
  8,000-9,000 (+7.6, 3.5 to 10.9). The result is mixed: the gain is in the arcs and marks, not in the single fibres, which are most of the points.

  | Control / fibres alone | Mean over the kinds | All points together | Hand-checked pieces, turns 58 up |
  |---|---|---|---|
  | 13,400-14,400 | 70.3 / 52.3 (+18.0, 11.3 to 22.7) | 43.9 / 44.3 | 63.2 / 65.0 (-1.8, -5.2 to 1.5) |
  | 8,000-9,000 | 63.4 / 55.9 (+7.6, 3.5 to 10.9) | 43.7 / 47.7 | 58.6 / 65.3 (-6.7, -10.6 to -2.4) |

  The control has no sheets from turn 58 up. With them (the main table) Crossdate leads on all three measures at both heights.
- In that control, too, sheets of turns 48 to 57 below z 14,100 go in without their number. This rule comes from the released inner count, which the hand-checked
  pieces helped to make and to judge. No piece goes in, but the rule knows of them.
- The winding rays, which both sides of the main table read, were drawn on a fit of 27 July 2026 (their `manifest.json` names it). What went into that
  fit isn't published with them.
- The surface models m7 and v3 were taught by their makers on labelled data.
- The certainty curve is fitted on 641 pieces of the judging half, turns 64 to 129. Every figure on that half leaves them out.
- Through this curve and two constants of the prices in our solver, people's work enters both counts.
- The judging half was also used once, to choose among six settings of the outer count, on two stretches (z 7,370 to 9,440 and 12,000 to 14,000). The heights
  8,000-9,000 and 12,400-13,400 of the main table lie in them, 13,400-14,400 in part. The hidden points were not used for it.
- Which whole turns the main count holds was decided by a rule written down before, applied to the tests of each turn.
- Sheets follow the published fit's shape between crossings, and keep its points where they lie within a tenth of a turn of the counted sheet.

### The chain

`R` below stands for `python -m crossdate.release.run`. Times are those of the measured runs, on 4 processors without a graphics card unless
said otherwise.

```bash
# 1. the winding rays counted on m7, and v3 read along them: crossdate.recount (see "The count, step by step" below)
# 2. the count's row tables and what goes with them
R tables      --in rays --out in/tables            # table_<from>_<to>.npz
R ties        --in in --out in/ties                # which neighbouring crossings m7's sheet joins
R places      --in in --out in/pieces              # points on the hand-checked pieces
R heights_fit --in in --out in/pieces              # their height in the fit's coordinates
python -m crossdate.release.points_in_fit --quarter quarter.npz --fit checkpoint_autosave.ckpt --axis umbilicus.json \
    --out in/pieces/points_in_fit.npz
R points      --in in --out in/pieces
R prices      --in in --out in/prices              # how likely m7 missed a sheet at a step (from v3 along the rays)
R phi         --in in --out in/prices              # v3's position at every crossing
# 3. the counts and their vote
R count-m7      --in in --out in/m7                # 25 min
R count-heights --in in --out in/heights           # 17 min
R turn-tests    --in in --out in/turns             # every whole turn tested: switches_held.npz; up to 9 h
R decide-turns  --in in --out in/decided
R count-main    --in in --out in/main              # 12 min
REGION="14000 15200" R vote --in in --out in/vote/h6      # v3 alone; 63 min for one stretch; nine stretches: h1 to h7, fresh, slab
# 4. certainty and its calibration
python -m crossdate.release.half_b --rows T.npz --pieces in/pieces/pieces_all.npz --heights in/pieces/fitz_pieces.npz \
    --split crossdate/release/counts/main/split_first.npz --out half_b.npz
python -m crossdate.release.certainty.apply --solution in/main/n_second.npz --links links.npz --rows T.npz \
    --weights crossdate/release/inner/sure_weights.json --half-b half_b.npz --marks-out marks_b.npz --out sure_first.npz
python -m crossdate.release.certainty.fit_weights --half-b half_b.npz --solution in/main/n_second.npz --marks marks_b.npz --rows T.npz --out fit
python -m crossdate.release.certainty.apply --solution in/main/n_second.npz --links links.npz --rows T.npz \
    --weights fit/sure_weights.json --out sure_clean_all.npz
# 5. which crossings the sheets go through
python -m crossdate.release.choose --rows T.npz --main in/main/n_second.npz --m7 in/m7/n_held_0.3_x2.npz \
    --heights in/heights/n_held_lr.2_x2_s4_h_f.npz --certainty sure_clean_all.npz --vote in/vote --out chosen
# 6. lay the sheets, once for every file of chosen/ (clean_* -> sheets/sheets_s<from>, loose_* -> sheets/sheets_l<from>); 20 min each
python -m crossdate.release.lay --crossings chosen/loose_14200.npz --tables in/tables --fit checkpoint_autosave.ckpt \
    --axis umbilicus.json --mesh mesh --out sheets/sheets_l14200
# 7. join the parts: one folder per winding, with marked.tif
python -m crossdate.release.merge --parts sheets --out release_sheets
# 8. the inner turns
R inner-links --in in --out in/inner               # the slab z 15,000 to 16,100
for s in g0:7240:8060 low2:8000:9100 g1:9040:9960 low1:9900:11000 g2:10940:12160 g3:12040:13260 g4:13140:14160 \
         g5:14040:15060 g6:16040:17660; do IFS=: read SLAB Z0 Z1 <<< "$s"; SLAB=$SLAB Z0=$Z0 Z1=$Z1 R inner-slab --in in --out in/inner; done
R inner-solve --in in --out in/inner               # numbers_A.npz, 60 min
# 9. the automatic count of one height, without pieces, and the inner sheets of the ready inputs; 60 voxels more than the height on either side
COUNT=auto STRETCH="13340 14460" PARTS=g4,g5 R inner-solve --in in --out in/auto      # numbers_auto.npz, 2 min
python -m crossdate.release.inner_sheets agree --count in/auto/numbers_auto.npz --released in/inner/numbers_A.npz --sheets sheets_inner.zip \
    --axis umbilicus.json --z 13400 14400 --out inner.npz                             # the ready inputs' inner sheets
python -m crossdate.release.inner_sheets alone --count in/auto/numbers_auto.npz --axis umbilicus.json --z 13400 14400 --out laid.npz     # the control's
```

`PARTS` are the slabs of step 8 that the stretch touches. `inner.npz` holds the pieces as grids of points; in a `fit_input_*.npz` the same pieces are
packed with the outer sheets and the fibres (its fields: `crossdate/unroll/ready.py`).

`T.npz` and `links.npz` are the list of all crossings and their links, which the counting programs write into their work folder (`--tmp`). The vote
runs on Linux.

### What was checked again from this package

Each on the stored inputs of the real run, against its stored output:

| Step | Compared | Agreement |
|---|---|---|
| choice of crossings | 13 files, crossings and numbers | 100% |
| certainty | 517,593 crossings of the left-out pieces | 100% |
| fit of the certainty curve | 41 weights | within 0.0021 |
| crossings on the left-out pieces (`half_b`) | 583,626 rows, all five columns | 100% |
| points in the fit (the fit's numbers as .npz) | 49,005 of 5,880,572 points, winding | at scan heights 9,000 to 17,000 over 99.9% within 0.005; differs below 7,000 |
| table of the inner slab (z 15,000 to 16,100) | 581,308 crossings, nine columns, and the grouping into rays | 100% |
| laying, the part from z 14,200 (1,043,143 chosen crossings, windings 58 to 146) | 2,196,396 surface points of 85 windings, and the areas | 100%, every point at the same place |
| `inner-slab`, one slab (z 9,040 to 9,960) | rays, table of 482,719 crossings, 3,337,803 blind links | 100% |
| the vote, one stretch (`REGION="14000 15200"`) | 1,349,641 crossings; every 16th ray compared (84,866 rows): the three numbers, their parts and the marks | 100% |
| the automatic count (`COUNT=auto`), z 13,340 to 14,460 | 530,647 numbered crossings: both numbers, the certainty, the place | 100% |
| the control's inner sheets (`inner_sheets alone`), 13,400-14,400 | 556 pieces, every point | 100% |
| the ready input's inner sheets (`inner_sheets agree`), from the stored cut of the released sheets | 657 pieces, every point | 100%, rounded to a voxel |
| the same from `sheets_inner.zip` | 82,504 points; 658 pieces, stored 657 | 96.7% within a voxel, 99.6% within two |
| error rates of the sheets, turns 58 up | 28 rows of tests on the pieces kept back | 100% |
| merge of the sheets | x, y, z, layer, marked of 89 windings, and the areas | 100% |
| second count (m7), a slab of 300 voxels solved alone (z 10,300 to 10,600) | 172,196 steps along rays: the same turns between two crossings | 94.2% |
| the same: the turn's number | 222,000 crossings | 94.5% at windings 40 to 57, 6 to 14% further out |
| inner solve, one slab (`PARTS=low2`, z 7,800 to 9,300) solved alone | 626,756 crossings, the turn's number | 87.5%; 99.8% at windings 14 to 45, 74.6% at 45 to 62 |

A slab solved alone can't give the numbers of the whole scroll far from where the turns are anchored: every sheet that m7 misses or doubles is
decided by all heights together. The counting programs and the inner solve were not run again over all heights. `turn-tests`, the other stretches of the vote and the programs for the inputs other than the ones above were not compared with stored outputs.

### The sheets' error rates

`python -m crossdate.release.sheet_tests docs/sheet_tests.csv docs/sheet_tests_inner.csv` recomputes them from the kept counts of every piece, without a
download. A test is a pair of crossings 1 to 3 cm apart on a hand-checked piece of the judging half; the count read is the one that the other half ties.
The README's figures: sure 3.1% (turns 100 up); likely 4.2% (turns 100 up, certainty 80), 8.2% (turns 100 up at z 12,100-13,200) and 10.0% (turns 80 to 99
from z 13,200 up, 4.4 to 17.0, on 44 pieces). The uncertain ones, by place:

| Uncertain sheets | cm2 | Wrong at certainty 80 or more | Of these, wrong where the stricter mark holds |
|---|---|---|---|
| turns 58-79 / 80-99 below z 12,100 | 791 | 29.7% / 40.4% | 39.8% / 45.4% |
| turns 58-79 / 80-99 at z 12,100-13,200 | 252 | 35.9% / 32.0% | 21.0% (4 pieces) / 12.9% |
| turns 100 up at z 12,100-13,200 | 101 | 9.9% | likely, not uncertain |
| turns 58-79 / 80-99 from z 13,200 up | 678 | 20.1% / 16.6% | 2.5% on 15 pieces, too few to call them likely / likely, not uncertain |
| turns 100 up at z 15,000-16,100 | 112 | not measured | sure, not uncertain |

Another 4 cm2 lie at the borders of these heights. The figures for turns 100 up outside of z 12,100-13,200 leave out every piece that touches z 12,100-13,200 or
15,000-16,100, because the mark was fitted or tried there.

### The turn numbers against the published ones

501,667 of the released crossings lie within 3 voxels of a place of the published unrolling whose winding is known. Crossdate's turn minus the published
winding there, as the median: 0 at the published windings 58 to 76, 5 at 88 to 92, 11 at 104 to 108 and 18 at 120 to 124. So `w140` is about the published
winding 122. This sets two counts side by side and doesn't say which of them is right so far out; that is still open. The error rates above ask something
else: how many turns lie between two places 1 to 3 cm apart on one piece.

## The count, step by step

The commands below run the count's parts from public data: recounting along the rays, numbering, export and measuring. The released sheets were made
with a later version of this count (several counts compared, and a certainty class): see the section above and [METHOD.md](METHOD.md).

Every result comes from files that anyone can fetch, and from six scripts that run one after the other. Each script calls the package's own
commands and nothing else, so it also shows how to call them one by one. What the steps do and why: [METHOD.md](METHOD.md). Where the data comes
from: [DATA.md](DATA.md).

```bash
pip install -e ".[fit,test]"      # Python 3.11 or newer
bash scripts/1_fetch.sh           # published fit, its mesh, axis, marks, checked pieces
bash scripts/2_count.sh           # count the sheets along the winding rays again    (graphics card)
bash scripts/3_turns.sh           # give every crossing the number of its turn, and lay the turns
bash scripts/4_export.sh          # one tifxyz folder per winding
export TEST_VERSION=1             # the same once more without half of the checked pieces, which measure this version in step 5
bash scripts/3_turns.sh && bash scripts/4_export.sh
unset TEST_VERSION
bash scripts/5_measure.sh         # the tables
bash scripts/6_pictures.sh        # the pictures
```

The scripts need `bash` and `curl`, on Linux, on a Mac, or in Git Bash on Windows. What they fetch goes into `data/`, what they make into `out/`. A
file that is there already isn't fetched again, and the counting goes on where it stopped. The export writes only into new folders: take
`out/windings`, `out/ours` and `out/published` away before you run step 4 a second time. The test version lies in `out/test/`.

## Settings

They stand in `scripts/settings.sh`, and each can be set from outside:

| Name | Default | Meaning |
|---|---|---|
| `HEIGHTS` | `7377 17611` | from and to, z in voxels of 9.6 µm. All published rays from winding 60 outward start between these two |
| `PUBLISHED` | `64-129` | the published windings whose papyrus is worked on. Ours begin at the same number and run to the last one that a ray has seen |
| `TRUSTED` | `57` | up to this turn the published numbers are right. All others follow from them |
| `CHOICE` | not set | a settings file for the whole turns in question, see step 3; its form stands in `crossdate/number/choice.py` |
| `TEST_VERSION` | not set | `1` makes the test version in steps 3 and 4 |
| `NO_V3` | not set | `1` on a machine without a graphics card: step 2 counts on m7 alone, and step 3 numbers the crossings without v3 |
| `DATA`, `OUT` | `data`, `out` | folders |

One slab of 10.6 mm makes a good first run, after step 1. The first line says how many cubes it takes, before anything is computed:

```bash
python -m crossdate.recount cost --heights 15000 16100 --strides 176 --new data/generation19
export HEIGHTS="15000 16100" OUT=out_slab
bash scripts/2_count.sh && bash scripts/3_turns.sh && bash scripts/4_export.sh
```

Without a graphics card, `export NO_V3=1` before the last line. Give that run a folder of its own, `OUT=out_no_v3`.

This run tries the commands. A slab counted alone doesn't give the numbers of the released sheets, which come from all heights together and several
counts ("The chain" above), so what step 5 measures on it isn't the quality of the release.

## Step by step

### 1. Fetch

| File | Size |
|---|---|
| `generation19.ckpt`, the published fit | 1.29 GB |
| `generation19/`, its mesh, cut into one folder per winding | 650 MB on disk; cutting it takes 700 MB of memory |
| `relative_windings.json`, people's marks | 0.8 MB |
| `umbilicus.json`, the axis | 12 KB |
| `pieces.npz`, the checked pieces for the judge | 7 MB |
| `quarter.npz`, points on the checked pieces for the numbering, 5.9 million | 58 MB |

`crossdate.judge.sample_pieces` makes the last two from 22,563 folders of checked pieces. On one of Kaggle's machines (4 processors) it took 381 s
and at most 6.4 GB of memory.

The scan and the predictions aren't fetched as a whole. Every command reads the blocks that it needs from the open bucket while it runs.

### 2. Count

`m7` counts the sheets along the published rays on the surface prediction m7. These are the crossings that step 3 numbers. `read` then runs the
winding model v3 along the same rays, and `count` holds both against each other. `check` holds the stricter count against the rules of the team's
spiral fit, and `agree` asks whether neighbouring rays count the same, for this count and for the published ones.

- **The count on m7** needs no card. It reads m7 and the cosine from the open bucket, so the network decides: 1,167 rays took 81 s with three threads.
  All heights, 817,680 rays, took 31 minutes on one of Kaggle's machines without a card (4 processors). The state stays beside the result
  (`rays_m7.state.npz`), and the same command goes on from there.
- **What v3 takes.** `python -m crossdate.recount cost --heights 7377 17611 --strides 176 --new data/generation19` counts the cubes. While `read`
  runs, its log gives the seconds for one cube, and at its end the peak memory.
- **Without a card** `read` runs too, which is enough to try a layer or two (`--layers 1`). On Kaggle's machine without a card (4 processors) one cube
  took 148 to 187 s, and loading v3 30 to 62 s, its download included.
- **`count`** needs no card. On a laptop, one process took 4.1 s and 195 MB of memory for 2,841 rays, and 5.6 s and 249 MB for 5,309.
- **On disk.** The readings of three cubes took 621 KB, v3's own answers (`--keep-cubes`) 0.24 to 0.32 MB a cube, and the state for going on 50 MB
  with 2,841 rays under way, 120 MB with 6,757.
- **In shares.** The same command with `--shares 2` cuts the heights into equal shares for runs side by side. `count` takes the folders of all runs
  at once.
- **On Kaggle.** `python kaggle/recount_build.py run.py --heights 7377 12549 --stride 176 --hours 8.8` writes one script that carries the package with
  it. Start it with two T4 cards and internet. Attach its output to the next run, and that one goes on from there. `--count` builds the last run,
  which needs no card.

Out, in `out/rays/`: `rays_m7.npz`, the crossings for step 3; `rays_sure.npz`, the stricter count, for a spiral fit; `rays_v3_plain.npz`, the count of
v3 alone, to compare with; `counted_*.npz`, what v3 says about every step; and `summary.json`.

### 3. Turns

`crossdate.number solve` puts the counted rays into the published fit, links them, gives every crossing its number, proves that no other numbers cost
less, and lays the turns. It needs no card. Every part writes one file into `out/number/`, and says in `log.txt` there how long it took, how large the
file is and how much memory was needed.

### 4. Export

`crossdate.export` carries the published mesh over to the numbered sheets. `out/windings/` then holds one folder per winding, a `windings.csv` with
the area and the new share of every winding, and a `README.md` that says how to open it in VC3D and in the spiral fit.

A sheet that was missing gives every turn outside of it a higher number. So ours are written from 64 to the last number that a ray has seen.

Outside of `HEIGHTS`, `out/windings/` holds the published points. For the comparisons there are two more folders, both cut to these heights and with
every point as it was: `out/ours/`, and `out/published/` with the published windings 64 to 129. The last line gives the area of both.

### 5. Measure

`crossdate.judge.beside` prepares what the judge asks for: it follows the marked sheets to places 8 and 16 voxels beside the marks. The tables show
16, and `--beside-distance 8` shows the others. It does so twice: in the scan alone (`scan`), and in the prediction m7, kept where the scan agrees
(`both`). Our sheets are counted with m7 too, so the places from the scan alone come first. Then come the tables, each with the area of both
unrollings above it:

| Table | On what | File |
|---|---|---|
| 1 | the marked lines that took part in no choice (`scripts/untouched_lines.py`: 52 of the 254 lines with marks), and places beside them | `out/judge_untouched_scan.json`, `out/judge_untouched_both.json` |
| 2 | all marked lines, and places beside them | `out/judge_all_scan.json`, `out/judge_all_both.json` |
| 3 | the half of the checked pieces that the test version was made without | `out/judge_pieces.json` |
| 4 | 645 papyrus fibres traced by hand: how often the number of a turn changes along them, by the published numbers and by ours | `out/judge_fibres.json` |
| 5 | the predicted ink that each surface catches, in the same cubes | `out/ink.json` |

On a laptop with one thread, the judge took 33 to 43 s for generation 19 on all 254 lines, with the mesh cut down to what lies within 64 voxels of the
marks (179,316 points). `crossdate.judge.beside` took 45 s for one line of 14 marks.

### 6. Pictures

`places` picks the places by its rule, `cut` draws the walls, `flat` the places laid flat, and `outer` the outer half as one strip. All of them go to
`out/pictures/`.

## The same steps without any download

```bash
pytest tests/test_whole_way.py
```

runs the counting, the numbering, the export and the judge one after the other on an invented scroll of thirteen turns, with one sheet left out on
purpose. It needs no card, no network and no scroll data. `pytest` runs all tests; they work on invented data too.

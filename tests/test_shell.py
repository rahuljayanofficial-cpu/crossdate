"""An invented scroll whose outer layers are partly gone: the count has to find the last sheet's number all round."""
import csv

import numpy as np

from crossdate.recount import shell

FIRST, PITCH, RAYS, HEIGHTS = 57, 17.0, 120, (0, 400, 800)


def last_number(angle):
    """The paper ends at sheet 100, but only at 88 beyond half a turn."""
    return np.where(np.asarray(angle) < 0.5, 100, 88)


def scroll(seed=0):
    """Rays with the true sheets, the faces a model shows and the places of an unrolling that has 7 turns for 8 sheets from sheet 70 on."""
    r, rays = np.random.default_rng(seed), []
    for z in HEIGHTS:
        for k in range(RAYS):
            a = k / RAYS
            number = np.arange(FIRST, last_number(a) + 1)
            pressed = (number > 75) & (number < 95) & (0.2 < a < 0.3)
            place = 1000 + np.cumsum(np.where(pressed, 9.0, PITCH) + r.normal(0, 1, len(number)))
            shown = ~(pressed & (r.random(len(number)) < 0.3))
            shown[0] = True
            turn = np.where(number <= 70, number, 70 + (number - 70) * 7 / 8)
            start, length = np.r_[place[shown] - 3, place[-1] + 60], np.r_[np.full(shown.sum(), 6.0), 200.0]    # a blob outside the paper
            rays.append(dict(z=z, angle=a, number=number, place=place, start=start, length=length, turn=turn))
    return rays


def pieces_on(ray):
    """Checked pieces: every sheet in parts of a sixth of a turn, a third of them missing; name = sheet and part."""
    part = int(ray["angle"] * 6)
    has = (ray["number"] * 7 + part * 3) % 3 > 0
    return ray["place"][has], ray["number"][has] * 10 + part


def test_gaps_are_learned():
    table = shell.gap_table([[0, 17, 34], [0, 34], [0, 3, 17]], [2, 2, 1])
    assert abs(table[5] - 1) < 0.2 and table[0] < 0.2
    assert shell.sheets_between([17, 34, 51], 0, 68) == 4 and shell.sheets_between([], 10, 12) == 0


def test_blobs_are_no_sheets():
    assert shell.last_face([10, 30, 90], [6, 6, 200]) == 33
    assert shell.last_face([10, 30, 90], [6, 6, 6], outline=50) == 33 and np.isnan(shell.last_face([], []))


def test_one_wrong_step_moves_nothing():
    a, b = np.array([0, 1, 2, 0, 1, 0] * 4), np.array([1, 2, 3, 2, 3, 3] * 4)
    n = (b - a).astype(float)
    n[1::6] = 3                                             # the step from 1 to 2 is read wrong on every ray
    x = shell.chain(np.r_[a, 8], np.r_[b, 9], np.r_[n, 1], np.full(25, 20.0), root=0, number=57)
    assert [round(x[i]) for i in range(4)] == [57, 58, 59, 60] and 9 not in x


def test_last_sheet_all_round(tmp_path):
    rays, steps, people = scroll(), [[] for _ in range(4)], [[] for _ in range(5)]
    for i, ray in enumerate(rays):
        faces = ray["start"] + ray["length"] / 2
        place, name = pieces_on(ray)
        place, name = np.r_[ray["place"][0], place[place > ray["place"][0] + 5]], np.r_[-1, name[place > ray["place"][0] + 5]]
        for j in range(len(place) - 1):
            for s, v in zip(steps, (name[j], name[j + 1], shell.sheets_between(faces, place[j], place[j + 1]), place[j + 1] - place[j])):
                s.append(v)
        if i % 5 == 0:                                      # people counted here, four sheets at a time
            for j in range(0, len(ray["number"]) - 4, 4):
                for s, v in zip(people, (ray["z"], ray["turn"][j:j + 5].mean(), 4, ray["turn"][j + 4] - ray["turn"][j], i)):
                    s.append(v)
    known = shell.chain(*steps, root=-1, number=FIRST)
    assert np.mean([abs(v - (p // 10)) < 0.6 for p, v in known.items() if p >= 0]) > 0.95
    turns, rows = shell.Correction(*people, draws=20), []
    for z in HEIGHTS:
        here = [r for r in rays if r["z"] == z]
        chained, by_band = [], []
        for ray in here:
            faces, end = ray["start"] + ray["length"] / 2, shell.last_face(ray["start"], ray["length"])
            place, name = pieces_on(ray)
            chained.append(known[int(name[-1])] + shell.sheets_between(faces, place[-1], end))
            by_band.append(turns.split(np.interp(end, ray["place"], ray["turn"])))
        cells = shell.by_cell([r["angle"] for r in here], [np.tile(chained, (21, 1)), turns.number(by_band, z)],
                              mesh=[35.0 if r["angle"] < 0.5 else np.nan for r in here], cells=12, least=5)
        assert len(cells) == 12
        for c in cells:
            truth = last_number(c["angle_from"])
            assert abs(c["last_sheet"] - truth) <= 1.5 and c["low"] <= truth + 1 and c["high"] >= truth - 1
            assert np.isnan(c["at_the_mesh"]) == (c["angle_from"] >= 0.5)
        rows += [dict(z=z, **c) for c in cells]
    shell.write(tmp_path / "shell.csv", rows)
    assert len(list(csv.reader(open(tmp_path / "shell.csv")))) == 37

"""Where the volumes and the published rays of a scroll lie. Another scroll: write a JSON file with the same entries; `v3_unseen` may be missing."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .volume import Volume

_P4 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4"
_PRED = f"{_P4}/representations/predictions"
SCROLLS = {
    "PHercParis4": {
        "scan": f"{_P4}/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2",                                    # 9.6 um
        "sheets": f"{_PRED}/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0",               # m7, 9.6 um
        "wave": f"{_PRED}/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c_cos.ome.zarr/3",      # 19.2 um
        "rays": f"{_P4}/representations/spiral/20260411134726-spiral-dataset-20261019084150/winding_inference",
        "voxel_um": 9.6,
        "first": 60,                                                                                                  # first turn to count again
        "v3_unseen": 12_700,    # heights from here up v3 was not taught on: two thirds of the 18,946 slices, 12,630, and 70 for the fit's flow
    },
}


@dataclass
class Sources:
    scan: Volume                                            # the scan at the network's resolution
    sheets: Volume                                          # surface prediction m7, 0 or more, on the same grid
    wave: Volume                                            # lasagna cosine on the grid of half the resolution


def describe(scroll: str) -> dict:
    """The entry of a scroll by name, or from a JSON file."""
    if scroll in SCROLLS:
        return dict(SCROLLS[scroll])
    if Path(scroll).suffix == ".json":
        return json.loads(Path(scroll).read_text("utf-8"))
    raise KeyError(f"{scroll} is neither one of {sorted(SCROLLS)} nor a JSON file")


def open_volumes(entry: dict) -> Sources:
    return Sources(Volume(entry["scan"], 2500), Volume(entry["sheets"], 700), Volume(entry["wave"], 6000))

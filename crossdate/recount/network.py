"""The team's winding surface model v3, one cube at a time.

The code comes from the team's repository (github.com/ScrollPrize/villa, MIT licence) at a fixed commit, the weights from their page
on Hugging Face; the weights are read as plain numbers (`weights_only`), never as a program.

    net = load("cuda:0")
    probability, position = net(cube)       # uint8 tensor [192, 192, 192] at 9.6 um in, two float32 tensors of the same size out

`probability` is that of a sheet's middle surface, `position` counts the wraps: whole numbers on the sheets, rising across them; sign
and offset are free from cube to cube.
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

SIDE = 192
COMMIT = "4aedfb25892acd8f2b662b6e6d50cc845df5335c"
WEIGHTS = "https://huggingface.co/scrollprize/winding_surface_model_v3/resolve/main/winding_surface_model_v3.pt"
_V = "vesuvius/neural_tracing/winding_models/"
_FILES = {f"vesuvius/src/{_V}{f}": _V + f for f in (
    "atlas_surface/model.py", "atlas_surface/infer_volume.py", "atlas_surface/tiled_stitch.py", "triton_kernels.py",
    "_robust_graph_solver.py", "atlas_winding/atlas_mini_h.py")} | {f"dinovol/dinovol_2/{f}": "dinovol_2/" + f for f in (
        "model/backbone.py", "model/dinov2_eva.py", "model/rope.py", "model/patch_encode_decode.py", "ops/channel_norm.py",
        "ops/point_embeddings.py", "training/checkpoint.py")}


class _Normalize:
    """The z-score of the team's compiled reader: mean and spread of the voxels above zero; zeros stay zero."""

    def __init__(self, kind, nonzero=False, masked=False, eps=1e-6):
        if kind != "zscore" or masked:
            raise ValueError(f"normalisation {kind} isn't built")
        self.nonzero, self.eps = nonzero, eps

    def batch(self, x):
        import torch
        x = x.float()
        out = torch.zeros_like(x)
        for i in range(len(x)):
            k = x[i] != 0 if self.nonzero else torch.ones_like(x[i], dtype=torch.bool)
            v = x[i][k]
            if v.numel():
                out[i] = torch.where(k, (x[i] - v.mean()) / v.std(unbiased=False).clamp_min(self.eps), torch.zeros_like(x[i]))
        return out


def _download(address: str, path: Path) -> Path:
    import requests
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with requests.get(address, stream=True, timeout=120) as r, open(part, "wb") as f:
            r.raise_for_status()
            for block in r.iter_content(1 << 22):
                f.write(block)
        os.replace(part, path)
    return path


def _team(root: Path):
    """The team's inference module, with small stand-ins for the parts that need their compiled packages."""
    for source, target in _FILES.items():
        _download(f"https://raw.githubusercontent.com/ScrollPrize/villa/{COMMIT}/{source}", root / target)
    for d, _, _ in os.walk(root):
        if Path(d) != root and not Path(d, "__init__.py").exists():
            Path(d, "__init__.py").touch()
    reader = types.ModuleType("vc_reader")
    reader.__path__ = []
    for name in ("transforms", "reader", "tifxyz"):
        m = types.ModuleType(f"vc_reader.{name}")
        setattr(reader, name, m)
        sys.modules[f"vc_reader.{name}"] = m
    reader.transforms.Normalize = _Normalize
    for name in ("MemoryCache", "ZarrWriter", "compress_bytes", "create_group", "decompress_bytes", "open_zarr"):
        setattr(reader.reader, name, None)
    sys.modules["vc_reader"] = reader
    sys.modules["triton"] = None
    sys.path.insert(0, str(root))
    from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume
    return infer_volume


def load(device: str = "cuda:0", weights=None, folder=None):
    """The model on one device, as a function. `weights`: a file that is already here; `folder`: where downloads go."""
    import numpy as np
    import torch
    folder = Path(folder or Path(tempfile.gettempdir(), "crossdate_v3"))
    team = _team(folder / "code")
    weights = weights or _download(WEIGHTS, folder / "winding_surface_model_v3.pt")
    m = np._core.multiarray
    kinds = [type(np.dtype(k)) for k in ("f8", "f4", "i8", "?")]
    makers = [(getattr(m, n), f"{p}.multiarray.{n}") for n in ("scalar", "_reconstruct") for p in ("numpy.core", "numpy._core")]
    torch.serialization.add_safe_globals([np.dtype, np.ndarray, *kinds, *makers])
    plain = torch.load
    torch.load = lambda *a, **k: plain(*a, **{**k, "weights_only": True, "mmap": True})
    try:
        model, _ = team.load_atlas_checkpoint(str(weights), torch.device(device))
    finally:
        torch.load = plain
    card = device.startswith("cuda")

    @torch.inference_mode()
    def net(cube):
        for half in ((True, False) if card else (False,)):                                      # half precision can overflow: then once more in full
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                o = model(cube[None, None])
            p = o["band"].float().sigmoid()
            w = o["phi_192"] if "phi_192" in o else team.align_phase_circular_3d(team.trilinear_upsample_3d(o["phi_96"].float(), (SIDE,) * 3), p)[0]
            w = w.float()
            if bool(torch.isfinite(p).all() & torch.isfinite(w).all()):
                return p[0, 0], w[0, 0]
        raise ArithmeticError("the network's answer isn't finite")

    net.device = device
    return net

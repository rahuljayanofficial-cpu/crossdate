"""The graph's prices."""
import numpy as np


def bends(step, way, full, more, less):
    ""
    full, more = np.asarray(full, np.float32), np.clip(more, -full, full); less = np.clip(less, np.maximum(-more, -full), full); up_, down_ = np.maximum(more, 0), np.maximum(less, 0); W, D, U, L = [], [], [], []
    for shift, rise, fall in ((0, np.where(less < 0, more + less, up_), np.where(more < 0, more + less, down_)), (1, full - up_, np.maximum(-more, 0)), (-1, np.maximum(-less, 0), full - down_)):
        k = np.arange(len(step)) if shift == 0 else np.flatnonzero(rise + fall > 1e-4); W.append(k); D.append(step[k] + shift * way[k]); U.append(np.where(way > 0, rise, fall)[k]); L.append(np.where(way > 0, fall, rise)[k])
    return np.concatenate(W), np.concatenate(D).astype(np.int8), np.concatenate(U).astype(np.float32), np.concatenate(L).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0); n = 20000; full = rng.uniform(.3, 6, n).astype(np.float32); more = rng.uniform(-1.2, 1.2, n) * full; less = rng.uniform(-1.2, 1.2, n) * full; way = rng.choice([-1, 1], n).astype(np.int8); step = (way + rng.integers(-1, 2, n)).astype(np.int8); k, d, up, down = bends(step, way, full, more, less); m = np.clip(more, -full, full); l = np.clip(less, np.maximum(-m, -full), full); worst = 0
    def price(e): return np.where(e > 0, m + full * (e - 1), np.where(e < 0, l + full * (-e - 1), 0.))
    base = None
    for e in range(-5, 6):
        r = step[k] + e * way[k] - d; c = np.bincount(k, up * np.maximum(r, 0) + down * np.maximum(-r, 0), n); base = c - price(e) if base is None else base; worst = max(worst, float(np.abs(c - price(e) - base).max()))
    print("largest difference from the definition", worst, "| edges per step", round(len(k) / n, 2), "| constant part is the price of staying", bool(np.allclose(base, np.maximum(0, np.maximum(-m, -l)), atol=1e-4))); assert worst < 1e-4 and (up >= 0).all() and (down >= 0).all()

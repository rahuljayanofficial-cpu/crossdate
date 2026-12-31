# From nothing to an unrolled surface

Every step of the unroll command on a clean Linux machine (tried on Ubuntu 24.04) with an NVIDIA card of 16 GB or more. It takes about 27 GB of
disk: 10 GB for villa and its environment, 11.1 GB for the automatic fibres and 2.7 GB for their directions, the rest for normals, cache and results.

Crossdate starts villa's fit with the Python it runs in itself. So it goes **into villa's environment**, which has Python 3.14.

**1. What villa's build needs** (from [villa's README](https://github.com/ScrollPrize/villa/blob/39441cad8/spiral-fitting/README.md#creating-the-spiral-python-environment)):

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build pkg-config git curl \
  libboost-dev libconcurrentqueue-dev nlohmann-json3-dev libsqlite3-dev \
  libssl-dev libcurl4-openssl-dev zlib1g-dev libblosc-dev libblosc2-dev \
  liblz4-dev libzstd-dev libopencv-dev libtiff-dev libpng-dev libjpeg-dev \
  python3-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

**2. villa at the commit that the results were made with, its environment, and Crossdate in it.** Run this in the folder that holds this repository as
`crossdate/`:

```bash
git clone --filter=blob:none https://github.com/ScrollPrize/villa
git -C villa checkout 39441cad8
(cd villa/spiral-fitting && uv sync)
uv pip install --python villa/spiral-fitting/.venv/bin/python ./crossdate
source villa/spiral-fitting/.venv/bin/activate
```

**3. The scan's data for the heights of the ready file,** from the open bucket ([what and whose](DATA.md)), with villa's input file and store:

```bash
python -m crossdate.unroll.fetch --z 15360 16360 --out scroll1
```

**4. One of the ready inputs of the release, and the fit:**

```bash
curl -fL --remote-name-all https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/fit_input_15360-16360.npz https://github.com/rahuljayanofficial-cpu/crossdate/releases/download/v1.0/SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
python -m crossdate.unroll --ready fit_input_15360-16360.npz --fast \
    --villa villa/spiral-fitting --inputs scroll1/spiral-inputs.json --axis scroll1/umbilicus.json \
    --object-store scroll1/p4.vcobj --object-store-author you --cache cache \
    --fibres scroll1/fibers.afv --hidden scroll1/eval_fibers/ --out out/
```

`--steps 100` makes a try of a few minutes: it shows that everything is in place, not a result. Leave out `--fast` for the course of the README's table.

**What comes out:** the unrolled surfaces in `out/fit/*/meshes/fitted/`, one tifxyz folder per winding (`w010` to `w179`), beside
`checkpoint_fitted.ckpt` and villa's own `satisfaction_metrics_fitted.json`. The windings have the fit's own numbers: Crossdate's turn plus the `constant`
that the command prints at its start, 22 at these heights. Crossdate's sheets end at turn 146; outside of it the fit has only the automatic fibres.
`--prepare-only` stops after the input.

**How long it takes:** The command itself made start 2 at all seven heights, without `--fast`: two on a 16 GB NVIDIA T4, about 1 h 45 min each, five on an NVIDIA L4, about 1 h 15 min each. With `--fast` it was run at two heights, about 50 minutes each on the T4: 72.9 at 8,000-9,000 and 66.0 at 15,360-16,360 (measured before: 71.9 and 66.8).

**Another height, outer turns only:** fetch the scan's data with that height in `--z`, download `sheets.zip` and `crossings.npz` in the same way, and give
`--sheets sheets.zip --crossings crossings.npz --z 9000 10000` in place of `--ready`. The sheets and crossings cover z 7,400 to 17,600.

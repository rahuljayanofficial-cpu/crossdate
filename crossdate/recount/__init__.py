"""Count the sheets along winding rays again, with two surface models, and keep the counts that both confirm.

A winding ray is a straight line across the sheets of a scroll that says how many turns lie between two places. The spiral
fit takes hundreds of thousands of them. This package reads the team's winding surface model v3 and two published predictions
(surface model m7 and the lasagna cosine) along the same rays and writes ray files that the spiral fit can load:

- `rays_sure.npz`: pieces of rays on which the models agree step by step (rule: `count.py`),
- `rays_v3_plain.npz`: v3's own count along every ray, nothing asked of the others.

    python -m crossdate.recount read  --heights 15000 16100 --out run1 --hours 8.5      # graphics card; stops in time
    python -m crossdate.recount read  --heights 15000 16100 --out run2 --go-on run1     # goes on where run1 stopped
    python -m crossdate.recount count run1 run2 --out counted                           # no card needed
    python -m crossdate.recount check counted/rays_sure.npz
    python -m crossdate.recount agree counted/rays_sure.npz                             # do neighbouring rays count the same?

Modules: `volume` (boxes out of a zarr), `rays` (ray files and the team's published rays), `seeds` (places for new rays),
`network` (v3), `sweep` (reading along rays, layer by layer), `kept` (v3's own answers as a volume), `count` (the rule), `collect`
(ray files and the comparison), `agree` (contradictions between neighbouring rays).
"""

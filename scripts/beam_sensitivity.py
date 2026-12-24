#!/usr/bin/env python3
"""
scripts/beam_sensitivity.py — Check sensitivity of fitted gravitational spectral
slopes beta [E_g(k) ~ k^beta] to the lower scale bound (beam floor).

Usage:
    python scripts/beam_sensitivity.py [session_dir]
"""
import json
import os
import sys
import numpy as np
from scipy.stats import linregress

PC_TO_CM = 3.085677581e18
LN10 = np.log(10.0)
FIT_RANGE = (-2.0, -0.7)  # baseline nominal fit range in log10(k_pixel)

REGIONS = [
    ("Perseus Cirrus", "Cirrous"),
    ("IC 348", "IC348"),
    ("L1455", "L1455"),
    ("B1", "B1"),
    ("NGC 1333", "NGC1333"),
    ("L1448", "L1448"),
]


def main(session="perseus_3d"):
    floors = [0.055, 0.08, 0.10]
    header = f"{'Region':16s} | " + " | ".join(f"r >= {f:.3f} pc" for f in floors)
    print(header)
    print("-" * len(header))

    for label, name in REGIONS:
        npz = os.path.join(session, f"{name}_analysis.npz")
        if not os.path.exists(npz):
            print(f"{label:16s} | missing {npz}")
            continue

        with np.load(npz, allow_pickle=True) as f:
            meta = json.loads(f["_metadata"].item())
            log_k = f["log_k"]
            spec = f["spectrum"]
            dx = meta["dx"]
            ru = meta["rho_unit"]
            G = meta["G"]
            md = meta["_mass_dim"]
            ims = meta.get("_img_sum", 1.0)

        k_pc = (10.0 ** log_k / dx) * PC_TO_CM
        r_pc = 1.0 / k_pc
        Phi = G * ru * (dx ** (md - 1)) * spec / max(ims, 1e-30)
        E_cgs = (Phi / (2.0 * LN10)) / (10.0 ** log_k / dx)

        cols = []
        for rmin in floors:
            if rmin == 0.055:
                mask = (log_k >= FIT_RANGE[0]) & (log_k <= FIT_RANGE[1]) & (E_cgs > 0)
            else:
                mask = (log_k >= FIT_RANGE[0]) & (r_pc >= rmin) & (E_cgs > 0)
            res = linregress(np.log10(k_pc[mask]), np.log10(E_cgs[mask]))
            cols.append(f"{res.slope:+.2f} +/- {res.stderr:.2f}")
        print(f"{label:16s} | " + " | ".join(f"{c:13s}" for c in cols))


if __name__ == "__main__":
    sess = sys.argv[1] if len(sys.argv) > 1 else "perseus_3d"
    main(sess)

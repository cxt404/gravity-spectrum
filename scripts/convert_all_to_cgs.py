#!/usr/bin/env python3
"""
scripts/convert_all_to_cgs.py
Convert all raw data → CGS and save to converted_data/

  2D τ maps  →  Σ [g/cm²]   →  converted_data/2d/<name>_cgs.fits
  3D raw cubes →  calibrate  →  converted_data/3d/<name>_cgs.fits  [ρ g/cm³]
"""

import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits
from src.utils.math_helpers import clean_data

# ═══════════════════════════════════════════════════════════════════
IMAGE_DIR     = "./image"
CROPS_DIR     = "./image/origin_croped"
OUT_DIR       = "./converted_data"
REGIONS       = ["B1", "Cirrous", "IC348", "L1448", "L1455", "NGC1333"]

TAU_TO_SIGMA  = 198.5              # Σ [g/cm²] = τ × 198.5
PC_TO_CM      = 3.085677581e18
DX_PC         = 0.0109
DX            = DX_PC * PC_TO_CM   # cm/pixel, also dz for 3D
MSUN          = 1.98847e33
# ═══════════════════════════════════════════════════════════════════

for d in ["2d", "3d"]:
    os.makedirs(f"{OUT_DIR}/{d}", exist_ok=True)

for d in ["slab"]:
    os.makedirs(f"{OUT_DIR}/{d}", exist_ok=True)


def _all_converted_outputs_exist():
    expected = []
    for name in REGIONS:
        expected.extend([
            os.path.join(OUT_DIR, "2d", f"{name}_cgs.fits"),
            os.path.join(OUT_DIR, "3d", f"{name}_cgs.fits"),
            os.path.join(OUT_DIR, "slab", f"{name}_cgs.fits"),
        ])
    return all(os.path.exists(path) for path in expected)


USE_CACHED_CONVERSION = (
    os.environ.get("FORCE_CONVERT") != "1"
    and _all_converted_outputs_exist()
)

if USE_CACHED_CONVERSION:
    print(f"\nUsing cached CGS cubes in {OUT_DIR}/")
    print("Set FORCE_CONVERT=1 to rebuild them from raw FITS.")
else:

    # ── 2D τ → Σ [g/cm²] ─────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  2D τ → CGS column density")
    print(f"{'='*60}")
    print(f"{'Region':12s} {'τ range':>24s} {'Σ range [g/cm²]':>28s} {'M [M☉]':>12s}")

    for name in REGIONS:
        fp = os.path.join(CROPS_DIR, f"origin_{name}.fits")
        raw = fits.getdata(fp)
        img = raw[0] if raw.ndim == 3 else raw
        sigma = img * TAU_TO_SIGMA
        mass = np.sum(sigma) * DX**2 / MSUN
        print(f"{name:12s} [{img.min():.4e}, {img.max():.4e}]  "
              f"→ [{sigma.min():.4e}, {sigma.max():.4e}]  {mass:12.2f}")
        fits.writeto(f"{OUT_DIR}/2d/{name}_cgs.fits", sigma.astype(np.float32), overwrite=True)

    # ── 3D raw → calibrated ρ [g/cm³] ────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  3D raw → calibrated volume density")
    print(f"{'='*60}")
    print(f"{'Region':12s} {'factor':>14s} {'ρ range [g/cm³]':>28s} {'M [M☉]':>12s}")

    for name in REGIONS:
        fp2 = os.path.join(OUT_DIR, "2d", f"{name}_cgs.fits")
        sigma = clean_data(fits.getdata(fp2))

        fp3 = os.path.join(IMAGE_DIR, f"origin_{name}_3d.fits")
        d3 = clean_data(fits.getdata(fp3))

        proj3 = d3.sum(axis=0)
        mask = (proj3 > 0) & (sigma > 0)
        factor = np.median(sigma[mask] / proj3[mask])
        d3_cal = d3 * factor / DX            # → true ρ [g/cm³]
        mass = np.sum(d3_cal) * DX**3 / MSUN

        print(f"{name:12s} {factor:14.4e} [{d3_cal.min():.4e}, {d3_cal.max():.4e}]  {mass:12.2f}")
        fits.writeto(f"{OUT_DIR}/3d/{name}_cgs.fits", d3_cal.astype(np.float32), overwrite=True)

    # ── 3D slab ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  3D slab (from 2D CGS)")
    print(f"{'='*60}")

    for name in REGIONS:
        sigma = clean_data(fits.getdata(f"{OUT_DIR}/2d/{name}_cgs.fits"))
        from scripts.convert_2d_to_fake_3d import convert_2d_to_slab
        slab = convert_2d_to_slab(sigma, min(sigma.shape), DX_PC)
        mass = np.sum(slab) * DX**3 / MSUN
        fits.writeto(f"{OUT_DIR}/slab/{name}_cgs.fits", slab.astype(np.float32), overwrite=True)
        print(f"  {name:12s} {sigma.shape} → {slab.shape}  {mass:12.2f} M_sun")

# ── Mass verification ─────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  Mass conservation check")
print(f"{'='*60}")
print(f"{'Region':12s} {'M_2D':>14s} {'M_3D':>14s} {'diff%':>8s}")
for name in REGIONS:
    s = clean_data(fits.getdata(f"{OUT_DIR}/2d/{name}_cgs.fits"))
    r = clean_data(fits.getdata(f"{OUT_DIR}/3d/{name}_cgs.fits"))
    m2 = np.sum(s) * DX**2 / MSUN
    m3 = np.sum(r) * DX**3 / MSUN
    d = (m3 - m2) / m2 * 100
    print(f"{name:12s} {m2:14.2f} {m3:14.2f} {d:7.2f}%")

print(f"\n  → {OUT_DIR}/2d/  and  {OUT_DIR}/3d/")
print("  Done.")

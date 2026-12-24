#!/usr/bin/env python3
"""
convert_2d_to_fake_3d.py — slab-model test
Given a 2D CGS column density map, embed it in a 3D cube
as true volume density ρ [g/cm³] = Σ / (n_layers × dx).
"""

import os, numpy as np
from astropy.io import fits
from src.utils.math_helpers import clean_data

PC_TO_CM = 3.085677581e18

def convert_2d_to_slab(sigma_2d, thickness=None, dx_pc=0.013):
    """
    Embed 2D column density Σ [g/cm²] into a 3D cube as volume density ρ [g/cm³].

    Places sigma as a single z-slice at the cube center.
    Mass conserved: Σ(rho)·dx³ = Σ(sigma)·dx².
    """
    ny, nx = sigma_2d.shape
    dx = dx_pc * PC_TO_CM
    max_dim = max(ny, nx)
    cube = np.zeros((max_dim, max_dim, max_dim), dtype=np.float64)
    zc = max_dim // 2
    y0 = (max_dim - ny) // 2
    x0 = (max_dim - nx) // 2
    cube[zc, y0:y0 + ny, x0:x0 + nx] = sigma_2d / dx
    return cube


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="2D → 3D slab converter")
    p.add_argument("input", help="Input 2D FITS (CGS column density)")
    p.add_argument("output", help="Output 3D FITS (volume density)")
    p.add_argument("--thickness", type=int, default=None)
    p.add_argument("--dx", type=float, default=0.013, help="dx in pc")
    args = p.parse_args()

    sigma = clean_data(fits.getdata(args.input))
    if sigma.ndim == 3: sigma = sigma[0]
    cube = convert_2d_to_slab(sigma, args.thickness, args.dx)
    fits.writeto(args.output, cube.astype(np.float32), overwrite=True)
    print(f"  {sigma.shape} → {cube.shape}  ρ={cube[cube>0].mean():.4e} g/cm³")

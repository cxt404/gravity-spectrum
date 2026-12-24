"""
energy_matrix_grid.py — Compare the six regions' density-energy matrices
(rho-Phi matrix with Pearson correlation) in one figure, 2 rows x 3 cols.

Usage:
    python plot_image/energy_matrix_grid.py [session_dir]

e.g.  python plot_image/energy_matrix_grid.py perseus_2d
      python plot_image/energy_matrix_grid.py perseus_3d

The matrix is recomputed from the cached phi maps with the same algorithm as
the analyzer (compute_density_energy_matrix), so it matches the dashboard.
"""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from astropy.io import fits

# project root on path so we can reuse the analyzer helpers
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.compute.analyzer import MultiscaleGravitationalEnergy, weighted_pearson_matrix

plt.rcParams.update({
    "figure.constrained_layout.use": True,
    "font.size": 9,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
})

REGIONS = ["B1", "Cirrous", "IC348", "L1448", "L1455", "NGC1333"]
CMAP = "viridis"
PC_TO_CM = 3.085677581e18   # cm per pc
DISPLAY = {"Cirrous": "Cirrus"}


def find_data_file(session, name):
    for suffix in ("_sigma_cgs.fits", "_rho_cgs.fits"):
        p = os.path.join(session, "data", f"{name}{suffix}")
        if os.path.exists(p):
            return p
    return None


def build_matrix_and_pearson(session, name):
    """Reconstruct density-energy matrix + weighted Pearson from cache."""
    npz = os.path.join(session, f"{name}_analysis.npz")
    if not os.path.exists(npz):
        print(f"    Missing npz: {npz}")
        return None, None, None, None

    with np.load(npz, allow_pickle=True) as f:
        meta = json.loads(f["_metadata"].item())
        dx, ru, G, md, mode = (meta["dx"], meta["rho_unit"], meta["G"],
                               meta["_mass_dim"], meta["mode"])

    dfile = find_data_file(session, name)
    if dfile is None:
        print(f"    No density file for {name}")
        return None, None, None, None
    rho = fits.getdata(dfile)
    if rho.ndim == 4:
        rho = rho[0]

    ana = MultiscaleGravitationalEnergy(rho, name=name, cache_dir=session,
                                        dx=dx, rho_unit=ru, G=G, mode=mode)
    matrix, rho_labels, phi_idx = ana.compute_density_energy_matrix(rho)
    pearson = weighted_pearson_matrix(matrix)
    scales = ana.scales
    # compute_density_energy_matrix returns SUM(rho*phi) per cell, which lacks both
    # the geometric volume element and the 1/2 self-energy factor, so 0.5*dx**ndim
    # turns it into the true
    # energy in erg (dx^2 per pixel in 2D, dx^3 per voxel in 3D).  The constant
    # factor does not affect the Pearson r.
    matrix = 0.5 * matrix * dx ** md   # 1/2: each pair must not be counted twice
    return matrix, rho_labels, phi_idx, pearson, scales, md, dx


def main(session="perseus_2d"):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    axes = axes.ravel()

    vmin = vmax = None
    mats = []
    for name in REGIONS:
        res = build_matrix_and_pearson(session, name)
        if res is None or res[0] is None:
            continue
        matrix, rho_labels, phi_idx, pearson, scales, md, dx = res
        z = np.log10(np.maximum(matrix, 1e-30))
        mats.append((name, matrix, rho_labels, pearson, z, md, phi_idx, scales, dx))
        if vmin is None:
            vmin, vmax = np.nanmin(z), np.nanmax(z)
        else:
            vmin = min(vmin, np.nanmin(z))
            vmax = max(vmax, np.nanmax(z))

    # order panels from weakest to strongest density-scale correlation
    mats.sort(key=lambda m: m[3], reverse=True)   # r closest to 0 -> most negative

    # density unit: surface density g/cm^2 (2D) vs volume density g/cm^3 (3D)
    md0 = mats[0][5] if mats else 2
    dens_unit = r"g/cm$^3$" if md0 == 3 else r"g/cm$^2$"
    dens_name = "volume density" if md0 == 3 else "column density"

    im = None
    for ax, (name, matrix, rho_labels, pearson, z, md, phi_idx, scales, dx) in zip(axes, mats):
        # real coordinates: x = log10(shell outer radius [pc]), y = log10(density)
        logr_sh = np.log10(scales * dx / PC_TO_CM)
        rstep = (logr_sh[-1] - logr_sh[0]) / max(len(logr_sh) - 1, 1)
        logr = np.log10(rho_labels)
        ystep = (logr[-1] - logr[0]) / max(len(logr) - 1, 1)
        extent = [logr_sh[0] - rstep / 2, logr_sh[-1] + rstep / 2,
                  logr[0] - ystep / 2, logr[-1] + ystep / 2]
        im = ax.imshow(z, origin="lower", cmap=CMAP, aspect="auto",
                       extent=extent, vmin=vmin, vmax=vmax)
        ax.set_title(f"{DISPLAY.get(name, name)}  (r = {pearson:.3f})", fontweight="bold")
        ax.set_xlabel(r"$\log_{10} R$  [pc]")
        ax.set_ylabel(rf"$\log_{{10}}$(density) [{dens_unit}]")
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)

    # hide empty panels
    for ax in axes[len(mats):]:
        ax.axis("off")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
        cbar.set_label(r"$\log_{10}$(Binding energy in cell)  [erg]")

    fig.suptitle(r"Density--Energy Matrix  ($\frac{1}{2}\,\rho\,|\phi_s|\,dV$)")

    out_dir = os.path.join(session, "plots")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "energy_matrix_grid.pdf")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  → {out}")
    plt.close(fig)


if __name__ == "__main__":
    sess = sys.argv[1] if len(sys.argv) > 1 else "perseus_2d"
    main(sess)

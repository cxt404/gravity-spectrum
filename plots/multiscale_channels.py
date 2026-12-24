"""
multiscale_channels.py — Faithful matplotlib reproduction of the
"Multi-Scale Analysis" channel figure in dashboard.html (reset.sh).

Layout mirrors the Plotly original (grid_plots.plot_multiscale_comparison):
  - top row:    Potential Phi,   linear stretch,   Magma
  - bottom row: Energy rho*Phi,  log stretch  sign*log10(1+|x|), Magma
  - columns:    selected scales; titles "R = <val>" only on the top row
  - one labeled colorbar per row on the right (title = row name)
  - square pixels, no axis coordinates, white background

Usage:
    python plot_image/multiscale_channels.py [session_dir]
"""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10})

REGIONS = ["B1", "Cirrous", "IC348", "L1448", "L1455", "NGC1333"]
DISPLAY = {"Cirrous": "Cirrus"}
SEL_INDICES = [1, 3, 5, 7]   # same as dashboard (ana.plot_grid)
ROW_NAMES = [r"Potential $|\phi_s|$", r"Energy $\frac{1}{2}\,\rho\,|\phi_s|$"]
PC_TO_CM = 3.085677581e18
CMAP = "magma"


def load_meta(npz):
    with np.load(npz, allow_pickle=True) as f:
        meta = json.loads(f["_metadata"].item())
        scales = f["scales"]
        dx = meta.get("dx", 1.0)
        md = meta.get("_mass_dim", 2)
    return scales, dx, md


def read_map(path, md):
    a = np.load(path)
    if md == 3 and a.ndim == 3:
        a = a[a.shape[0] // 2, :, :]
    return a


def display_array(data, use_log):
    """Same transform as grid_plots._display_array."""
    arr = np.asarray(data, dtype=float)
    if not use_log:
        return arr
    return np.sign(arr) * np.log10(1.0 + np.abs(arr))


def robust_limits(arrays):
    """Same as grid_plots._robust_limits (positive values preferred)."""
    vals = np.concatenate([np.asarray(m).ravel() for m in arrays])
    vals = vals[np.isfinite(vals)]
    positive = vals[vals > 0]
    sample = positive if positive.size else vals
    if sample.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(sample, [1, 99])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = float(np.nanmin(sample)), float(np.nanmax(sample))
    if vmin == vmax:
        vmax = vmin + 1.0
    return float(vmin), float(vmax)


def plot_region(session, name, out_path=None):
    cache_dir = os.path.join(session, name)
    npz = os.path.join(session, f"{name}_analysis.npz")
    if not os.path.exists(npz) or not os.path.isdir(cache_dir):
        print(f"    skip {name} (missing cache)")
        return

    scales, dx, md = load_meta(npz)
    phi_files = sorted(f for f in os.listdir(cache_dir)
                       if f.startswith("phi_") and f.endswith(".npy"))
    ene_files = sorted(f for f in os.listdir(cache_dir)
                       if f.startswith("energy_") and f.endswith(".npy"))
    if not phi_files:
        print(f"    skip {name} (no phi files)")
        return

    sel = [i for i in SEL_INDICES if i < len(phi_files)]
    if not sel:
        sel = list(range(min(len(phi_files), 4)))
    sel = sorted(set(sel))
    ncol = len(sel)

    R_pc = [scales[i] * dx / PC_TO_CM for i in sel]  # pc

    phi_maps = [read_map(os.path.join(cache_dir, phi_files[i]), md) for i in sel]
    # The stored energy maps are rho*phi*dV in erg (energy per resolution
    # element).  Dividing by the cell volume dx**md gives the CGS binding-energy
    # density: rho*phi in erg/cm^3 (3D) or Sigma*phi in erg/cm^2 (2D).
    ene_maps = ([0.5 * read_map(os.path.join(cache_dir, ene_files[i]), md) / dx ** md
                 for i in sel]
                if len(ene_files) == len(phi_files) else [None] * ncol)

    rows = [(phi_maps, False), (ene_maps, True)]

    # square pixels -> panel height/width = max map aspect per row (Plotly-style)
    row_aspects = []
    for maps, _ in rows:
        ok = [m for m in maps if m is not None]
        row_aspects.append(max((m.shape[0] / m.shape[1] for m in ok), default=1.0))

    e_unit = r"erg cm$^{-3}$" if md == 3 else r"erg cm$^{-2}$"
    row_units = [r"[cm$^2$ s$^{-2}$]", f"[{e_unit}]"]
    if md == 2:                      # 2D: the density entering phi is Sigma
        row_names = [ROW_NAMES[0], r"Energy $\frac{1}{2}\,\Sigma\,|\phi_s|$"]
    else:
        row_names = list(ROW_NAMES)

    # columns: row-label | ncol map panels (equal width) | colorbar
    fig = plt.figure(figsize=(ncol * 2.6 + 2.0, (row_aspects[0] + row_aspects[1]) * 2.6 + 1.4))
    gs = GridSpec(2, ncol + 2, figure=fig,
                  width_ratios=[0.16] + [1.0] * ncol + [0.06],
                  height_ratios=row_aspects,
                  left=0.10, right=0.92, top=0.93, bottom=0.07,
                  wspace=0.06, hspace=0.35)

    for r, (maps, use_log) in enumerate(rows):
        shown = [display_array(m, use_log) if m is not None else None for m in maps]
        vmin, vmax = robust_limits([m for m in shown if m is not None])

        # left rotated row label (name + unit); units NOT repeated on colorbar
        lax = fig.add_subplot(gs[r, 0])
        lax.axis("off")
        lax.text(0.5, 0.5, f"{row_names[r]}\n{row_units[r]}",
                 ha="center", va="center", rotation=90, fontsize=11)

        im = None
        for c in range(ncol):
            ax = fig.add_subplot(gs[r, c + 1])
            if shown[c] is None:
                ax.axis("off")
                continue
            im = ax.imshow(shown[c], origin="upper", cmap=CMAP,
                           vmin=vmin, vmax=vmax, aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:                     # scale titles only on top row
                ax.set_title(f"R = {R_pc[c]:.3f} pc", fontsize=10)

        # colorbar in its own reserved column -> map panels keep equal size
        if im is not None:
            cax = fig.add_subplot(gs[r, ncol + 1])
            fig.colorbar(im, cax=cax)
            cax.tick_params(labelsize=8)

    fig.suptitle(f"{DISPLAY.get(name, name)} — Multi-Scale Analysis", fontsize=13, fontweight="bold")
    if out_path:
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {out_path}")


def main(session="perseus_2d"):
    out_dir = os.path.join(session, "plots")
    os.makedirs(out_dir, exist_ok=True)
    for name in REGIONS:
        plot_region(session, name,
                    os.path.join(out_dir, f"{name}_multiscale_channels.pdf"))


if __name__ == "__main__":
    sess = sys.argv[1] if len(sys.argv) > 1 else "perseus_2d"
    main(sess)

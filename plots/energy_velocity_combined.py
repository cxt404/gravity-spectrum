"""
energy_velocity_combined.py — three-panel publication figure:

    (a) Perseus map with the six analyzed subregions   (left, full height)
    (b) gravitational spectral energy density E(k)     (right, upper)
    (c) virial-equivalent velocity v_vir vs scale       (right, lower)

Panels (b) and (c) share the region colours of the boxes in panel (a), so the
three panels cross-reference each other without a repeated legend.

The figure is designed wide enough that, once reduced to \\textwidth (~7 in),
the axis labels stay above ~7 pt; the fonts here are set about 1.6x larger
than the standalone single-panel figures.

Usage:
    python plot_image/energy_velocity_combined.py [session_dir]
Output:
    <session>/plots/spectra_velocity_combined.pdf
"""
import os
import sys

import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from perseus_combined import (FITS_FILE, draw_perseus_map, draw_energy)  # noqa: E402
from velocity_dispersion import draw_velocity  # noqa: E402

plt.rcParams.update({
    "figure.constrained_layout.use": True,
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "figure.titleweight": "bold",
})

FIG_W, FIG_H = 12.0, 7.8        # inches; the figure is printed at \textwidth
SCALE = 7.0 / FIG_W             # ~0.64 reduction at print time
MAP_W_RATIO = 1.00              # left column width relative to right column
RIGHT_W_RATIO = 1.02


def _bump_legend(ax, fontsize=10, ncol=1):
    leg = ax.get_legend()
    if leg is None:
        return
    for t in leg.get_texts():
        t.set_fontsize(fontsize)
    if ncol != 1:
        leg.set_ncol(ncol)


def main(session="perseus_3d"):
    hdu = fits.open(FITS_FILE)[0]
    wcs = WCS(hdu.header)

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    gs = fig.add_gridspec(2, 2,
                          width_ratios=[MAP_W_RATIO, RIGHT_W_RATIO],
                          height_ratios=[1.0, 1.0],
                          hspace=0.06, wspace=0.06)

    ax1 = fig.add_subplot(gs[:, 0], projection=wcs)      # left, full height
    ax2 = fig.add_subplot(gs[0, 1])                      # right, upper
    ax3 = fig.add_subplot(gs[1, 1])                      # right, lower

    draw_perseus_map(ax1)
    ax1.set_title("(a) Perseus subregions")

    draw_energy(ax2, session, legend_loc="lower left", show_title=False)
    ax2.set_title(r"(b) Spectral energy density")

    draw_velocity(ax3, session, legend_loc="lower right", show_title=False)
    ax3.set_title(r"(c) Velocity dispersion under the virial assumption")

    for ax in (ax2, ax3):
        ax.tick_params(labelsize=11)
    _bump_legend(ax2, fontsize=10)
    _bump_legend(ax3, fontsize=10)

    # the map legend carries the shared colour key, so give it the same weight
    ax1.tick_params(labelsize=11)
    _bump_legend(ax1, fontsize=10)
    leg1 = ax1.get_legend()
    if leg1 is not None:
        leg1.get_frame().set_alpha(0.9)

    out_dir = os.path.join(session, "plots")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "spectra_velocity_combined.pdf")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  → {out}")
    plt.close(fig)


if __name__ == "__main__":
    sess = sys.argv[1] if len(sys.argv) > 1 else "perseus_3d"
    main(sess)

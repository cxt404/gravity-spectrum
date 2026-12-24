"""
fig1_schematic.py — Pairwise schematic for Fig. 1 (two overlapping shells).

Points are resampled (density-proportional) from the observed L1455
column-density map.  Two reference elements (cores) i and k are chosen; for
each of them every other element whose separation falls in the shell
[r1, r2] is counted.  The two translucent annuli overlap, so elements inside
BOTH shells are shown highlighted: they feel the gravitational influence of
two cores and carry a stronger potential.

Equation rendered inside the panel (pairwise energy of one shell).

Theme: "there are all these pairs at separations within [r1, r2] -- and where
two shells overlap the potential is strongest".

Usage:  python plots/fig1_schematic.py
Output: perseus_3d/plots/fig_pairs.pdf
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Annulus
from astropy.io import fits

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DX_PC = 0.0109           # pc/pixel of the converted map
NPTS = 130               # resampled points
RNG = np.random.default_rng(42)

sigma = fits.getdata(os.path.join(ROOT, "converted_data", "2d", "L1455_cgs.fits"))
sigma = np.nan_to_num(sigma, nan=0.0)
ny, nx = sigma.shape

# --- density-proportional resampling of the observed cloud --------------
flat = sigma.ravel().astype(float)
pos = flat > np.percentile(flat[flat > 0], 40)
w = flat[pos]
w = w / w.sum()
idx = RNG.choice(pos.sum(), size=NPTS, replace=True, p=w)
yy, xx = np.unravel_index(np.where(pos)[0][idx], sigma.shape)
xx = xx + RNG.uniform(-0.4, 0.4, NPTS)
yy = yy + RNG.uniform(-0.4, 0.4, NPTS)
x = xx * DX_PC
y = yy * DX_PC

dens = np.array([sigma[int(round(y[j] / DX_PC)), int(round(x[j] / DX_PC))]
                 for j in range(NPTS)])

# core i = densest sampled point
ip = int(np.argmax(dens))
xi, yi = x[ip], y[ip]

d = np.hypot(x - xi, y - yi)
r1, r2 = np.percentile(d, 15), np.percentile(d, 45)

# core k = another dense point far enough that its shell overlaps i's
di = np.hypot(x - xi, y - yi)
cand = np.where((di > 1.4 * r2) & (di < 2.1 * r2))[0]
if cand.size == 0:
    cand = np.where(di > r2)[0]
kp = cand[np.argmax(dens[cand])]
xk, yk = x[kp], y[kp]
dk = np.hypot(x - xk, y - yk)

in_i = (d > r1) & (d <= r2)          # inside shell of i
in_k = (dk > r1) & (dk <= r2)        # inside shell of k
both = in_i & in_k                   # overlap: elements in both shells

# equation text (mathtext; backslashes built programmatically)
BS = chr(92)
eq = ('$B_{r_1,r_2}=' + BS + 'frac{G}{2}' + BS + 'sum_{r_1<r_{ij}' + BS + 'leq r_2}'
      + BS + 'frac{m_i' + BS + ',m_j}{r_{ij}}$')

fig, ax = plt.subplots(figsize=(3.8, 3.8), constrained_layout=True)

# faint observed cloud underneath
dimg = np.log10(np.maximum(sigma, sigma[sigma > 0].min()))
ax.imshow(dimg, extent=[0, nx * DX_PC, 0, ny * DX_PC],
          origin="lower", cmap="bone", alpha=0.4,
          vmin=np.percentile(dimg, 30), vmax=np.percentile(dimg, 99))

# --- translucent shells: overlap region appears darker (stronger) -------
ax.add_patch(Annulus((xi, yi), r2, width=r2 - r1, angle=0,
                     facecolor="#1F78B4", alpha=0.10, edgecolor="none", zorder=2))
ax.add_patch(Annulus((xk, yk), r2, width=r2 - r1, angle=0,
                     facecolor="#6A3D9A", alpha=0.10, edgecolor="none", zorder=2))

# --- pairs inside each shell (chords) -----------------------------------
for xj, yj in zip(x[in_i & ~both], y[in_i & ~both]):
    ax.plot([xi, xj], [yi, yj], color="#1F78B4", lw=0.5, alpha=0.5, zorder=3)
for xj, yj in zip(x[in_k & ~both], y[in_k & ~both]):
    ax.plot([xk, xj], [yk, yj], color="#6A3D9A", lw=0.5, alpha=0.45, zorder=3)
# chords into the overlap region (from both cores)
for xj, yj in zip(x[both], y[both]):
    ax.plot([xi, xj], [yi, yj], color="#1F78B4", lw=0.7, alpha=0.7, zorder=3)
    ax.plot([xk, xj], [yk, yj], color="#6A3D9A", lw=0.7, alpha=0.6, zorder=3)

# --- shell boundaries (dashed) ------------------------------------------
ax.add_patch(Circle((xi, yi), r1, fill=False, ls="--", lw=0.9,
                    edgecolor="#E31A1C", zorder=4))
ax.add_patch(Circle((xi, yi), r2, fill=False, ls="--", lw=0.9,
                    edgecolor="#E31A1C", zorder=4))
ax.add_patch(Circle((xk, yk), r1, fill=False, ls="--", lw=0.9,
                    edgecolor="#6A3D9A", zorder=4))
ax.add_patch(Circle((xk, yk), r2, fill=False, ls="--", lw=0.9,
                    edgecolor="#6A3D9A", zorder=4))

# --- elements -----------------------------------------------------------
excluded = ~in_i & ~in_k
ax.scatter(x[excluded], y[excluded], s=6, c="0.35", zorder=5)
ax.scatter(x[in_i & ~both], y[in_i & ~both], s=13, c="#33A02C",
           edgecolor="k", linewidths=0.3, zorder=5)
ax.scatter(x[in_k & ~both], y[in_k & ~both], s=13, c="#984EA3",
           edgecolor="k", linewidths=0.3, zorder=5)
# overlap elements: counted by BOTH shells -> strongest potential
ax.scatter(x[both], y[both], s=34, c="#E7298A", edgecolor="k",
           linewidths=0.4, zorder=6)

# cores
ax.scatter([xi], [yi], marker="*", s=190, c="#E31A1C", zorder=7)
ax.scatter([xk], [yk], marker="*", s=150, c="#6A3D9A", zorder=7)

# labels
ax.text(xi + r1, yi - 0.10, r"$r_1$", color="#E31A1C", fontsize=9)
ax.text(xi + r2, yi - 0.10, r"$r_2$", color="#E31A1C", fontsize=9)
ax.text(xi, yi - 0.20, r"$i$", color="#E31A1C", fontsize=11, ha="center")
ax.text(xk, yk - 0.20, r"$j$", color="#6A3D9A", fontsize=11, ha="center")
if both.sum() > 0:
    bxm, bym = x[both].mean(), y[both].mean()
    ax.annotate("both shells:\nstronger potential",
                xy=(bxm, bym), xytext=(bxm + 0.55, bym + 0.55),
                fontsize=7.5, color="#E7298A",
                arrowprops=dict(arrowstyle="->", color="#E7298A", lw=0.8))

# embedded pairwise-energy equation
ax.text(0.5, 1.02, eq, transform=ax.transAxes, ha="center", va="bottom",
        fontsize=12)

ax.set_xlabel("x [pc]")
ax.set_ylabel("y [pc]")
ax.set_xlim(0, nx * DX_PC)
ax.set_ylim(0, ny * DX_PC)
ax.set_aspect("equal")
ax.tick_params(labelsize=7)

out = os.path.join(ROOT, "perseus_3d", "plots", "fig_pairs.pdf")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches="tight")
print("  ->", os.path.abspath(out))
plt.close(fig)

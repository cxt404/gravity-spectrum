"""
slope_vs_density.py — Fitted spectral slope beta [E(k) ~ k^beta] as a
function of the region density exponent k_rho, with the corresponding
velocity--size index gamma [sigma_v ~ l^gamma].

Usage:  python plots/slope_vs_density.py [session_dir]
Output: <session>/plots/slope_vs_density.pdf
"""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

plt.rcParams.update({
    "figure.constrained_layout.use": True,
    "font.size": 10,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "axes.linewidth": 1.0,
    "legend.frameon": False,
})

FIT_RANGE = (-2.0, -0.7)
CMAP = "viridis"
PC_TO_CM = 3.085677581e18
CM_S_TO_KM_S = 1e-5
MIN_R_PC = 0.023
DLOG_K = np.log10(2.0 ** 0.3)
SQRT3 = np.sqrt(3.0)

# region -> mass-weighted mean density exponent k_rho (Li & Zhou 2022)
REGIONS_K_RHO = [
    ("Perseus Cirrus", "Cirrous", -0.99),
    ("IC348", "IC348", -2.12),
    ("L1455", "L1455", -2.17),
    ("B1", "B1", -2.30),
    ("NGC1333", "NGC1333", -2.44),
    ("L1448", "L1448", -2.59),
]


def spectral_energy_density(log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum):
    """E(k) = Phi(k)/k,  Phi in [cm^2/s^2] -> E in [cm^3/s^2]."""
    Phi = G * rho_unit * dx ** (mass_dim - 1) * spectrum / max(img_sum, 1e-30)
    k_phys = 10.0 ** log_k / dx
    return Phi / k_phys


def fit_beta(log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum):
    """Fit E(k) ~ k^beta over FIT_RANGE (same as the energy-density figure)."""
    E = spectral_energy_density(log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum)
    mask = (log_k >= FIT_RANGE[0]) & (log_k <= FIT_RANGE[1]) & (E > 0)
    if mask.sum() < 2:
        return np.nan, np.nan
    k_phys = 10.0 ** log_k[mask] / dx
    slope, _, rv, _, _ = linregress(np.log10(k_phys), np.log10(E[mask]))
    return slope, rv ** 2


def fit_gamma(log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum):
    """Fit sigma_vir,1D ~ l^gamma, the same fit used by velocity_dispersion.py."""
    Phi = G * rho_unit * dx ** (mass_dim - 1) * spectrum / max(img_sum, 1e-30)
    sigma = np.sqrt(0.5 * np.maximum(Phi, 0.0) * DLOG_K) * CM_S_TO_KM_S / SQRT3
    r_pc = (1.0 / (10.0 ** log_k) * dx) / PC_TO_CM
    ok = (sigma > 0) & (r_pc >= MIN_R_PC)
    n = int(ok.sum())
    if n < 4:
        return np.nan
    i0, i1 = int(n * 0.2), int(n * 0.8)
    rr, ss = r_pc[ok][i0:i1], sigma[ok][i0:i1]
    if i1 - i0 < 2:
        return np.nan
    return linregress(np.log10(rr), np.log10(ss))[0]


def main(session="perseus_3d"):
    fig, ax = plt.subplots(figsize=(8.0, 6.0))

    ks, bs, r2s, gs, labels = [], [], [], [], []
    for label, name, k_rho in REGIONS_K_RHO:
        npz = os.path.join(session, f"{name}_analysis.npz")
        if not os.path.exists(npz):
            print(f"  Missing {npz}")
            continue
        with np.load(npz, allow_pickle=True) as f:
            meta = json.loads(f["_metadata"].item())
            log_k = f["log_k"]
            spectrum = f["spectrum"]
            dx = meta["dx"]; ru = meta["rho_unit"]; G = meta["G"]
            md = meta["_mass_dim"]; ims = meta.get("_img_sum", 1.0)
        beta, r2 = fit_beta(log_k, spectrum, dx, ru, G, md, ims)
        gamma = fit_gamma(log_k, spectrum, dx, ru, G, md, ims)
        if np.isfinite(beta):
            ks.append(k_rho)
            bs.append(beta)
            r2s.append(r2)
            gs.append(gamma)
            labels.append(label)

    pts = ax.scatter(ks, bs, c=r2s, cmap=CMAP, s=120, edgecolor="k",
                     linewidth=0.6, zorder=5,
                     vmin=0.992, vmax=1.0)

    x_lo, x_hi = float(np.min(ks)), float(np.max(ks))
    y0, y1 = float(np.min(bs)), float(np.max(bs))
    pad = 0.22 * (y1 - y0)

    # place the label left of the marker for points near the right-hand edge
    for label, k_rho, beta, gamma in zip(labels, ks, bs, gs):
        near_right = k_rho > (x_hi - 0.22 * (x_hi - x_lo))
        off = (-10, 6) if near_right else (10, 6)
        ha = "right" if near_right else "left"
        ax.annotate(f"{label}  ($\\gamma$={gamma:.2f})", (k_rho, beta),
                    textcoords="offset points", xytext=off, fontsize=10, ha=ha)

    # ---- density-concentration sequence arrow ----
    SEQ_ARROW = "#D95000"
    SEQ_TEXT = "#EA4025"
    ax.annotate("",
                xy=(-1.94, -1.34), xytext=(-1.03, -1.79),
                arrowprops=dict(arrowstyle="-|>", color=SEQ_ARROW, lw=2.6,
                                shrinkA=0, shrinkB=0, mutation_scale=24,
                                connectionstyle="arc3,rad=-0.15"),
                zorder=6)
    ax.text(-1.02, -1.72, "Diffuse", color=SEQ_TEXT, fontsize=12,
            ha="center", va="center", zorder=6)
    ax.text(-1.50, -1.39, "Highly concentrated", color=SEQ_TEXT, fontsize=12,
            ha="center", va="center", zorder=6)

    ax.set_xlim(x_lo - 0.25, x_hi + 0.25)
    ax.set_ylim(y0 - 0.55 * pad, y1 + 0.55 * pad)

    ax.set_xlabel(r"Density exponent  $k_\rho$")
    ax.set_ylabel(r"Spectral slope  $\beta$   [$E_g(k)\propto k^{\beta}$]")
    ax.set_title("Spectral slope, density concentration and velocity scaling")
    ax.grid(True, alpha=0.18)

    # ---- right-hand axis: gamma = -(beta+1)/2, i.e. sigma_v ~ l^gamma ----
    b0, b1 = ax.get_ylim()
    ax2 = ax.twinx()
    ax2.set_ylim(-(b0 + 1.0) / 2.0, -(b1 + 1.0) / 2.0)
    ax2.set_ylabel(r"Velocity–size index  $\gamma$   [$\sigma_v\propto l^{\gamma}$]")
    ax2.tick_params(axis="y")

    cax = ax.inset_axes([0.545, 0.885, 0.415, 0.035])
    cbar = fig.colorbar(pts, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.992, 0.994, 0.996, 0.998, 1.000])
    cbar.set_label(r"fit $R^2$ of $\beta$", fontsize=9, labelpad=3)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=8, length=2.5, pad=1.5)
    cbar.outline.set_linewidth(0.6)
    cax.set_title("", fontsize=8)

    out_dir = os.path.join(session, "plots")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "slope_vs_density.pdf")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  → {out}")
    plt.close(fig)


if __name__ == "__main__":
    sess = sys.argv[1] if len(sys.argv) > 1 else "perseus_3d"
    main(sess)

"""
velocity_dispersion.py — Virial-equivalent velocity dispersion vs scale.

    v_vir(r)      = sqrt( (1/2) * Phi(k) * dlog10 k )      [Eq. (19)]
    sigma_vir,1D  = v_vir / sqrt(3)                        [Eq. (20)]
    with r = 1/k.

The plotted quantity is the one-dimensional dispersion of Eq. (20), so that the
vertical axis is directly comparable to the line-of-sight dispersions used in
the Larson line width--size relation.
Units: km/s vs pc (Phi is the potential spectrum per decade of k).
Same region colors/opacity as the spectral-energy figure for cross-reference.
"""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

plt.rcParams.update({
    "figure.constrained_layout.use": True,
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 8,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
    "legend.frameon": False,
})

FIT_RANGE = (-2.0, -0.7)
PC_TO_CM = 3.085677581e18   # cm per pc
CM_S_TO_KM_S = 1e-5         # cm/s → km/s
MIN_R_PC  = 0.023           # drop points below this scale
DLOG_K = np.log10(2.0 ** 0.3)  # log10 width of one shell: 0.0903 dex
SQRT3 = np.sqrt(3.0)        # 3D rms -> 1D dispersion, Eq. (20)

# Same palette as the spectral-energy figure, so the two figures cross-reference
REGIONS = ["B1", "Cirrous", "IC348", "L1448", "L1455", "NGC1333"]
DISPLAY = {"Cirrous": "Cirrus"}
REGION_COLORS = {
    "B1":      "#A6CEE3",
    "Cirrous": "#1F78B4",
    "IC348":   "#B2DF8A",
    "L1448":   "#33A02C",
    "L1455":   "#FB9A99",
    "NGC1333": "#E31A1C",
}


def load_analysis(npz_path):
    with np.load(npz_path, allow_pickle=True) as f:
        meta = json.loads(f["_metadata"].item())
        scales   = f["scales"]
        log_k    = f["log_k"]
        spectrum = f["spectrum"]
        dx       = meta.get("dx", 1.0)
        rho_unit = meta.get("rho_unit", 1.0)
        G        = meta.get("G", 6.67430e-8)
        mass_dim = meta.get("_mass_dim", 2)
        img_sum  = meta.get("_img_sum", 1.0)
    return scales, log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum


def potential_power(log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum):
    phi_scale = G * rho_unit * dx ** (mass_dim - 1)
    return spectrum * phi_scale / max(img_sum, 1e-30)


def draw_velocity(ax, session_dir, legend_loc=None, show_title=True):
    """Draw the 1D virial-equivalent dispersion sigma_vir,1D vs r on *ax*.

    legend_loc=None keeps the standalone layout (legend outside, right);
    pass a matplotlib location string to place the legend inside the axes,
    which is what the combined multi-panel figure uses.
    """
    for name in REGIONS:
        npz = os.path.join(session_dir, f"{name}_analysis.npz")
        if not os.path.exists(npz): continue
        scales, log_k, spec, dx, ru, G, md, ims = load_analysis(npz)
        phys = potential_power(log_k, spec, dx, ru, G, md, ims)
        r_phys = 1.0 / (10 ** log_k) * dx

        # `phys` is the potential spectrum per decade of k:
        #     Phi(k) = (sum_i m_i |phi_i| / M) / Delta log10 k .
        # The shell gravitational self-energy is  W = (1/2) sum_i m_i phi_i,
        # so the virial-equivalent velocity of Eq. (19) is
        #     v_vir = sqrt( (1/2) sum_i m_i |phi_i| / M )
        #           = sqrt( (1/2) * Phi(k) * Delta log10 k ),
        # and Eq. (20) converts it to the 1D dispersion of an isotropic field:
        #     sigma_vir,1D = v_vir / sqrt(3).
        v_vir_km = np.sqrt(0.5 * np.maximum(phys, 0) * DLOG_K) * CM_S_TO_KM_S
        sigma_km = v_vir_km / SQRT3
        r_pc = r_phys / PC_TO_CM                                 # pc
        # drop points below MIN_R_PC; keep the rest (same style as energy figure)
        vr = (sigma_km > 0) & (r_pc >= MIN_R_PC)
        if vr.sum() == 0:
            continue
        color = REGION_COLORS[name]
        ax.plot(r_pc[vr], sigma_km[vr], "o-", markersize=3,
                alpha=1.0, color=color, lw=0.9)

        # Fit over the middle 60% of the retained points
        n = vr.sum()
        if n >= 4:
            i0, i1 = int(n * 0.2), int(n * 0.8)
            r_fit = r_pc[vr][i0:i1]
            v_fit = sigma_km[vr][i0:i1]
            if i1 - i0 >= 2:
                gamma, bint, rv, _, _ = linregress(np.log10(r_fit), np.log10(v_fit))
                xv = np.logspace(np.log10(r_pc[vr].min()), np.log10(r_pc[vr].max()), 50)
                ax.plot(xv, 10**(gamma * np.log10(xv) + bint), "--", color=color,
                        lw=1.4, alpha=0.35,
                        label=f"{DISPLAY.get(name, name)}  ($\\gamma={gamma:.2f}$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r$  [pc]")
    ax.set_ylabel(r"$\sigma_\mathrm{vir,1D}$  [km/s]")
    if show_title:
        ax.set_title("Velocity Dispersion under the Virial Assumption")
    ax.grid(True, alpha=0.25)
    if legend_loc is None:
        # standalone layout: journal-style legend, no frame, outside on the right
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7,
                  frameon=False, borderaxespad=0)
    else:
        ax.legend(loc=legend_loc, fontsize=7, frameon=True, framealpha=0.85,
                  borderpad=0.4, labelspacing=0.35)
    return ax


def velocity_dispersion(session_dir, out_path=None):
    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    session = os.path.basename(session_dir)
    draw_velocity(ax, session_dir)

    if out_path:
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"  → {out_path}")
        plt.close(fig)
    return fig


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_image/velocity_dispersion.py <session_dir> [out.pdf]")
        sys.exit(1)
    session = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(session, "plots", "velocity_dispersion.pdf")
    velocity_dispersion(session, out)

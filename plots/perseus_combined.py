"""
perseus_combined.py — Left: Perseus map with six subregions. Right: spectral
energy density E(k) vs wavenumber k, in pc^-1 and km^2 s^-2 pc.

Physics of the right panel
--------------------------
The analyzer returns the potential power spectrum Phi(k), the gravitational
energy per unit mass per unit log-k, in [cm^2/s^2]:

    Phi(k) = G * rho_unit * dx^(ndim-1) * spectrum / img_sum.

The spectral energy density E(k) = dE/dk (energy per unit mass per unit
wavenumber) is related to Phi(k) by

    E(k) = Phi(k) / k ,

because d(log k) = dk / k, so "per unit k" = "per unit log-k" divided by k.
Dimensionally:  [cm^2/s^2] / [cm^-1] = [cm^3/s^2], i.e. velocity^2 x length,
as required for a spectral energy density.

Conversions
-----------
  x-axis:  k [pc^-1] = k_phys [cm^-1] * PC_TO_CM
  y-axis:  with the x-axis in pc^-1 the spectral energy density must be the
           energy per unit wavenumber in pc^-1, i.e. velocity^2 x length:
               E [cm^2 s^-2 pc] = E [cm^3 s^-2] / PC_TO_CM
               E [km^2 s^-2 pc] = E [cm^2 s^-2 pc] / 1e10
           (E[cm^3 s^-2] = Phi[cm^2 s^-2] / k[cm^-1]).
           The earlier km^3 s^-2 label mixed a cm-based energy with a pc-based
           wavenumber and was inconsistent by a factor PC_TO_CM.

Reference slopes (in k vs E space):
  Kolmogorov:  E(k) ~ k^-5/3   ->  slope -5/3
  Burgers:     E(k) ~ k^-2     ->  slope -2
"""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from astropy.io import fits
from astropy.wcs import WCS
from scipy.stats import linregress

plt.rcParams.update({
    "figure.constrained_layout.use": True,
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 7.5,
    "figure.titleweight": "bold",
})

FITS_FILE = "./image/planck_herschel_fit2-a_channel_0.fits"
SESSION   = "perseus_2d"
PC_TO_CM  = 3.085677581e18
CM2_TO_KM2 = 1e10         # cm^2 per km^2
LN10 = np.log(10.0)       # dln k = ln10 * dlog10 k
FIT_RANGE = (-2.0, -0.7)  # original fit region in log10(k_pixel)
CMAP      = "magma"

# Region boxes in pixel coordinates
REGIONS = [
    ("B1",      (842, 1182), (1071, 746)),
    ("Cirrous", (526, 1462), (341, 1308)),
    ("IC348",   (223, 1973), (785, 1535)),
    ("L1448",   (1281, 524), (1424, 369)),
    ("L1455",   (880, 595), (1154, 299)),
    ("NGC1333", (1193, 1014), (1389, 671)),
]
# display names (data keys keep the historical "Cirrous" spelling)
DISPLAY = {"Cirrous": "Cirrus"}

# Six-subregion colorblind-friendly palette (box + line, matched)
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
    """Phi(k) [cm^2/s^2]."""
    phi_scale = G * rho_unit * dx ** (mass_dim - 1)
    return spectrum * phi_scale / max(img_sum, 1e-30)


def spectral_energy_density(log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum):
    """Return (k_pc, E_g) = (wavenumber [pc^-1], E_g(k) [km^2 s^-2 pc]).

    The analyzer's Phi(k) is the shell pair sum per decade of k divided by the
    total mass,

        Phi(k) = [SUM(rho*phi*dV) / M] / dlog10(k) = 2 (B_l/M) / dlog10(k),

    because SUM(rho*phi*dV) = 2 B_l (each pair counted twice).  The paper
    defines the shell spectral energy density per unit *natural* logarithm,

        E(k_l) = (B_l/M) / dln(k_l)          [Eq. (12)],

    so the conversion is E(k_l) = Phi(k) / (2 ln10), and the quantity
    returned here is the spectral energy density E_g(k_l) = E(k_l)/k_l.
    """
    Phi = potential_power(log_k, spectrum, dx, rho_unit, G, mass_dim, img_sum)
    k_pix  = 10.0 ** log_k
    k_phys = k_pix / dx              # [cm^-1]
    E_cgs  = (Phi / (2.0 * LN10)) / k_phys   # [cm^3/s^2] = dE/dk_cm
    E_pc   = E_cgs / PC_TO_CM        # [cm^2/s^2 pc] = dE/dk_pc
    E_out  = E_pc / CM2_TO_KM2       # [km^2/s^2 pc]
    k_pc   = k_phys * PC_TO_CM       # [pc^-1]
    return k_pc, E_out


# ── left panel: Perseus map (sqrt of optical depth) ────────────────

def draw_perseus_map(ax):
    hdu = fits.open(FITS_FILE)[0]
    data = hdu.data
    wcs = WCS(hdu.header)

    # log10 stretch: spreads the faint diffuse structure across the dynamic range
    floor = np.percentile(data[data > 0], 1)
    disp = np.log10(np.maximum(data, floor))
    vmin, vmax = np.percentile(disp, [1, 99])
    im = ax.imshow(disp, origin="lower", cmap=CMAP, vmin=vmin, vmax=vmax)
    ax.coords.grid(True, color="white", ls="dotted", alpha=0.35)

    for name, (x1, y1), (x2, y2) in REGIONS:
        xmin, xmax = sorted([x1, x2])
        ymin, ymax = sorted([y1, y2])
        rect = Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                         edgecolor=REGION_COLORS[name], facecolor="none",
                         linewidth=2.0, label=DISPLAY.get(name, name))
        ax.add_patch(rect)

    ax.set_xlabel("Gal. Lon. (deg)")
    ax.set_ylabel("Gal. Lat. (deg)")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    # dark, semi-opaque frame with white text so the region labels stay legible
    # against the bright nebula emission
    leg = ax.legend(by_label.values(), by_label.keys(), loc="upper left",
                    fontsize=9, framealpha=0.75, facecolor="0.08",
                    edgecolor="0.8", labelcolor="white")

    # 5 pc scale bar
    ny, nx = data.shape
    distance_pc = 300.0
    theta = np.degrees(5.0 / distance_pc)
    pix_center = np.array([[nx // 2, ny // 2]])
    wc = wcs.wcs_pix2world(pix_center, 0)
    woff = wc.copy(); woff[0, 0] += theta
    poff = wcs.wcs_world2pix(woff, 0)
    bar = abs(poff[0, 0] - pix_center[0, 0])
    x0, y0 = nx * 0.08, ny * 0.08
    ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=3)
    ax.text(x0, y0 - 0.05 * ny, "5 pc", color="white", fontsize=13)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(r"$\log_{10}\tau$  ($870\,\mu$m)")

    return ax


# ── right panel: spectral energy density ───────────────────────────

def draw_energy(ax, session=None, legend_loc=None, show_title=True):
    session = session or SESSION
    all_E = []
    for name, _, _ in REGIONS:
        npz = os.path.join(session, f"{name}_analysis.npz")
        if not os.path.exists(npz):
            continue
        scales, log_k, spec, dx, ru, G, md, ims = load_analysis(npz)
        k_pc, E_km = spectral_energy_density(log_k, spec, dx, ru, G, md, ims)
        # Drop points at very small scales: k > 10^1.3 pc^-1
        ok = (E_km > 0) & (k_pc <= 10 ** 1.3)
        color = REGION_COLORS[name]
        all_E.append(np.log10(E_km[ok]))

        ax.plot(k_pc[ok], E_km[ok], "o-", markersize=3, alpha=1.0,
                color=color, lw=0.9)

        # Fit over ALL points inside the original FIT_RANGE (log10 k_pixel)
        fitmask = (log_k >= FIT_RANGE[0]) & (log_k <= FIT_RANGE[1]) & ok
        n = fitmask.sum()
        if n >= 3:
            kk = np.log10(k_pc[fitmask])
            ee = np.log10(E_km[fitmask])
            beta, bint, rv, _, _ = linregress(kk, ee)
            xf = np.logspace(np.log10(k_pc[fitmask].min()),
                             np.log10(k_pc[fitmask].max()), 50)
            yf = 10 ** (beta * np.log10(xf) + bint)
            ax.plot(xf, yf, "--", color=color, lw=1.4, alpha=0.35,
                    label=f"{DISPLAY.get(name, name)}  $\\beta$={beta:.2f}")

    # Reference lines anchored just below the data (not too low)
    k_ref = np.logspace(np.log10(k_pc[ok].min()), np.log10(k_pc[ok].max()), 30)
    if all_E:
        anchor = 10 ** (np.median(np.concatenate(all_E)) - 1.0)  # 10x below median
    else:
        anchor = 1e10
    ax.plot(k_ref, anchor * (k_ref / k_ref[len(k_ref)//2]) ** (-5/3),
            ":", color="gray", lw=1.6, label="Kolmogorov $k^{-5/3}$")
    ax.plot(k_ref, anchor * (k_ref / k_ref[len(k_ref)//2]) ** (-2),
            "-.", color="gray", lw=1.6, label="Burgers $k^{-2}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Wavenumber  $k$ [pc$^{-1}$]")
    ax.set_ylabel(r"$E_g(k)$  [km$^2$ s$^{-2}$ pc]")
    if show_title:
        ax.set_title("Spectral Energy Density")
    ax.grid(True, alpha=0.2)
    if legend_loc is None:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    else:
        ax.legend(loc=legend_loc, fontsize=6.5, frameon=True, framealpha=0.85,
                  borderpad=0.4, labelspacing=0.3)


# ── combined figure ─────────────────────────────────────────────────

def main(session=None):
    session = session or SESSION
    hdu = fits.open(FITS_FILE)[0]
    wcs = WCS(hdu.header)

    fig = plt.figure(figsize=(16, 7), constrained_layout=True)

    ax1 = fig.add_subplot(1, 2, 1, projection=wcs)
    draw_perseus_map(ax1)

    ax2 = fig.add_subplot(1, 2, 2)
    draw_energy(ax2, session)

    out = os.path.join(session, "plots", "perseus_map_energy.pdf")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  → {out}")
    plt.close(fig)


if __name__ == "__main__":
    sess = sys.argv[1] if len(sys.argv) > 1 else None
    main(sess)

#!/usr/bin/env python3
"""scripts/run_3d.py — reads CGS volume density from converted_data/3d/"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import plotly.graph_objects as go
from astropy.io import fits
from scipy.stats import linregress

from src.compute.analyzer import MultiscaleGravitationalEnergy, weighted_pearson_matrix
from src.utils.math_helpers import clean_data
from src.visualization.grid_plots import write_plotly_dashboard


SESSION = "perseus_3d"
DATA_DIR = "./converted_data/3d"
os.makedirs(f"{SESSION}/data", exist_ok=True)
REGIONS = ["B1", "Cirrous", "IC348", "L1448", "L1455", "NGC1333"]
PC_TO_CM = 3.085677581e18
DX_PC = 0.0109
DX = DX_PC * PC_TO_CM
RHO_UNIT = 1.0
G = 6.67430e-8
MSUN = 1.98847e33
FIT_RANGE = (-2.0, -0.7)
for dirname in ["data", "png"]:
    os.makedirs(f"{SESSION}/{dirname}", exist_ok=True)
dashboard_figs = []
summary_points = []

print("  Mass check:")
for name in REGIONS:
    rho = clean_data(fits.getdata(f"{DATA_DIR}/{name}_cgs.fits"))
    print(f"    {name:12s}  {np.sum(rho) * DX ** 3 / MSUN:12.2f} M_sun")
print()

fig_comb = go.Figure()
for name in REGIONS:
    print(f"\n=== {name} ===")
    cube = clean_data(fits.getdata(f"{DATA_DIR}/{name}_cgs.fits"))
    fits.writeto(f"{SESSION}/data/{name}_rho_cgs.fits", cube.astype(np.float32), overwrite=True)
    ana = MultiscaleGravitationalEnergy(
        cube, name=name, cache_dir=SESSION, dx=DX, rho_unit=RHO_UNIT, G=G, mode="3d"
    )
    ana.compute()
    ana._load_arrays()

    log_k, spec = ana.log_k, ana.spectrum
    mask = (log_k >= FIT_RANGE[0]) & (log_k <= FIT_RANGE[1]) & (spec > 0)
    alpha, intercept, rv, _, _ = linregress(log_k[mask], np.log10(spec[mask]))
    r2 = rv ** 2
    matrix, rho_labels, phi_indices = ana.compute_density_energy_matrix(cube)
    pearson = weighted_pearson_matrix(matrix)
    summary_points.append((name, alpha, pearson, r2))
    print(f"  alpha={alpha:.3f} r2={r2:.4f} pearson={pearson:.4f}")

    power = ana._scale_potential_spectrum(spec)
    positive = power > 0
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=log_k[positive],
        y=np.log10(power[positive]),
        mode="lines+markers",
        name="log10(data)",
        line=dict(color="crimson"),
        marker=dict(size=6),
        opacity=0.75,
    ))
    fig1.add_trace(go.Scatter(
        x=log_k[mask],
        y=np.log10(power[mask]),
        mode="markers",
        name="Fit samples (logged)",
        marker=dict(color="crimson", size=9),
    ))
    x_line = np.linspace(FIT_RANGE[0], FIT_RANGE[1], 100)
    y_line = 10.0 ** (alpha * x_line + intercept)
    y_line_power = ana._scale_potential_spectrum(y_line)
    fig1.add_trace(go.Scatter(
        x=x_line,
        y=np.log10(y_line_power),
        mode="lines",
        name=f"Fit: alpha = {alpha:.4f} (r2 = {r2:.4f})",
        line=dict(color="steelblue", dash="dash"),
    ))
    fig1.update_layout(
        title=f"{name} — alpha={alpha:.3f} r2={r2:.4f}",
        template="plotly_white",
        xaxis_title="log10(k) [k = 1/R]",
        yaxis_title="log10(Potential Power [cm^2/s^2])",
        width=850,
        height=560,
    )
    dashboard_figs.append((f"{name} spectrum", fig1))

    dashboard_figs.append((f"{name} channels", ana.plot_grid(sel_indices=[1, 3, 5, 7])))
    fig_matrix = ana.plot_energy_matrix(matrix, rho_labels, phi_indices)
    fig_matrix.update_layout(title=f"{name} — Energy matrix (Pearson r={pearson:.3f})")
    dashboard_figs.append((f"{name} energy matrix", fig_matrix))
    dashboard_figs.append((f"{name} energy PDF", ana.plot_energy_pdf()))

    fig_comb.add_trace(go.Scatter(
        x=log_k[positive],
        y=np.log10(power[positive]),
        mode="lines",
        name=f"{name} alpha={alpha:.4f}",
        opacity=0.65,
    ))

fig_comb.update_layout(
    title="Combined Spectra",
    template="plotly_white",
    xaxis_title="log10(k)",
    yaxis_title="log10(Potential Power [cm^2/s^2])",
    width=1000,
    height=700,
)
dashboard_figs.insert(0, ("Combined spectra", fig_comb))
fig_summary = go.Figure()
fig_summary.add_trace(go.Scatter(
    x=[p[1] for p in summary_points],
    y=[p[2] for p in summary_points],
    text=[f"{p[0]}<br>alpha={p[1]:.3f}<br>r={p[2]:.3f}<br>fit r2={p[3]:.3f}" for p in summary_points],
    mode="markers+text",
    textposition="top center",
    marker=dict(size=11, color=[p[3] for p in summary_points], colorscale="Viridis", showscale=True, colorbar=dict(title="fit r2")),
    name="Regions",
))
fig_summary.add_hline(y=0, line_dash="dot", line_color="gray")
fig_summary.add_vline(x=0, line_dash="dot", line_color="gray")
fig_summary.update_layout(
    title="Fitted slope vs correlation coefficient",
    template="plotly_white",
    xaxis_title="Fitted slope alpha",
    yaxis_title="Weighted Pearson correlation coefficient",
    width=850,
    height=560,
)
dashboard_figs.append(("Fitted slope vs correlation coefficient", fig_summary))
dashboard_path = write_plotly_dashboard(dashboard_figs, f"{SESSION}/dashboard.html", title=f"{SESSION} dashboard")
print(f"\n  -> {dashboard_path}")
print("  Done.")

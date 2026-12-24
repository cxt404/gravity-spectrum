# gravity-spectrum

Scale-limited kernel decomposition for computing multiscale gravitational energy spectra, pairwise virial velocity scaling, density–energy matrices, and multi-scale potential/energy channel maps in molecular clouds.

This repository accompanies the paper:

> **Multiscale Gravitational Energy Spectra and Larson-Like Virial Velocity Scaling in Molecular Clouds**  
> Xiao-Tong Chen, Guang-Xing Li, and Andreas Burkert

## Overview

The Newtonian gravitational potential $\phi = -G\,\rho * (1/r)$ is decomposed by restricting the $1/r$ kernel to logarithmically spaced spherical separation shells $K_{r_1,r_2}(\mathbf{r}) = r^{-1}\,I_{(r_1,r_2]}(r)$. Convolving a reconstructed 3D volume-density cube $\rho(x,y,z)$ with each shell kernel yields the scale-limited potential $\phi_s$, the shell gravitational self-energy $W_s = \tfrac{1}{2}\int \rho \phi_s\,d^3\mathbf{r}$, and the specific gravitational energy spectrum $E_g(k) = (|W_l|/M)/(k\,\Delta\ln k)$ without segmenting the cloud into discrete objects.

## Repository Structure

```text
gravity-spectrum/
├── src/
│   ├── compute/
│   │   ├── physics.py         # Scale-limited FFT convolution engine (PyTorch MPS/CPU + SciPy fallback)
│   │   ├── geometry.py        # Euclidean / inverse-distance kernels and logarithmic shell edges
│   │   ├── analysis.py        # Power-spectrum normalization, power-law fitting, weighted Pearson r
│   │   └── analyzer.py        # MultiscaleGravitationalEnergy class with disk caching
│   ├── utils/
│   │   └── math_helpers.py    # Zero-padding to odd cubes and array sanitization
│   └── visualization/
│       └── grid_plots.py      # Interactive Plotly inspection dashboards
├── scripts/
│   ├── convert_all_to_cgs.py  # Convert Herschel-Planck tau maps & 3D CDD cubes to CGS
│   ├── convert_2d_to_fake_3d.py
│   ├── run_3d.py              # Primary 3D analysis pipeline (Perseus subregions)
│   ├── run_2d.py              # Optional 2D thin-sheet reference pipeline
│   └── beam_sensitivity.py    # Fit-floor beam sensitivity check (0.055 / 0.08 / 0.10 pc)
└── plots/
    ├── fig1_schematic.py           # Figure 1: Pairwise shell schematic
    ├── energy_velocity_combined.py # Figure 2: Perseus map, E_g(k), and sigma_vir,1D(r)
    ├── perseus_combined.py         # Helper for Perseus map & E_g(k) panels
    ├── velocity_dispersion.py      # Helper for sigma_vir,1D(r) panel
    ├── energy_matrix_grid.py       # Figure 3: 6-region density-energy matrices
    ├── slope_vs_density.py         # Figure 4: Spectral slope beta & gamma vs k_rho
    └── multiscale_channels.py      # Appendix A: Mid-plane potential & energy channels
```

## Installation

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

For Apple Silicon GPU acceleration (optional), install `torch` (the engine automatically falls back to `scipy.signal.convolve` on CPU if PyTorch is absent).

## Input Data

1. Download the publicly available Herschel–Planck optical-depth / column-density map of the Perseus molecular cloud from Zari et al. (2016, A&A, 587, A106) and place it at `image/planck_herschel_fit2-a_channel_0.fits` (with subregion crops in `image/origin_croped/origin_<REGION>.fits`).
2. Reconstruct 3D density cubes using the Constrained Diffusion Decomposition (CDD; Li 2022, ApJS, 259, 59) via the public Volume Density Mapper (Li & Zhao 2025, arXiv:2509.17369) and place them at `image/origin_<REGION>_3d.fits` for `REGION` in `B1, Cirrous, IC348, L1448, L1455, NGC1333`.

## Reproducing the Analysis and Figures

Run all commands from the repository root:

```bash
# 1. Convert 2D column-density maps and calibrate 3D volume-density cubes to CGS
python scripts/convert_all_to_cgs.py

# 2. Run the 3D multiscale gravitational energy spectrum pipeline
python scripts/run_3d.py

# 3. Verify sensitivity of fitted slopes to the lower scale bound (beam floor)
python scripts/beam_sensitivity.py perseus_3d

# 4. Generate publication figures (saved under perseus_3d/plots/)
python plots/fig1_schematic.py
python plots/energy_velocity_combined.py perseus_3d
python plots/energy_matrix_grid.py perseus_3d
python plots/slope_vs_density.py perseus_3d
python plots/multiscale_channels.py perseus_3d
```

## Minimal Library Usage

```python
import numpy as np
from src.compute.analyzer import MultiscaleGravitationalEnergy

# cube: 3D volume density in g cm^-3, dx: voxel size in cm
ana = MultiscaleGravitationalEnergy(
    cube,
    name="my_cloud",
    cache_dir="./cache",
    dx=0.0109 * 3.085677581e18,
    rho_unit=1.0,
    G=6.67430e-8,
    mode="3d",
)
ana.compute()
```

## License

This project is released under the MIT License (see [LICENSE](LICENSE)).

"""
MultiscaleGravitationalEnergy class.

Wraps the multi-scale convolution engine with disk caching:
  - compute() runs the analysis and saves results to .npz
  - plot methods lazy-load from cache
  - Physical unit scaling (dx, rho_unit, G) built in
"""

import os
import json
import time
import numpy as np
import plotly.graph_objects as go

from .physics import compute_multiscale
from .geometry import get_distance_maps, get_bins
from .analysis import calculate_power_spectrum, weighted_pearson, fit_power_spectrum
from ..utils.math_helpers import pad_to_odd_cube
from ..visualization.grid_plots import plot_multiscale_comparison


# CGS gravitational constant [cm³ g⁻¹ s⁻²]
_CGS_G = 6.67430e-8
_SPECTRUM_LAYOUT = "radial_shell_v3_sorted"


class MultiscaleGravitationalEnergy:
    """Multi-scale gravitational potential and energy analysis with disk caching.

    Parameters
    ----------
    data : np.ndarray
        2D input image/map (density field in ``rho_unit`` units per pixel).
    name : str
        Identifier used for the cache filename.
    cache_dir : str
        Directory for cached .npz files (created if missing).
    dx : float
        Pixel spacing in physical length units (e.g. cm, pc).  Default 1.0.
    rho_unit : float
        Conversion from image pixel value to physical density.
        E.g. if the image is in M_sun/pc³, set ``rho_unit=1`` and
        G to matching units.  Default 1.0.
    G : float
        Gravitational constant in matching unit system.
        Default is CGS: 6.67430e-8 cm³ g⁻¹ s⁻².
    """

    def __init__(self, data, name="analysis", cache_dir="./cache",
                 dx=1.0, rho_unit=1.0, G=_CGS_G, mode="auto"):
        self.name = name
        self.cache_dir = cache_dir
        self.cache_path = os.path.join(cache_dir, f"{name}_analysis.npz")

        # Resolve mode
        if mode == "auto":
            # Squeeze length-1 dummy dimensions
            _squeezed = np.squeeze(data)
            if _squeezed.ndim == 3:
                self._mass_dim = 3
                self._mode_used = "auto->3d"
                self._data_3d = _squeezed
                print(f"    mode=auto: 3D input (shape={_squeezed.shape}), using 3D scaling")
            else:
                self._mass_dim = 2
                self._mode_used = "auto->2d"
                self._data_3d = None
                print(f"    mode=auto: 2D input, using 2D scaling")
        elif mode == "2d":
            self._mass_dim = 2
            self._mode_used = "2d"
            self._data_3d = None
        elif mode == "3d":
            self._mass_dim = 3
            self._mode_used = "3d"
            self._data_3d = data
            if data.ndim != 3:
                raise ValueError(f"mode='3d' requires 3D data, got shape {data.shape}")
        else:
            raise ValueError(f"mode must be '2d', '3d', or 'auto', got '{mode}'")

        # Full 3D: pass cube directly (engine supports N‑dim convolution)
        if mode == "3d" or (mode == "auto" and self._data_3d is not None):
            self.rho_cgs = data if self._data_3d is None else self._data_3d
            self._slice_z = None
            n_vox = self.rho_cgs.size
            import warnings
            warnings.warn(
                f"Full 3D convolution on {self.rho_cgs.shape} ({n_vox:,} voxels). "
                f"This can be very slow and memory-hungry.",
                RuntimeWarning,
            )
        else:
            self.rho_cgs = data
            self._slice_z = None

        self.mode = mode
        self._input_shape = tuple(self.rho_cgs.shape)

        # Physical units
        self.dx = dx
        self.rho_unit = rho_unit
        self.G = G

        # Small metadata — always kept in RAM
        self.modes = None
        self.log_base = None
        self.computed = False

        # Small arrays — always kept in RAM after compute
        self.scales = None
        self.log_k = None
        self.spectrum = None
        self.correlations = None

        # Pixel counts per ring (for excluding shot-noise bins from fit)
        self._n_pixels_per_ring = None

        # Large arrays — loaded from cache on demand, cleared after compute
        self._phis = None
        self._energies = None
        self._phi_paths = None
        self._energy_paths = None
        self._cache_invalid = False

        # Try to load existing cache
        if os.path.exists(self.cache_path):
            meta = self._peek_metadata()
            if self._cache_matches_input(meta):
                self._load_metadata()
                self.computed = True
            else:
                cached_shape = meta.get("input_shape") or meta.get("shape")
                print(
                    f"  Cache ignored: {self.cache_path} "
                    f"(cached shape={cached_shape}, current shape={list(self._input_shape)}, "
                    f"cached mode={meta.get('mode')}, current mode={self.mode})"
                )
                self._cache_invalid = True

    # ── Physical scaling ───────────────────────────────────────────

    @property
    def _phi_scale(self):
        """Factor to convert raw phi → physical potential.

        raw:  phi_pixel = Σ image / r_pixel
        phys: Φ = G · Σ m / r_phys
                 = G · (ρ_unit · image · dx^ndim) / (r_pixel · dx)
                 = G · ρ_unit · dx^(ndim-1) · phi_pixel
        """
        return self.G * self.rho_unit * self.dx ** (self._mass_dim - 1)

    @property
    def _energy_scale(self):
        """Factor to convert raw energy → physical energy (erg).

        Each pixel's energy is ρ·Φ·dV where dV = dx^ndim.

        phys: E = ρ · Φ · dV
               = (ρ_unit · image) · (G · ρ_unit · dx^(ndim-1) · Phi_raw) · dx^ndim
               = G · ρ_unit² · dx^(2·ndim - 1) · energy_raw       [erg]
        """
        return self.G * self.rho_unit ** 2 * self.dx ** (2 * self._mass_dim - 1)

    def _scale_phis(self, raw):
        """Phi already saved in CGS (cm²/s²) by the engine — no-op."""
        return raw

    def _scale_energies(self, raw):
        """Energy already saved in CGS (erg) as float64 — no-op."""
        return raw

    def _scale_spectrum(self, raw):
        """Scale raw power spectrum to physical units (energy)."""
        return raw * self._energy_scale

    def _scale_potential_spectrum(self, raw):
        """Φ spectrum [cm²/s²] = E/M per d_log_k."""
        if not hasattr(self, '_img_sum') or self._img_sum is None:
            self._load_arrays()
        s = getattr(self, '_img_sum', None) or 1.0
        return raw * self._phi_scale / max(s, 1e-30)

    # ── Public API ─────────────────────────────────────────────────

    def compute(self, modes=("phi", "energy"), log_base=2.0):
        """Run multi-scale analysis and cache to disk.

        If cache exists and is complete, skips recomputation.
        """
        compute_modes = list(modes)
        unknown_modes = set(compute_modes) - {"phi", "energy"}
        if unknown_modes:
            raise ValueError(f"Unsupported mode(s): {sorted(unknown_modes)}")
        if "energy" in compute_modes and "phi" not in compute_modes:
            compute_modes.insert(0, "phi")

        if self.computed and self.scales is not None:
            cached_modes = set(self.modes or [])
            if set(compute_modes).issubset(cached_modes) and self.log_base == log_base:
                print(f"  Cache found: {self.cache_path}")
                return
            print(
                f"  Cache ignored: {self.cache_path} "
                f"(cached modes={self.modes}, requested modes={compute_modes}, "
                f"cached log_base={self.log_base}, requested log_base={log_base})"
            )
            self.computed = False
            self._cache_invalid = True

        self.modes = compute_modes
        self.log_base = log_base

        print(f"  Computing {len(compute_modes)} mode(s) at log_base={log_base} ...")
        self._img_sum = float(np.sum(self.rho_cgs))  # total density sum for normalization
        _phi_paths, _energy_paths = [], []

        _verbose = self.rho_cgs.size > 1_000_000 or self.rho_cgs.ndim > 2
        _scaledir = os.path.join(self.cache_dir, self.name)
        if self._cache_invalid:
            self._clear_channel_cache(_scaledir)
            self._cache_invalid = False

        # Mode loop — only compute phi (energy = rho × phi, no 2nd convolution needed)
        for mode in compute_modes:
            if mode == "phi":
                results, scales = compute_multiscale(self.rho_cgs, mode=mode, log_base=log_base,
                                                     verbose=_verbose, cache_dir=_scaledir,
                                                     dx=self.dx, rho_unit=self.rho_unit, G=self.G)
                _phi_paths = list(results)
            elif mode == "energy":
                # Derived: energy = rho × phi.  Phi is already CGS (cm²/s²).
                # Full physical scaling → erg overflows float32; use float64.
                for i in range(len(_phi_paths)):
                    e_path = os.path.join(_scaledir, f"energy_{i:03d}.npy")
                    if os.path.exists(e_path):
                        _energy_paths.append(e_path)
                        continue
                    phi_i = np.load(_phi_paths[i])
                    e_i = self.rho_cgs * phi_i * self.rho_unit * self.dx ** self._mass_dim
                    np.save(e_path, e_i.astype(np.float64))
                    _energy_paths.append(e_path)
                    del phi_i, e_i

        self.scales = np.array(scales)

        # Pre-compute total energy per scale from already-saved maps
        _total_E = []
        for i in range(len(self.scales)):
            e_i = np.load(_energy_paths[i]) if _energy_paths else np.load(_phi_paths[i])
            _total_E.append(np.sum(e_i))
            del e_i

        # Bin edges for spectrum (reuse later for pixel counts)
        _padded = pad_to_odd_cube(self.rho_cgs)
        _bins = get_bins(_padded.shape, log_base=log_base)

        # Power spectrum — uses pre-computed totals, no re-convolution
        if self.rho_cgs.ndim == 3:
            _proj = self.rho_cgs.sum(axis=0)
            self.log_k, self.spectrum = calculate_power_spectrum(
                _proj, total_E=_total_E, r_edges=_bins)
            self._img_sum = float(np.sum(_proj))
        else:
            self.log_k, self.spectrum = calculate_power_spectrum(
                self.rho_cgs, total_E=_total_E, r_edges=_bins)

        # Spatial correlation per scale
        corrs = []
        for i in range(len(self.scales)):
            src_i = np.load(_energy_paths[i]) if _energy_paths else np.load(_phi_paths[i])
            r = weighted_pearson(src_i, mask_energy=np.percentile(src_i, 50))
            corrs.append(r)
            del src_i
        self.correlations = np.array(corrs)

        # Pixel count per ring (reuses _padded and _bins from above)
        _dist_map, _ = get_distance_maps(_padded.shape)
        self._n_pixels_per_ring = np.array([
            ((_dist_map > _bins[i]) & (_dist_map <= _bins[i+1])).sum()
            for i in range(len(_bins) - 1)
        ])

        # Save metadata plus per-channel file paths. Channel arrays stay in .npy files.
        os.makedirs(self.cache_dir, exist_ok=True)
        self._save_cache_from_files(_phi_paths, _energy_paths)

        # Release large arrays from RAM
        self.rho_cgs = None
        self._phis = None
        self._energies = None
        self.computed = True
        print(f"  Cached to {self.cache_path}")

    def fit_power_spectrum(self, fit_range=(0, None)):
        """Fit power law P(k) ∝ k^α to the cached spectrum.

        Returns (alpha, intercept, r_squared).
        """
        if not self.computed:
            raise RuntimeError("No cached data. Call compute() first.")
        if self.log_k is None or self.spectrum is None:
            self._load_arrays()
        alpha, beta, r = fit_power_spectrum(self.log_k, self.spectrum, fit_range)
        return alpha, beta, r

    def plot_grid(self, sel_indices=None):
        """Multi-scale grid plot. Reads from cache, applies physical scaling."""
        self._load_arrays()
        if sel_indices is None:
            sel_indices = list(range(min(4, len(self.scales))))

        viz_scales = [self.scales[i] * self.dx for i in sel_indices]
        data_rows = []
        row_names = []

        def _slice(s):
            """Central 2D slice for 3D data, identity for 2D."""
            if s.ndim == 3:
                return s[s.shape[0] // 2, :, :]
            return s

        if self._phis is not None or self._phi_paths is not None:
            data_rows.append([self._scale_phis(_slice(self._get_scale("phi", i)))
                              for i in sel_indices])
            row_names.append("Potential Φ")

        if self._energies is not None or self._energy_paths is not None:
            data_rows.append([self._scale_energies(_slice(self._get_scale("energy", i)))
                              for i in sel_indices])
            row_names.append("Energy ρ·Φ")

        if not data_rows:
            raise RuntimeError("No cached maps to plot.")

        fig = plot_multiscale_comparison(
            data_rows,
            viz_scales,
            row_names,
            title=f"{self.name} — Multi-Scale Analysis",
        )
        return fig

    def plot_power_spectrum(self, fit_range=None):
        """Log-log power spectrum with optional power-law fit overlay."""
        self._load_arrays()

        raw_k = 10.0 ** self.log_k
        # Convert to physical wavenumber: k_phys = 1/(dx * r_pixel) = k_pixel / dx
        k_phys = raw_k / self.dx
        spec_phys = self._scale_spectrum(self.spectrum)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=k_phys,
            y=spec_phys,
            mode="lines+markers",
            name="Data",
            line=dict(color="crimson"),
            marker=dict(size=6),
        ))

        # Fit and overlay
        alpha, beta, r = self.fit_power_spectrum(fit_range)
        if np.isfinite(alpha):
            k_fit = np.logspace(self.log_k.min(), self.log_k.max(), 100)
            k_fit_phys = k_fit / self.dx
            p_fit = 10.0 ** (alpha * np.log10(k_fit) + beta)
            p_fit_phys = self._scale_spectrum(p_fit)
            fig.add_trace(go.Scatter(
                x=k_fit_phys,
                y=p_fit_phys,
                mode="lines",
                name=f"Fit: alpha = {alpha:.2f} (r2 = {r*r:.3f})",
                line=dict(color="steelblue", dash="dash"),
            ))

        fig.update_layout(
            title=f"{self.name} — Energy Power Spectrum",
            template="plotly_white",
            xaxis=dict(title="k [physical spatial frequency]", type="log"),
            yaxis=dict(title="Power density [energy * length]", type="log"),
            width=800,
            height=560,
        )
        return fig

    def plot_potential_spectrum(self, fit_range=None, show_fit=True):
        """Semi-log plot of potential spectrum Φ = E/m (cm²/s²).

        Same raw spectrum, scaled by φ_scale instead of E_scale.
        Returns the figure.
        """
        self._load_arrays()

        spec_phys = self._scale_potential_spectrum(self.spectrum)

        fig = go.Figure()
        ok = spec_phys > 0
        fig.add_trace(go.Scatter(
            x=self.log_k[ok],
            y=spec_phys[ok],
            mode="lines+markers",
            name="Data",
            line=dict(color="crimson"),
            marker=dict(size=6),
            opacity=0.75,
        ))

        # Optional default fit. Production scripts often draw their own
        # range-limited fit and should pass show_fit=False.
        alpha, beta, r = self.fit_power_spectrum(fit_range)
        if show_fit and np.isfinite(alpha):
            x_line = np.linspace(self.log_k.min(), self.log_k.max(), 100)
            y_line = 10.0 ** (alpha * x_line + beta)
            y_line_phys = self._scale_potential_spectrum(y_line)
            fig.add_trace(go.Scatter(
                x=x_line,
                y=y_line_phys,
                mode="lines",
                name=f"Fit: alpha = {alpha:.2f} (r2 = {r*r:.3f})",
                line=dict(color="steelblue", dash="dash"),
            ))

        fig.update_layout(
            title=f"{self.name} — Potential Spectrum (E/m)",
            template="plotly_white",
            xaxis_title="log10(k) [k = 1/R]",
            yaxis=dict(title="Potential Power [cm^2/s^2]", type="log"),
            width=850,
            height=560,
        )
        return fig

    def plot_correlation(self):
        """Log-log spatial auto-correlation vs scale."""
        self._load_arrays()

        # Scales in physical length
        r_phys = self.scales * self.dx

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=r_phys,
            y=self.correlations,
            mode="lines+markers",
            name="Correlation",
            line=dict(color="darkblue"),
            marker=dict(symbol="square", size=7),
        ))
        fig.update_layout(
            title=f"{self.name} — Spatial Correlation vs Scale",
            template="plotly_white",
            xaxis=dict(title="Scale radius R [length]", type="log"),
            yaxis=dict(title="Weighted Pearson r (dimensionless)", type="log"),
            width=800,
            height=560,
        )
        return fig

    # ── Density-labeled energy matrix ─────────────────────────────

    def compute_density_energy_matrix(self, rho, threshold_min=None, threshold_max=None,
                                       num_thresholds=30):
        """
        Build a 2D energy matrix: density bins (rows) × phi-map scales (cols).

        For each pixel, its density ρ bins it into a row; each phi-map scale
        is a column.  The cell value is the total energy Σ(ρ·Φ) for pixels
        in that density bin at that scale.

        Parameters
        ----------
        rho : np.ndarray
            Original density map (same shape as data passed to __init__).
        threshold_min, threshold_max : float | None
            Min / max of logarithmically-spaced density thresholds. If omitted,
            use the run's positive max density and span two dex below it.
        num_thresholds : int
            Number of threshold bins.

        Returns
        -------
        matrix : np.ndarray  shape (n_density_bins, n_scales)
        rho_labels : np.ndarray  density threshold values for rows
        phi_indices : np.ndarray  scale indices for columns
        """
        self._load_arrays()
        if self._phis is None and self._phi_paths is None:
            raise RuntimeError("Phi maps not available. Compute with modes including 'phi'.")

        positive_rho = np.asarray(rho)[np.asarray(rho) > 0]
        if positive_rho.size == 0:
            raise ValueError("rho must contain positive values for density binning")

        data_min = float(np.nanmin(positive_rho))
        data_max = float(np.nanmax(positive_rho))
        if threshold_max is None:
            t_max = data_max
        else:
            t_max = min(float(threshold_max), data_max)

        if threshold_min is None:
            t_min = data_min
        else:
            t_min = max(float(threshold_min), data_min)

        if not np.isfinite(t_min) or not np.isfinite(t_max) or t_min <= 0 or t_max <= t_min:
            raise ValueError(f"invalid density bin range: min={t_min}, max={t_max}")

        thresholds = np.logspace(np.log10(t_min), np.log10(t_max), num_thresholds)

        labeled = _label_regions(rho, thresholds)
        unique_labels = np.unique(labeled)
        unique_labels = unique_labels[unique_labels > 0]

        # Map label indices → actual density bin centres
        label_to_rho = {i + 1: 10 ** (0.5 * (np.log10(thresholds[i]) + np.log10(thresholds[i + 1])))
                        for i in range(len(thresholds) - 1)}

        n_scales = len(self._phis) if self._phis is not None else (
            len(self._phi_paths) if self._phi_paths else 0)
        results = []
        for i_label in unique_labels:
            for j in range(n_scales):
                mask = labeled == i_label
                phij = self._get_scale("phi", j)
                e_sum = np.sum(rho[mask] * phij[mask])
                if self._phi_paths is not None:
                    del phij
                results.append((i_label, j, e_sum))

        return _build_energy_matrix(results, label_to_rho)

    def plot_energy_matrix(self, matrix, rho_labels, phi_indices):
        """Heatmap of the density-labeled energy matrix."""
        z = np.log10(np.maximum(matrix, 1e-30))
        fig = go.Figure(data=go.Heatmap(
            z=z,
            x=phi_indices,
            y=np.log10(rho_labels),
            colorscale="Viridis",
            colorbar=dict(title="log10(Total Energy)"),
        ))
        fig.update_layout(
            title=f"{self.name} — Energy matrix",
            template="plotly_white",
            xaxis_title="Phi-map scale index",
            yaxis_title=f"log10(Density bin center [g/cm{'³' if self._mass_dim == 3 else '²'}])",
            width=900,
            height=700,
        )
        return fig

    def show(self):
        """Plotly figures are returned by plotting methods; call fig.show()."""
        return None

    # ── Internal cache I/O ─────────────────────────────────────────

    def _peek_metadata(self):
        """Read cache metadata without mutating this analyzer."""
        try:
            with np.load(self.cache_path, allow_pickle=True) as f:
                if "_metadata" not in f:
                    return {}
                return json.loads(f["_metadata"].item())
        except Exception:
            return {}

    def _cache_matches_input(self, meta):
        cached_shape = meta.get("input_shape") or meta.get("shape")
        if list(self._input_shape) != list(cached_shape or []):
            return False
        if meta.get("mode") != self.mode:
            return False
        if meta.get("_mass_dim", self._mass_dim) != self._mass_dim:
            return False
        if not np.isclose(float(meta.get("dx", self.dx)), float(self.dx)):
            return False
        if not np.isclose(float(meta.get("rho_unit", self.rho_unit)), float(self.rho_unit)):
            return False
        if not np.isclose(float(meta.get("G", self.G)), float(self.G)):
            return False
        if meta.get("cache_layout") != "per_channel_v1":
            return False
        if meta.get("spectrum_layout") != _SPECTRUM_LAYOUT:
            return False
        return True

    def _clear_channel_cache(self, scaledir):
        """Remove generated per-channel files for this analyzer name."""
        if not os.path.isdir(scaledir):
            return
        for filename in os.listdir(scaledir):
            if filename.startswith(("phi_", "energy_")) and filename.endswith(".npy"):
                os.remove(os.path.join(scaledir, filename))

    def _save_cache(self, phis, energies):
        arrays = {
            "scales": self.scales,
            "log_k": self.log_k,
            "spectrum": self.spectrum,
            "correlations": self.correlations,
        }
        if phis is not None:
            arrays["phis"] = phis
        if energies is not None:
            arrays["energies"] = energies
        if self._n_pixels_per_ring is not None:
            arrays["n_pixels_per_ring"] = self._n_pixels_per_ring

        meta = {
            "name": self.name,
            "modes": self.modes,
            "log_base": self.log_base,
            "dx": self.dx,
            "rho_unit": self.rho_unit,
            "G": self.G,
            "mode": self.mode,
            "_mass_dim": self._mass_dim,
            "_slice_z": self._slice_z,
            "_img_sum": self._img_sum,
            "timestamp": time.time(),
            "shape": list(phis.shape[1:]) if phis is not None else list(energies.shape[1:]),
            "input_shape": list(self._input_shape),
            "cache_layout": "legacy_npz_arrays",
            "spectrum_layout": _SPECTRUM_LAYOUT,
        }
        arrays["_metadata"] = np.array([json.dumps(meta)])

        np.savez_compressed(self.cache_path, **arrays)

    def _save_cache_from_files(self, phi_paths, energy_paths):
        """Record per‑scale file paths. Files already in place."""
        sample = np.load((phi_paths or energy_paths)[0])
        shape_2d = list(sample.shape) if sample.ndim == 2 else list(sample.shape[-2:])
        is_3d = sample.ndim == 3
        del sample

        for kind, paths in [("phi", phi_paths), ("energy", energy_paths)]:
            if paths:
                setattr(self, f"_{kind}_paths", list(paths))

        meta = {
            "name": self.name,
            "modes": self.modes,
            "log_base": self.log_base,
            "dx": self.dx,
            "rho_unit": self.rho_unit,
            "G": self.G,
            "mode": self.mode,
            "_mass_dim": self._mass_dim,
            "_slice_z": self._slice_z,
            "_img_sum": self._img_sum,
            "shape": shape_2d,
            "input_shape": list(self._input_shape),
            "is_3d": is_3d,
            "cache_layout": "per_channel_v1",
            "spectrum_layout": _SPECTRUM_LAYOUT,
            "timestamp": time.time(),
        }
        arrays = {
            "scales": self.scales,
            "log_k": self.log_k,
            "spectrum": self.spectrum,
            "correlations": self.correlations,
            "_metadata": np.array([json.dumps(meta)]),
        }
        if self._n_pixels_per_ring is not None:
            arrays["n_pixels_per_ring"] = self._n_pixels_per_ring

        # Paths to per‑scale files (just strings, negligible RAM)
        for kind in ["phi", "energy"]:
            p = getattr(self, f"_{kind}_paths", None)
            if p:
                arrays[f"{kind}_paths"] = np.array(p)

        np.savez_compressed(self.cache_path, **arrays)

    def _load_metadata(self):
        """Load only metadata from cache (small, fast)."""
        with np.load(self.cache_path, allow_pickle=True) as f:
            meta = json.loads(f["_metadata"].item())
            self.modes = meta["modes"]
            self.log_base = meta["log_base"]
            self.scales = f["scales"]
            self._n_pixels_per_ring = f.get("n_pixels_per_ring", None)
            # Restore physical unit params
            self.dx = meta.get("dx", 1.0)
            self.rho_unit = meta.get("rho_unit", 1.0)
            self.G = meta.get("G", _CGS_G)
            self.mode = meta.get("mode", "auto")
            self._mass_dim = meta.get("_mass_dim", 2)
            self._slice_z = meta.get("_slice_z", None)
            self._mode_used = self.mode
            self._phi_paths = list(f["phi_paths"]) if "phi_paths" in f else None
            self._energy_paths = list(f["energy_paths"]) if "energy_paths" in f else None
            self._img_sum = meta.get("_img_sum", None)

    def _load_arrays(self):
        """Load all cached arrays into RAM on demand."""
        if not os.path.exists(self.cache_path):
            raise FileNotFoundError(f"Cache not found: {self.cache_path}")

        with np.load(self.cache_path, allow_pickle=True) as f:
            # Restore metadata (ensures units survive even if re-loaded from new instance)
            meta = json.loads(f["_metadata"].item())
            self.modes = meta["modes"]
            self.log_base = meta["log_base"]
            self.dx = meta.get("dx", 1.0)
            self.rho_unit = meta.get("rho_unit", 1.0)
            self.G = meta.get("G", _CGS_G)
            self.mode = meta.get("mode", "auto")
            self._mass_dim = meta.get("_mass_dim", 2)
            self._slice_z = meta.get("_slice_z", None)
            self._mode_used = self.mode

            self.scales = f["scales"]
            self.log_k = f["log_k"]
            self.spectrum = f["spectrum"]
            self.correlations = f["correlations"]
            self._n_pixels_per_ring = f.get("n_pixels_per_ring", None)

            # Restore full arrays if stored, else load from per‑scale files
            self._phis = f.get("phis", None)
            self._energies = f.get("energies", None)
            self._phi_paths = list(f["phi_paths"]) if "phi_paths" in f else None
            self._energy_paths = list(f["energy_paths"]) if "energy_paths" in f else None

        self.computed = True

    def _get_scale(self, kind, i):
        """Return a single phi or energy scale. Loads from disk if needed."""
        key = f"_{kind}_paths"
        paths = getattr(self, key, None)
        if paths and i < len(paths):
            return np.load(paths[i])
        arr = self._phis if kind == "phi" else self._energies
        if arr is not None and i < len(arr):
            return arr[i]
        raise IndexError(f"No {kind} at scale {i}")


    def plot_energy_pdf(self, e_bins=60):
        """2D heatmap: scale (R) vs energy per pixel, color = log10(PDF).

        Each column = one phi scale, each row = energy bin.
        Fixed shared energy bins across all scales.
        """
        self._load_arrays()

        n_scales = (len(self._energy_paths) if self._energy_paths
                    else len(self._energies) if self._energies is not None else 0)
        if n_scales == 0:
            raise RuntimeError("No energy maps available.")

        # Shared energy bin edges from all scales
        all_pos = []
        for i in range(n_scales):
            e_i = self._get_scale("energy", i)
            pos = e_i[e_i > 0]
            if len(pos) > 0:
                all_pos.append(np.log10(pos))
            del e_i
        if not all_pos:
            raise RuntimeError("No positive energy pixels.")
        e_min = min(a.min() for a in all_pos)
        e_max = max(a.max() for a in all_pos)
        e_edges = np.linspace(e_min, e_max, e_bins + 1)
        e_centers = (e_edges[:-1] + e_edges[1:]) / 2

        # Build matrix: rows = energy bins, cols = scales
        pdf_matrix = np.zeros((e_bins, n_scales))
        for i in range(n_scales):
            e_i = self._get_scale("energy", i)
            pos = e_i[e_i > 0]
            if len(pos) < 10:
                del e_i
                continue
            counts, _ = np.histogram(np.log10(pos), bins=e_edges)
            pdf_matrix[:, i] = counts / (counts.sum() * np.diff(e_edges))
            del e_i, pos

        r_phys = self.scales * self.dx

        fig = go.Figure(data=go.Heatmap(
            z=np.log10(np.maximum(pdf_matrix, 1e-30)),
            x=r_phys,
            y=e_centers,
            colorscale="Viridis",
            colorbar=dict(title="log10(PDF)"),
        ))
        fig.update_layout(
            title=f"{self.name} — Energy PDF (scale vs energy)",
            template="plotly_white",
            xaxis=dict(title="Scale R [cm]", type="log"),
            yaxis=dict(title="log10(Energy per pixel [erg])"),
            width=800,
            height=600,
        )
        return fig


# ── Module-level helpers ──────────────────────────────────────────

def _label_regions(s_image, thresholds):
    """Label pixels by density bin (1-indexed)."""
    labeled = np.zeros_like(s_image, dtype=np.int32)
    for i in range(len(thresholds) - 1):
        if i == len(thresholds) - 2:
            cond = (s_image >= thresholds[i]) & (s_image <= thresholds[i + 1])
        else:
            cond = (s_image >= thresholds[i]) & (s_image < thresholds[i + 1])
        labeled = np.where(cond, i + 1, labeled)
    return labeled


def _build_energy_matrix(results, label_to_rho=None):
    """Convert list of (i_label, j_index, total_energy) to a 2D matrix.

    Returns (matrix, rho_values, phi_indices) where rho_values are the
    actual density bin centres if label_to_rho is provided, else label indices.
    """
    if not results:
        return np.array([]), np.array([]), np.array([])
    raw_labels = np.unique([r[0] for r in results])
    phi_indices = np.unique([r[1] for r in results])
    raw_labels.sort()
    phi_indices.sort()

    matrix = np.zeros((len(raw_labels), len(phi_indices)))
    for i_label, j_index, e_sum in results:
        ri = np.searchsorted(raw_labels, i_label)
        ci = np.searchsorted(phi_indices, j_index)
        matrix[ri, ci] = e_sum

    if label_to_rho is not None:
        rho_values = np.array([label_to_rho.get(l, float(l)) for l in raw_labels])
    else:
        rho_values = raw_labels.astype(float)

    return matrix, rho_values, phi_indices


def weighted_pearson_matrix(matrix, percentile=50):
    """Weighted Pearson correlation of a 2D energy matrix.

    Uses a relative threshold: only the top ``percentile``% of
    non-zero cells are included (by value).
    """
    w = matrix.copy()
    w_flat = w[w > 0]
    if len(w_flat) == 0:
        return np.nan
    threshold = np.percentile(w_flat, 100 - percentile)
    mask = w > threshold
    y, x = np.indices(matrix.shape)
    x, y, w = x[mask], y[mask], w[mask]
    if len(w) < 2:
        return np.nan
    mx = np.average(x, weights=w)
    my = np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    sx = np.sqrt(np.average((x - mx) ** 2, weights=w))
    sy = np.sqrt(np.average((y - my) ** 2, weights=w))
    return cov / (sx * sy)

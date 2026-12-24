import numpy as np
from scipy.stats import linregress
from .physics import compute_multiscale
from .geometry import get_distance_maps, get_bins
from ..utils.math_helpers import pad_to_odd_cube


def calculate_power_spectrum(image, log_base=2.0**0.3, total_E=None, r_edges=None):
    """Compute power spectrum P(k) from energy-per-scale totals.

    If total_E and r_edges are provided (from a prior convolution), the
    redundant compute_multiscale call is skipped.
    """
    if total_E is None:
        # G=1.0 keeps energy raw (dimensionless); physical scaling applied by caller
        energies, scales = compute_multiscale(image, mode='energy', log_base=log_base,
                                              dx=1.0, rho_unit=1.0, G=1.0)
        total_E = np.array([np.sum(m) for m in energies])
        scales = scales
    else:
        total_E = np.asarray(total_E, dtype=np.float64)
        scales = None  # unused in this path — only r_edges matters

    if r_edges is None:
        padded = pad_to_odd_cube(image)
        dist_map, _ = get_distance_maps(padded.shape)
        r_edges = get_bins(padded.shape, log_base=log_base)
    else:
        padded = pad_to_odd_cube(image)
        dist_map, _ = get_distance_maps(padded.shape)
    n_shells = min(len(total_E), len(r_edges) - 1)
    inner = r_edges[:n_shells]
    outer = r_edges[1:n_shells + 1]
    shell_counts = np.array([
        np.count_nonzero((dist_map > inner[i]) & (dist_map <= outer[i]))
        for i in range(n_shells)
    ])

    valid = (inner > 0) & (outer > inner) & (shell_counts > 0) & np.isfinite(total_E[:n_shells])
    log_inner_k = np.log10(1.0 / inner[valid])
    log_outer_k = np.log10(1.0 / outer[valid])
    d_log_k = np.abs(log_outer_k - log_inner_k)
    log_k = (log_inner_k + log_outer_k) / 2.0
    spectrum = total_E[:n_shells][valid] / d_log_k
    order = np.argsort(log_k)
    return log_k[order], spectrum[order]

def fit_power_spectrum(log_k, spectrum, fit_range=(0, None)):
    """
    Fit a power law P(k) ∝ k^α via linear regression on log-log data.

    Parameters
    ----------
    log_k : np.ndarray
        log10(k) values.
    spectrum : np.ndarray
        Power density values.
    fit_range : tuple | None
        (i_start, i_end) index range.  Default ``(0, None)`` fits all
        valid (non-zero) bins.  Pass ``None`` for the full array.

    Returns
    -------
    slope : float
        Spectral index α.
    intercept : float
        log10(P) = α · log10(k) + intercept.
    r_value : float
        Correlation coefficient.
    """
    if fit_range is not None:
        i, j = fit_range
        log_k_fit = log_k[i:j].copy()
        spec_fit = spectrum[i:j].copy()
    else:
        log_k_fit = log_k.copy()
        spec_fit = spectrum.copy()

    # Exclude empty-ring bins (zero / negative power)
    ok = spec_fit > 0
    log_k_fit = log_k_fit[ok]
    spec_fit = spec_fit[ok]

    if len(spec_fit) < 2:
        return np.nan, np.nan, np.nan

    log_p_fit = np.log10(spec_fit)
    result = linregress(log_k_fit, log_p_fit)
    return result.slope, result.intercept, result.rvalue


def weighted_pearson(matrix, mask_energy=1e-3):
    """Weighted Pearson correlation across the first two spatial axes.

    For 3D cubes this treats the leading two coordinates as the spatial
    coordinates and lets all remaining axes contribute to the weights. This
    preserves the old 2D behavior while avoiding crashes on full 3D maps.
    """
    arr = np.asarray(matrix)
    if arr.ndim < 2:
        return np.nan

    coords = np.indices(arr.shape)
    mask = arr > mask_energy
    if np.count_nonzero(mask) < 2:
        return np.nan

    x = coords[1][mask]
    y = coords[0][mask]
    w = arr[mask]
    if np.sum(w) <= 0:
        return np.nan

    mx = np.average(x, weights=w)
    my = np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    sx = np.sqrt(np.average((x - mx) ** 2, weights=w))
    sy = np.sqrt(np.average((y - my) ** 2, weights=w))
    if sx == 0 or sy == 0:
        return np.nan
    return cov / (sx * sy)

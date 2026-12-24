import numpy as np
import os
import time
import gc

from src.utils.math_helpers import pad_to_odd_cube, unpad_from_odd_cube
from .geometry import get_distance_maps, get_bins


def compute_multiscale(image, mode='energy', log_base=2.0, verbose=False, cache_dir=None,
                       dx=1.0, rho_unit=1.0, G=6.67430e-8):
    """
    Unified engine for Multiscale Analysis via Fourier convolution.

    Uses PyTorch MPS (Apple Silicon GPU) when available; falls back to CPU.
    Modes: 'dist' (rings), 'phi' (potential), 'energy' (rho*phi).

    All .npy saves are in CGS physical units:
      phi   → cm²/s²   (G · ρ_unit · dx^(ndim-1) · phi_raw)
      energy → erg      (G · ρ_unit² · dx^(2·ndim-1) · energy_raw)

    Parameters
    ----------
    image : np.ndarray
        2D or 3D density field.
    mode : str
        One of 'dist', 'phi', 'energy'.
    log_base : float
        Multiplicative step between consecutive ring radii.
    verbose : bool
        Print per-scale timing.
    cache_dir : str or None
        If set, each scale is saved as a separate ``.npy`` file and a list of
        paths is returned instead of in-memory arrays.  Saves RAM for 3D cubes.
    dx : float
        Pixel spacing in cm.  Default 1.0 (dimensionless mode).
    rho_unit : float
        Conversion from pixel value to physical density (g/cm² or g/cm³).
    G : float
        Gravitational constant in CGS (6.67430e-8 cm³ g⁻¹ s⁻²).

    Returns
    -------
    results : list of np.ndarray or list of str
        Per-scale maps (arrays) or file paths when *cache_dir* is set.
    scales : np.ndarray
        Outer radius of each scale bin.
    """
    if mode not in ("dist", "phi", "energy"):
        raise ValueError(f"mode must be 'dist', 'phi', or 'energy', got {mode!r}")

    # --- Device selection --------------------------------------------------
    try:
        import torch
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            if verbose:
                print("    [MPS] Using Apple Silicon GPU")
        else:
            device = torch.device("cpu")
            if verbose:
                print("    [CPU] MPS not available, using CPU")
    except ImportError:
        torch = None
        device = None
        if verbose:
            print("    [CPU] PyTorch not installed, falling back to SciPy")
        return _compute_multiscale_scipy(image, mode, log_base, cache_dir=cache_dir,
                                          dx=dx, rho_unit=rho_unit, G=G)

    # --- Pad & move to device ----------------------------------------------
    image_f32 = image.astype(np.float32)
    padded_np = pad_to_odd_cube(image_f32)
    padded = torch.from_numpy(padded_np).to(device)

    if verbose:
        print(f"    [{device.type.upper()}] FFT-ing density field ({padded.shape})...")
    try:
        img_fft = torch.fft.fftn(padded)
    except RuntimeError as exc:
        if device.type != "mps":
            raise
        if verbose:
            print(f"    [MPS] FFT failed ({exc}); retrying on CPU")
        device = torch.device("cpu")
        padded = padded.cpu()
        img_fft = torch.fft.fftn(padded)

    # Distance maps (built on CPU, then moved — small relative to cube)
    dist_map_np, inv_dist_map_np = get_distance_maps(padded_np.shape)
    dist_map = torch.from_numpy(dist_map_np.astype(np.float32)).to(device)
    inv_dist_map = torch.from_numpy(inv_dist_map_np.astype(np.float32)).to(device)

    bins = get_bins(padded_np.shape, log_base=log_base)
    n_scales = len(bins) - 1

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    results = []           # paths (str) when cache_dir else arrays

    for i in range(n_scales):
        # --- Resume: skip if already cached ---------------------------------
        if cache_dir:
            path = os.path.join(cache_dir, f"{mode}_{i:03d}.npy")
            if os.path.exists(path):
                if verbose:
                    print(f"      Scale {i + 1}/{n_scales} (R={bins[i + 1]:.1f}) (cached)")
                results.append(path)
                continue

        t0 = time.time()

        # --- Build spherical shell kernel on device ------------------------
        mask = (dist_map > bins[i]) & (dist_map <= bins[i + 1])
        kernel = mask.float()
        if mode in ('phi', 'energy'):
            kernel *= inv_dist_map

        # --- Fourier convolution -------------------------------------------
        kernel_fft = torch.fft.fftn(torch.fft.ifftshift(kernel))
        conv_fft = img_fft * kernel_fft
        conv = torch.real(torch.fft.ifftn(conv_fft))

        # Free GPU intermediates immediately
        del kernel, kernel_fft, conv_fft

        # --- Move to CPU, unpad --------------------------------------------
        conv_cpu = conv.cpu().numpy()
        del conv

        out = unpad_from_odd_cube(conv_cpu, image.shape)

        # --- CGS physical scaling (all .npy saves are CGS) ------------------
        ndim = image.ndim
        if mode == 'phi':
            out *= G * rho_unit * dx ** (ndim - 1)          # → cm²/s²
        elif mode == 'energy':
            out *= image_f32
            out *= G * rho_unit ** 2 * dx ** (2 * ndim - 1)  # → erg

        # --- Store ----------------------------------------------------------
        if cache_dir:
            path = os.path.join(cache_dir, f"{mode}_{i:03d}.npy")
            np.save(path, out.astype(np.float32))
            results.append(path)
            del out
        else:
            results.append(out)

        if verbose:
            dt = time.time() - t0
            print(f"      Scale {i + 1}/{n_scales} (R={bins[i + 1]:.1f}) in {dt:.2f}s")

        # Explicit GC for 3D cubes
        gc.collect()

    # --- Cleanup -----------------------------------------------------------
    del img_fft, dist_map, inv_dist_map, padded
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()

    return results, bins[1:]


def _compute_multiscale_scipy(image, mode='energy', log_base=2.0, cache_dir=None,
                              dx=1.0, rho_unit=1.0, G=6.67430e-8):
    """Fallback: original SciPy-based convolution.  All saves in CGS."""
    from scipy.signal import convolve

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    padded = pad_to_odd_cube(image)
    dist_map, inv_dist_map = get_distance_maps(padded.shape)
    bins = get_bins(padded.shape, log_base=log_base)

    results = []
    for i in range(len(bins) - 1):
        if cache_dir:
            path = os.path.join(cache_dir, f"{mode}_{i:03d}.npy")
            if os.path.exists(path):
                results.append(path)
                continue

        mask = (dist_map > bins[i]) & (dist_map <= bins[i + 1])
        kernel = mask.astype(float)
        if mode in ('phi', 'energy'):
            kernel *= inv_dist_map

        conv = convolve(padded, kernel, mode='same', method='auto')
        out = unpad_from_odd_cube(conv, image.shape)

        ndim = image.ndim
        if mode == 'phi':
            out *= G * rho_unit * dx ** (ndim - 1)          # → cm²/s²
        elif mode == 'energy':
            out *= image
            out *= G * rho_unit ** 2 * dx ** (2 * ndim - 1)  # → erg

        if cache_dir:
            np.save(path, out.astype(np.float32))
            results.append(path)
        else:
            results.append(out)
    return results, bins[1:]

import numpy as np

def get_distance_maps(shape):
    """Generates Euclidean and Inverse distance maps."""
    coords = np.indices(shape)
    center = np.array([(s - 1) / 2.0 for s in shape]).reshape((-1,) + (1,) * len(shape))
    dist = np.sqrt(np.sum((coords - center)**2, axis=0))
    inv_dist = 1.0 / (dist + 1e-6)
    inv_dist[tuple((s - 1) // 2 for s in shape)] = 0
    return dist, inv_dist

def get_bins(shape, log_base=2.0, max_scale=None):
    """Generates logarithmic ring boundaries."""
    max_possible = np.linalg.norm((np.array(shape) - 1) / 2.0)
    limit = 0.5 * max(shape) if max_scale is None else max_scale
    effective_max = min(limit, max_possible)
    radii = [1.0]
    while radii[-1] < effective_max: radii.append(radii[-1] * log_base)
    radii[-1] = effective_max
    return np.array([0] + radii)

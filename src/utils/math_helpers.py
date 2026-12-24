import numpy as np

def clean_data(data):
    """Handles FITS NaNs and ensures float types."""
    return np.nan_to_num(data.astype(float), nan=0.0)

def pad_to_odd_cube(cube, f_pad=1.0):
    shape = cube.shape
    max_dim = int(max(shape) * f_pad)
    if max_dim % 2 == 0: max_dim += 1
    pad_width = [((max_dim-d)//2, max_dim-d-(max_dim-d)//2) for d in shape]
    return np.pad(cube, pad_width, mode='constant', constant_values=0)

def unpad_from_odd_cube(padded_cube, original_shape):
    max_dim = padded_cube.shape[0]
    slicing = [slice((max_dim-d)//2, (max_dim-d)//2 + d) for d in original_shape]
    return padded_cube[tuple(slicing)]



"""Area-preserving mask downsizing (fractional occupancy per target voxel).

The historical path (order-0 resample, then nearest-neighbour resize in
`geometry.align_masks`) point-samples and can drop thin structures; it is left
unchanged so archived artifacts stay reproducible. This module is additive.
"""
from __future__ import annotations

import numpy as np


def _overlap_matrix(n_source: int, n_target: int) -> np.ndarray:
    """A[i, j] = fraction of target cell i covered by source voxel j (rows sum to 1)."""
    edges_t = np.linspace(0.0, n_source, n_target + 1)
    lo = np.maximum(edges_t[:-1, None], np.arange(n_source)[None, :])
    hi = np.minimum(edges_t[1:, None], np.arange(1, n_source + 1)[None, :])
    return np.clip(hi - lo, 0.0, None) / (n_source / n_target)


def occupancy_downsize(mask: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Fraction in [0, 1] of each target voxel occupied by foreground.

    Exact box overlap, so any ratio works. Volume is conserved:
    out.sum() * prod(source_shape / size) == (mask > 0).sum().
    """
    out = (np.asarray(mask) > 0).astype(np.float64)
    if out.ndim != 3 or len(size) != 3:
        raise ValueError("expected a 3D mask and a 3-tuple target size")
    if any(t <= 0 or t > s for t, s in zip(size, out.shape)):
        raise ValueError("target size must satisfy 0 < target <= source on every axis")
    for axis, (s, t) in enumerate(zip(out.shape, size)):
        out = np.moveaxis(np.tensordot(_overlap_matrix(s, t), out, axes=(1, axis)), 0, axis)
    return out

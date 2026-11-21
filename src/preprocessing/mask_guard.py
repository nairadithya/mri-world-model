"""Fail-loudly checks that a mask's header places it on its reference image.

Some LUMIERE DeepBraTumIA native masks store permuted array axes (for example
shape (160, 256, 256) against a (256, 256, 160) CT1) and rely on the NIfTI
affine to place them. That is valid when every consumer maps by affine; this
guard verifies the affine actually lands the mask foreground on the image
support, and raises otherwise. It never permutes or reorients anything.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


class MaskGeometryError(ValueError):
    """The mask header does not place the mask on its reference image."""


def check_mask_on_image(mask_path: str | Path, image_path: str | Path, *,
                        label: int | None = None, min_inside: float = 0.95) -> dict:
    """Return a report dict, or raise MaskGeometryError.

    Every foreground voxel center of the mask (label == `label`, or > 0 when
    label is None) is mapped through the two affines into the image voxel grid.
    The fraction landing inside the image field of view AND on nonzero finite
    image voxels must be at least `min_inside`. A mask with no foreground
    passes (nothing to place) and is reported with fraction None.
    """
    mask, image = nib.load(str(mask_path)), nib.load(str(image_path))
    return check_mask_arrays(np.asanyarray(mask.dataobj), mask.affine,
                             np.asanyarray(image.dataobj), image.affine,
                             label=label, min_inside=min_inside, name=str(mask_path))


def check_mask_arrays(mask: np.ndarray, mask_affine: np.ndarray, image: np.ndarray,
                      image_affine: np.ndarray, *, label: int | None = None,
                      min_inside: float = 0.95, name: str = "mask") -> dict:
    mask_affine, image_affine = np.asarray(mask_affine, float), np.asarray(image_affine, float)
    for what, arr, aff in (("mask", mask, mask_affine), ("image", image, image_affine)):
        if arr.ndim != 3:
            raise MaskGeometryError(f"{name}: {what} is not 3D (shape {arr.shape})")
        if aff.shape != (4, 4) or not np.isfinite(aff).all() or abs(np.linalg.det(aff[:3, :3])) < 1e-12:
            raise MaskGeometryError(f"{name}: {what} affine is missing, non-finite or singular")
    if not np.isfinite(mask).all():
        raise MaskGeometryError(f"{name}: nonfinite mask values")
    foreground = (mask > 0) if label is None else (mask == label)
    permuted = sorted(mask.shape) == sorted(image.shape) and tuple(mask.shape) != tuple(image.shape)
    report = {"mask_shape": list(mask.shape), "image_shape": list(image.shape),
              "axes_permuted_vs_image": bool(permuted), "foreground_voxels": int(foreground.sum()),
              "fraction_on_image_support": None}
    ijk = np.argwhere(foreground)
    if len(ijk) == 0:
        return report
    to_image = np.linalg.solve(image_affine, mask_affine)
    vox = np.rint(nib.affines.apply_affine(to_image, ijk)).astype(np.int64)
    in_fov = ((vox >= 0) & (vox < np.asarray(image.shape))).all(axis=1)
    on_support = np.zeros(len(ijk), dtype=bool)
    v = image[tuple(vox[in_fov].T)]
    on_support[in_fov] = np.isfinite(v) & (v != 0)
    fraction = float(on_support.mean())
    report["fraction_on_image_support"] = fraction
    if fraction < min_inside:
        raise MaskGeometryError(
            f"{name}: only {fraction:.3f} of mask foreground lands on the image support "
            f"(< {min_inside}); mask shape {mask.shape} vs image shape {image.shape}; "
            f"the header affine does not place this mask on the image")
    return report

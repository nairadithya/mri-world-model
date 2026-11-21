import unittest

import numpy as np

from src.preprocessing.mask_guard import MaskGeometryError, check_mask_arrays
from src.preprocessing.mask_resize import occupancy_downsize


def _scene():
    image = np.zeros((20, 24, 12), np.float32)
    image[2:8, 3:20, 4:10] = 1.0  # asymmetric brain blob
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    mask = np.zeros_like(image)
    mask[6:8, 14:19, 4:6] = 1
    return image, affine, mask


def _permute(mask, affine, perm):
    """Store mask with axes permuted; the affine accounts for it."""
    arr = np.transpose(mask, perm)
    p = np.zeros((4, 4)); p[3, 3] = 1
    for new_axis, old_axis in enumerate(perm):
        p[old_axis, new_axis] = 1  # new voxel axis -> old voxel axis
    return arr, affine @ p


class MaskGuardTest(unittest.TestCase):
    def test_permuted_axes_with_correct_affine_passes(self):
        image, aff, mask = _scene()
        arr, maff = _permute(mask, aff, (2, 0, 1))
        self.assertNotEqual(arr.shape, image.shape)
        rep = check_mask_arrays(arr, maff, image, aff)
        self.assertTrue(rep["axes_permuted_vs_image"])
        self.assertEqual(rep["fraction_on_image_support"], 1.0)

    def test_permuted_array_with_wrong_affine_fails(self):
        image, aff, mask = _scene()
        arr, _ = _permute(mask, aff, (2, 0, 1))
        with self.assertRaises(MaskGeometryError):
            check_mask_arrays(arr, aff, image, aff)  # affine ignores the permutation

    def test_mask_outside_brain_fails(self):
        image, aff, _ = _scene()
        mask = np.zeros_like(image); mask[15:18, 1:3, 1:3] = 1
        with self.assertRaises(MaskGeometryError):
            check_mask_arrays(mask, aff, image, aff)

    def test_nonfinite_and_singular_rejected(self):
        image, aff, mask = _scene()
        bad = mask.copy(); bad[0, 0, 0] = np.nan
        with self.assertRaises(MaskGeometryError):
            check_mask_arrays(bad, aff, image, aff)
        with self.assertRaises(MaskGeometryError):
            check_mask_arrays(mask, np.zeros((4, 4)), image, aff)

    def test_label_selection_and_empty_mask(self):
        image, aff, mask = _scene()
        self.assertIsNone(check_mask_arrays(mask * 0, aff, image, aff)["fraction_on_image_support"])
        lab = mask * 2
        self.assertEqual(check_mask_arrays(lab, aff, image, aff, label=2)["foreground_voxels"], int(mask.sum()))


class OccupancyDownsizeTest(unittest.TestCase):
    def test_conserves_volume_and_keeps_thin_rim(self):
        m = np.zeros((16, 16, 16), np.uint8)
        m[7, 2:14, 2:14] = 1  # one-voxel-thick slab
        out = occupancy_downsize(m, (4, 4, 4))
        self.assertAlmostEqual(out.sum() * 4 ** 3, m.sum(), places=6)
        self.assertTrue(out.max() <= 1.0 and out.min() >= 0.0)
        nn = m[2::4, 2::4, 2::4]  # nearest-neighbour point sampling misses the slab at x=7? 2,6,10,14
        self.assertEqual(nn.sum(), 0)
        self.assertGreater(out.sum(), 0)

    def test_non_integer_ratio_conserves(self):
        rng = np.random.default_rng(0)
        m = (rng.random((13, 10, 9)) > 0.7).astype(np.uint8)
        out = occupancy_downsize(m, (5, 4, 3))
        self.assertAlmostEqual(out.sum() * (13 / 5) * (10 / 4) * (9 / 3), m.sum(), places=6)


if __name__ == "__main__":
    unittest.main()

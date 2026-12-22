"""Regression tests for image preprocessing."""

import unittest

import numpy as np

from neuron_proofreader.utils import img_util


class TestImageUtils(unittest.TestCase):
    """Check clipped intensity normalization and mask borders."""

    def test_clipped_histogram(self):
        """Match interpolated percentiles even with a saturated bright tail."""
        for values in ([0, 10, 23, 499, 65535], [0, 0], [501, 65535]):
            img = np.array(values, dtype=np.uint16)
            expected = img_util.normalize(np.minimum(img, 500), (10, 85))
            actual = img_util.normalize_lut(img, 500, (10, 85))
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_mask_kernel_does_not_wrap(self):
        """An even kernel centered on the lower border must not wrap."""
        img = np.zeros((5, 5, 5))
        img_util.annotate_voxels(img, [(0, 2, 2), (2, 2, 2)], kernel_size=2)
        self.assertEqual(img.sum(), 8)
        self.assertFalse(img[-1].any())

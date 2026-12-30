import unittest

import numpy as np

from semantic_otfs.metrics import compute_esnr, compute_nmse, compute_papr, compute_psnr


class MetricsTest(unittest.TestCase):
    def test_perfect_image_psnr_is_infinite(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        self.assertTrue(np.isinf(compute_psnr(image, image)))

    def test_esnr_matches_known_noise(self):
        reference = np.ones(8, dtype=np.complex64)
        estimate = reference + np.full(8, 0.1, dtype=np.complex64)
        self.assertAlmostEqual(compute_esnr(reference, estimate), 20.0, places=5)

    def test_nmse_and_papr(self):
        reference = np.ones(4, dtype=np.complex64)
        estimate = np.zeros(4, dtype=np.complex64)
        self.assertAlmostEqual(compute_nmse(reference, estimate), 0.0, places=6)
        self.assertAlmostEqual(compute_papr(reference), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()

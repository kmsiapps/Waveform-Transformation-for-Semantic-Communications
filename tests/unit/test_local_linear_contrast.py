import unittest

import numpy as np

from semantic_otfs.statistics import (
    bootstrap_local_linear_contrasts,
    local_linear_predict,
)


class LocalLinearContrastTest(unittest.TestCase):
    def test_fixed_bandwidth_fit_handles_nonuniform_x(self):
        x = np.asarray([0.0, 0.1, 0.15, 0.4, 0.8, 1.4, 1.5])
        y = 2.0 + 3.0 * x
        actual = local_linear_predict(x, y, np.asarray([0.5, 1.0]), 0.8)
        np.testing.assert_allclose(actual, [3.5, 5.0], rtol=1e-12, atol=1e-12)

    def test_paired_bootstrap_recovers_known_method_offset(self):
        rng = np.random.default_rng(5)
        trials = 240
        raw_x = rng.uniform(-1.0, 1.0, trials)
        method_x = rng.uniform(-1.0, 1.0, trials)
        shared = rng.normal(0.0, 0.03, trials)
        raw_y = 10.0 + 0.7 * raw_x + shared
        method_y = 10.25 + 0.7 * method_x + shared
        result = bootstrap_local_linear_contrasts(
            {"raw": (raw_x, raw_y), "method": (method_x, method_y)},
            np.linspace(-0.5, 0.5, 11),
            0.75,
            repetitions=200,
            seed=9,
            device="cpu",
            minimum_effective_samples=20,
        )
        np.testing.assert_allclose(result["contrast"][0], 0.25, atol=0.02)
        self.assertTrue(np.all(result["pointwise_lower"][0] > 0.0))

    def test_pre_registered_nonreference_contrast(self):
        rng = np.random.default_rng(3)
        x = np.linspace(8.0, 12.0, 120)
        common = rng.normal(scale=0.03, size=x.size)
        arrays = {
            "raw": (x, 20.0 + x + common),
            "P": (x, 20.2 + x + common),
            "U": (x, 20.7 + x + common),
        }
        result = bootstrap_local_linear_contrasts(
            arrays,
            np.linspace(9.0, 11.0, 7),
            1.1,
            repetitions=100,
            seed=5,
            device="cpu",
            minimum_effective_samples=10,
            contrasts=(("U", "P"),),
        )
        self.assertEqual(result["contrast_names"], ("U-P",))
        self.assertTrue(np.allclose(result["contrast"], 0.5, atol=1e-5))
        self.assertIn("U", result["prediction_lower"])

    def test_cluster_bootstrap_resamples_whole_images(self):
        x = np.tile(np.linspace(-1.0, 1.0, 20), 4)
        clusters = np.repeat(["a", "b", "c", "d"], 20)
        image_offset = np.repeat([0.0, 0.1, -0.1, 0.05], 20)
        arrays = {
            "raw": (x, 10.0 + x + image_offset),
            "method": (x, 10.2 + x + image_offset),
        }
        result = bootstrap_local_linear_contrasts(
            arrays,
            np.linspace(-0.5, 0.5, 5),
            0.8,
            repetitions=100,
            seed=11,
            device="cpu",
            minimum_effective_samples=10,
            cluster_ids=clusters,
        )
        np.testing.assert_allclose(result["contrast"][0], 0.2, atol=1e-10)
        self.assertTrue(np.all(result["pointwise_lower"][0] > 0.0))

    def test_nested_bootstrap_resamples_trials_within_images(self):
        x = np.tile(np.linspace(-1.0, 1.0, 20), 4)
        images = np.repeat(["a", "b", "c", "d"], 20)
        local_trials = np.tile(np.arange(20), 4)
        image_offset = np.repeat([0.0, 0.1, -0.1, 0.05], 20)
        arrays = {
            "raw": (x, 10.0 + x + image_offset),
            "method": (x, 10.2 + x + image_offset),
        }
        result = bootstrap_local_linear_contrasts(
            arrays,
            np.linspace(-0.5, 0.5, 5),
            0.8,
            repetitions=100,
            seed=12,
            device="cpu",
            minimum_effective_samples=10,
            nested_cluster_ids=(images, local_trials),
        )
        np.testing.assert_allclose(result["contrast"][0], 0.2, atol=1e-10)
        self.assertTrue(np.all(result["pointwise_lower"][0] > 0.0))

    def test_stratified_bootstrap_keeps_all_images_and_resamples_trials(self):
        x = np.tile(np.linspace(-1.0, 1.0, 20), 4)
        images = np.repeat(["a", "b", "c", "d"], 20)
        local_trials = np.tile(np.arange(20), 4)
        image_offset = np.repeat([0.0, 0.1, -0.1, 0.05], 20)
        arrays = {
            "raw": (x, 10.0 + x + image_offset),
            "method": (x, 10.2 + x + image_offset),
        }
        result = bootstrap_local_linear_contrasts(
            arrays,
            np.linspace(-0.5, 0.5, 5),
            0.8,
            repetitions=100,
            seed=13,
            device="cpu",
            minimum_effective_samples=10,
            stratified_cluster_ids=(images, local_trials),
        )
        np.testing.assert_allclose(result["contrast"][0], 0.2, atol=1e-10)
        self.assertTrue(np.all(result["pointwise_lower"][0] > 0.0))


if __name__ == "__main__":
    unittest.main()

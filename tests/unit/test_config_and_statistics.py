import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_otfs.experiment import load_experiment_config
from semantic_otfs.statistics import gaussianity_test, mean_confidence_interval


class ConfigAndStatisticsTest(unittest.TestCase):
    def test_minimal_paper_config_has_only_documented_defaults(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "experiment.yaml"
            path.write_text(
                "output: results/test\n"
                "image: 0.png\n"
                "model_snr_db: 10\n"
                "channels: [UMi, UMa]\n"
                "trials: 2\n"
                "device: cuda:2\n",
                encoding="utf-8",
            )
            config = load_experiment_config(path)
        self.assertEqual(config["waveforms"], ["raw", "D", "P", "U", "UP", "DUP"])
        self.assertEqual(config["scs_khz"], 15)
        self.assertEqual(config["snr_db"], [16.5, 27.5])
        self.assertTrue(config["awgn_baseline"])

    def test_unknown_legacy_style_setting_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "experiment.yaml"
            path.write_text(
                "output: results/test\nimage: 0.png\nmodel_snr_db: 10\n"
                "channels: [UMi]\ntrials: 1\nlegacy_mode: true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_experiment_config(path)

    def test_gaussianity_and_confidence_interval(self):
        values = np.random.default_rng(7).normal(size=1000)
        result = gaussianity_test(values)
        mean, half_width = mean_confidence_interval(values)
        self.assertEqual(result["samples"], 1000)
        self.assertTrue(np.isfinite(result["p_value"]))
        self.assertLess(abs(mean), 0.1)
        self.assertGreater(half_width, 0.0)


if __name__ == "__main__":
    unittest.main()

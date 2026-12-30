import unittest
from pathlib import Path

import pandas as pd

from semantic_otfs.studies.jsac_multi_image import (
    _trials,
    jobs,
    load_config,
)
from semantic_otfs.studies.jsac_multi_image_analysis import (
    _bootstrap_global_cubic_contrasts,
    _fixed_pairwise,
)
from semantic_otfs.studies.jsac_new import WAVEFORMS


ROOT = Path(__file__).resolve().parents[2]


class JsacMultiImageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs/paper/jsac_multi_image.yaml")

    def test_job_matrix_covers_every_snr_equalizer_channel(self):
        values = jobs(self.config)
        self.assertEqual(len(values), 3 * 2 * 8)
        self.assertEqual(len(set(values)), len(values))

    def test_waveforms_share_trial_channel_and_noise_seeds(self):
        images = [f"image_{index}.png" for index in range(24)]
        lhs = _trials(self.config, images, 10, "ZF", 15, "UMi", 5, "raw")
        rhs = _trials(self.config, images, 10, "ZF", 60, "UMi", 5, "DUP")
        self.assertEqual(len(lhs), 24 * self.config["trials_per_image_channel_scs"])
        for left, right in zip(lhs, rhs, strict=True):
            self.assertEqual(left.trial_id, right.trial_id)
            self.assertEqual(left.sample_id, right.sample_id)
            self.assertEqual(left.channel_seed, right.channel_seed)
            self.assertEqual(left.noise_seed, right.noise_seed)
        per_image = int(self.config["trials_per_image_channel_scs"])
        self.assertNotEqual(lhs[0].channel_seed, lhs[per_image].channel_seed)

    def test_fixed_pairwise_averages_fixed_image_strata_equally(self):
        rows = []
        for sample_id, trial_count, d_gain in (("a", 2, 1.0), ("b", 4, 3.0)):
            for trial_id in range(trial_count):
                for waveform in WAVEFORMS:
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "channel": "UMi",
                            "scs_khz": 15,
                            "trial_id": trial_id,
                            "waveform": waveform,
                            "esnr": 10.0,
                            "psnr": 30.0 + (d_gain if waveform == "D" else 0.0),
                        }
                    )
        result = _fixed_pairwise(
            pd.DataFrame(rows),
            "psnr",
            (9.5, 10.5),
            100,
            7,
            10,
            "ZF",
            "overall",
            "synthetic",
            "cpu",
        )
        d_vs_raw = next(row for row in result if row["contrast"] == "D-raw")
        self.assertAlmostEqual(d_vs_raw["mean_difference"], 2.0)
        self.assertEqual(d_vs_raw["images"], 2)

    def test_global_cubic_bootstrap_is_smooth_and_paired(self):
        import numpy as np

        x = np.tile(np.linspace(7.0, 13.0, 20), 4)
        strata = np.repeat(["a", "b", "c", "d"], 20)
        trials = np.tile(np.arange(20), 4)
        centered = x - 10.0
        baseline = 30.0 + 0.3 * centered - 0.02 * centered**2 + 0.003 * centered**3
        result = _bootstrap_global_cubic_contrasts(
            {"raw": (x, baseline), "DUP": (x, baseline + 0.25)},
            np.linspace(9.0, 11.0, 21),
            100,
            11,
            "cpu",
            (strata, trials),
            (("DUP", "raw"),),
            fixed_average_ids=strata,
        )
        np.testing.assert_allclose(result["contrast"], 0.25, atol=1e-9)
        self.assertTrue(np.all(result["pointwise_lower"] > 0.0))
        self.assertEqual(result["polynomial_degree"], 3)


if __name__ == "__main__":
    unittest.main()

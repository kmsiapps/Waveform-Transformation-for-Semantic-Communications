import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from semantic_otfs.studies.jsac_analysis import _add_center_zoom_inset


class JsacCurveInsetTest(unittest.TestCase):
    def test_center_zoom_uses_center_esnr_and_bounded_y_span(self):
        curves = pd.DataFrame(
            {
                "waveform": ["raw"] * 3 + ["DUP"] * 3,
                "esnr_db": [9.949999999999998, 10.0, 10.050000000000002] * 2,
                "estimate": [28.0, 28.02, 28.04, 28.05, 28.07, 28.09],
                "ci95_lower": [27.99, 28.01, 28.03, 28.04, 28.06, 28.08],
                "ci95_upper": [28.01, 28.03, 28.05, 28.06, 28.08, 28.10],
                "effective_samples": [100] * 6,
            }
        )
        awgn = pd.DataFrame(
            {
                "esnr_db": [9.949999999999998, 10.0, 10.050000000000002],
                "estimate": [28.1, 28.12, 28.14],
                "effective_samples": [100] * 3,
            }
        )
        figure, axis = plt.subplots()
        inset = _add_center_zoom_inset(
            axis,
            curves,
            awgn,
            ("raw", "DUP"),
            {"model_snr_db": 10},
            "psnr",
        )
        self.assertIsNotNone(inset)
        self.assertAlmostEqual(inset.get_xlim()[0], 9.95)
        self.assertAlmostEqual(inset.get_xlim()[1], 10.05)
        self.assertTrue(
            any(max(line.get_xdata()) >= 10.05 for line in inset.lines)
        )
        self.assertGreaterEqual(inset.get_ylim()[1] - inset.get_ylim()[0], 0.049)
        plt.close(figure)

    def test_large_dup_ofdm_gap_switches_to_up_dup_zoom(self):
        curves = pd.DataFrame(
            {
                "waveform": ["raw"] * 3 + ["UP"] * 3 + ["DUP"] * 3,
                "esnr_db": [9.95, 10.0, 10.05] * 3,
                "estimate": [
                    28.0, 28.02, 28.04,
                    28.65, 28.67, 28.69,
                    28.7, 28.72, 28.74,
                ],
                "ci95_lower": [
                    27.99, 28.01, 28.03,
                    28.64, 28.66, 28.68,
                    28.69, 28.71, 28.73,
                ],
                "ci95_upper": [
                    28.01, 28.03, 28.05,
                    28.66, 28.68, 28.70,
                    28.71, 28.73, 28.75,
                ],
                "effective_samples": [100] * 9,
            }
        )
        awgn = pd.DataFrame(
            {
                "esnr_db": [9.95, 10.0, 10.05],
                "estimate": [28.8, 28.82, 28.84],
                "effective_samples": [100] * 3,
            }
        )
        figure, axis = plt.subplots()
        inset = _add_center_zoom_inset(
            axis,
            curves,
            awgn,
            ("raw", "UP", "DUP"),
            {"model_snr_db": 10},
            "psnr",
        )
        self.assertIsNotNone(inset)
        self.assertEqual(inset.get_title(), "")
        self.assertGreater(inset.get_ylim()[0], 28.6)
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()

import ast
import unittest
from pathlib import Path

import numpy as np

from semantic_otfs.equalization import (
    apply_equalizer,
    equalizer_matrices,
    estimate_channel,
    estimate_noise_variance,
)
from semantic_otfs.waveforms.framing import build_resource_grid
from semantic_otfs.waveforms.numerology import FrameLayout


REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "tests/fixtures/reference_phy.py"
)
NAMES = {
    "estimate_channel",
    "estimate_noise_variance",
    "build_equalizer_matrices",
    "apply_equalizer_matrices",
}


def references():
    source = REFERENCE.read_text(encoding="utf-8")
    selected = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in NAMES
    ]
    import scipy

    namespace = {
        "np": np,
        "scipy": scipy,
        "NUM_SUBFRAME_PER_FRAME": 30,
        "NUM_SLOT_PER_SUBFRAME": 2,
        "NUM_SYMBOLS_PER_SLOT": 7,
        "N_SC": 72,
        "N_PORTS": 2,
        "CHANNEL_EST_FREQ_SMOOTH_SIGMA": 1.2,
        "CHANNEL_EST_TIME_SMOOTH_SIGMA": 0.8,
        "MMSE_SIGMA2_FLOOR": 1e-8,
        "EQUALIZER_MODE": "ZF",
    }
    exec(compile(ast.Module(selected, []), str(REFERENCE), "exec"), namespace)
    return namespace


class EqualizationLegacyEquivalenceTest(unittest.TestCase):
    def test_channel_estimation_and_zf_match(self):
        old = references()
        layout = FrameLayout()
        grid, _, dmrs, dmrs_symbol = build_resource_grid(layout)
        rng = np.random.default_rng(91)
        received = grid + (
            0.01 * rng.normal(size=grid.shape)
            + 0.01j * rng.normal(size=grid.shape)
        ).astype(np.complex64)
        expected_channel = old["estimate_channel"](received, dmrs, dmrs_symbol)
        channel = estimate_channel(received, dmrs, dmrs_symbol, layout)
        np.testing.assert_array_equal(channel, expected_channel)

        expected_matrices = old["build_equalizer_matrices"](
            expected_channel, mode="ZF"
        )
        matrices = equalizer_matrices(channel, mode="ZF", device="numpy")
        np.testing.assert_allclose(matrices, expected_matrices, rtol=2e-5, atol=2e-5)
        actual = apply_equalizer(received, matrices, device="numpy")
        expected = old["apply_equalizer_matrices"](received, expected_matrices)
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)

        self.assertAlmostEqual(
            estimate_noise_variance(received, channel, dmrs, dmrs_symbol, layout),
            old["estimate_noise_variance"](
                received, expected_channel, dmrs, dmrs_symbol
            ),
            places=8,
        )


if __name__ == "__main__":
    unittest.main()

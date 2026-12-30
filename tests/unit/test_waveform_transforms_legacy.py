import ast
import unittest
from pathlib import Path

import numpy as np

from semantic_otfs.waveforms import transforms


REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "tests/fixtures/reference_phy.py"
)
FUNCTIONS = {
    "interleave",
    "interleave_payload_region",
    "apply_sorted_q",
    "nearest_divisor_le_sqrt",
    "dd_to_tf",
    "tf_to_dd",
    "dither_seed",
    "dither_apply",
    "reshape_for_u",
    "apply_u",
    "apply_op_sequence",
}


def load_reference_functions():
    source = REFERENCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS
    ]
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {
        "np": np,
        "N_SC": 72,
        "MOD_MAP": {"DFT_S_OFDM": 0, "OFDM": 1, "SFFT": 2},
    }
    exec(compile(module, str(REFERENCE), "exec"), namespace)
    return namespace


class LegacyTransformEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_reference_functions()

    def test_all_legacy_orders_are_numerically_identical(self):
        rng = np.random.default_rng(20260820)
        symbols = (
            rng.normal(size=144) + 1j * rng.normal(size=144)
        ).astype(np.complex64)
        permutation = rng.permutation(symbols.size).astype(np.int32)
        q_permutation = rng.permutation(symbols.size * 2).astype(np.int32)
        q = {"perm": q_permutation, "latent_side": 12, "latent_channels": 1}
        for order in ("", "D", "P", "U", "DUP", "Q", "DQU"):
            with self.subTest(order=order):
                config = {
                    "encoding_snr": 10,
                    "pilot_power": 25,
                    "baseband_mod": "SFFT" if "U" in order else "OFDM",
                    "op_order": order,
                    "use_square_grid": "U" in order,
                }
                reference, reference_side = self.reference["apply_op_sequence"](
                    symbols, config, permutation, q, 1234
                )
                actual, actual_side = transforms.apply_transform_sequence(
                    symbols,
                    config,
                    permutation,
                    1234,
                    q_sequence=q,
                )
                np.testing.assert_array_equal(actual, reference)
                self.assertEqual(actual_side, reference_side)

                reference_inverse, _ = self.reference["apply_op_sequence"](
                    reference,
                    config,
                    permutation,
                    q,
                    1234,
                    inverse=True,
                    sqr_len=reference_side,
                )
                actual_inverse, _ = transforms.apply_transform_sequence(
                    actual,
                    config,
                    permutation,
                    1234,
                    q_sequence=q,
                    inverse=True,
                    sqr_len=actual_side,
                )
                np.testing.assert_array_equal(actual_inverse, reference_inverse)


if __name__ == "__main__":
    unittest.main()

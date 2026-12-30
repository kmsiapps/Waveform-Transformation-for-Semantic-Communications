import ast
import unittest
from pathlib import Path

import numpy as np

from semantic_otfs.waveforms.framing import (
    build_resource_grid,
    demodulate,
    extract_payload,
    insert_payload,
    modulate,
    payload_indices,
    sync_reference,
)
from semantic_otfs.waveforms.numerology import FrameLayout


REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "tests/fixtures/reference_phy.py"
)
NAMES = {
    "get_zc_sequence",
    "sss_sequence",
    "build_resource_map_template",
    "payload_positions",
    "insert_payload",
    "extract_payload",
    "ofdm_modulate",
    "ofdm_demodulate",
    "build_sync_reference",
}


def references():
    source = REFERENCE.read_text(encoding="utf-8")
    selected = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in NAMES
    ]
    namespace = {
        "np": np,
        "NUM_SUBFRAME_PER_FRAME": 30,
        "NUM_SLOT_PER_SUBFRAME": 2,
        "NUM_SYMBOLS_PER_SLOT": 7,
        "N_SC": 72,
        "FFT_SIZE": 128,
        "FIRST_CP_LEN": 10,
        "NORMAL_CP_LEN": 9,
        "POWER": 1 / 64 / 1.3,
        "POWER_NORMS": {
            1: 1.0,
            2: np.sqrt(10 ** (2 / 10)),
            4: np.sqrt(10 ** (6 / 10)),
            8: np.sqrt(10 ** (8 / 10)),
        },
        "PSS_POWER_MULTIPLIER": 1,
        "DMRS_POWER_MULTIPLIER": 1,
    }
    exec(compile(ast.Module(selected, []), str(REFERENCE), "exec"), namespace)
    return namespace


class FramingLegacyEquivalenceTest(unittest.TestCase):
    def test_grid_payload_and_ofdm_match_legacy(self):
        old = references()
        layout = FrameLayout()
        old_grid, old_mask, old_dmrs, old_symbol = old["build_resource_map_template"](2)
        grid, mask, dmrs, symbol = build_resource_grid(layout)
        np.testing.assert_array_equal(grid, old_grid)
        np.testing.assert_array_equal(mask, old_mask)
        np.testing.assert_array_equal(dmrs, old_dmrs)
        self.assertEqual(symbol, old_symbol)

        old_positions = old["payload_positions"](old_mask)
        indices = payload_indices(mask)
        rng = np.random.default_rng(8)
        payload = (rng.normal(size=500) + 1j * rng.normal(size=500)).astype(np.complex64)
        old_filled = old["insert_payload"](old_grid, old_positions, payload)
        filled = insert_payload(grid, indices, payload)
        np.testing.assert_array_equal(filled, old_filled)
        np.testing.assert_array_equal(
            extract_payload(filled, indices, payload.size),
            old["extract_payload"](old_filled, old_positions, payload.size),
        )

        old_waveform = old["ofdm_modulate"](old_filled, 1)
        waveform = modulate(filled, layout)
        np.testing.assert_array_equal(waveform, old_waveform)
        np.testing.assert_array_equal(
            demodulate(waveform, layout), old["ofdm_demodulate"](old_waveform)
        )
        np.testing.assert_array_equal(
            sync_reference(grid, layout), old["build_sync_reference"](old_grid, 1)
        )


if __name__ == "__main__":
    unittest.main()

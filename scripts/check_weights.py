"""Verify the inference archive and run each model on a synthetic CPU input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.models.csi_adjscc import ADJSCCCsiCodec
from semantic_otfs.types import RecoveredSymbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Extracted weights folder")
    root = parser.parse_args().root.resolve()
    entries = json.loads((root / "weights-manifest.json").read_text())
    if len(entries) != 4:
        raise ValueError("Expected four inference checkpoints")
    for entry in entries:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Invalid checkpoint: {path.name}")
    rng = np.random.default_rng(2026)
    image = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    csi = (rng.normal(size=(256, 32)) + 1j*rng.normal(size=(256, 32))).astype(np.complex64)
    for snr in (0, 10, 20, None):
        if snr is None:
            ckpt = next(e["path"] for e in entries if e["path"].endswith(".pt"))
            codec = ADJSCCCsiCodec(root / ckpt, snr_db=10)
            source, count, label = csi, 32, "AnalogDeepCMC 10 dB"
        else:
            codec = SemanticImageCodec(snr, root / "logs")
            source, count, label = image, 16384, f"SemELIC {snr} dB"
        codec.load("cpu")
        encoded = codec.encode(source)
        decoded = codec.decode(RecoveredSymbols(encoded.symbols), encoded.metadata)
        if encoded.symbols.size != count or decoded.shape != source.shape or not np.isfinite(decoded).all():
            raise RuntimeError(f"Unexpected output for {label}")
        print(f"{label}: {count} complex symbols, output shape {decoded.shape}")
        codec.close()


if __name__ == "__main__":
    main()


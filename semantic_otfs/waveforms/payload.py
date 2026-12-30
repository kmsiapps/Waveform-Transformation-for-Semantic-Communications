from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from semantic_otfs.waveforms.transforms import apply_transform_sequence
from semantic_otfs.data import modulate
from semantic_otfs.statistics import excess_kurtosis


N_SC = 72
FFT_SIZE = 128


@dataclass(frozen=True)
class WaveformConfig:
    name: str
    baseband_mod: str
    op_order: str
    use_square_grid: bool

    def to_dict(self):
        return asdict(self)


WAVEFORMS = (
    WaveformConfig(name="OFDM", baseband_mod="OFDM", op_order="", use_square_grid=False),
    WaveformConfig(name="DFT-S-OFDM", baseband_mod="DFT_S_OFDM", op_order="U", use_square_grid=False),
    WaveformConfig(name="DUP", baseband_mod="SFFT", op_order="DUP", use_square_grid=True),
)

SOURCE_SPECS = (
    {
        "label": "cifar|cifar",
        "exp": "cifar_10dB_o25",
        "source_id": "cifar_10dB_o25_sym_cifar",
    },
    {
        "label": "imgnt|imgnt",
        "exp": "imgnt_10dB_o25",
        "source_id": "imgnt_10dB_o25_sym_imgnt",
    },
    {
        "label": "imgnt|kodak",
        "exp": "imgnt_10dB_o25",
        "source_id": "imgnt_10dB_o25_sym_kodak",
    },
)


def safe_name(name: str) -> str:
    out = []
    for ch in str(name):
        out.append(ch if ch.isalnum() else "_")
    return "".join(out).strip("_")


def _map_to_fft_bins(blocks: np.ndarray) -> np.ndarray:
    fft_symbols = np.zeros((blocks.shape[0], FFT_SIZE), dtype=np.complex64)
    half = N_SC // 2
    fft_symbols[:, 1 : half + 1] = blocks[:, half:]
    fft_symbols[:, -half:] = blocks[:, :half]
    return fft_symbols


def _unmap_from_fft_bins(fft_symbols: np.ndarray) -> np.ndarray:
    blocks = np.zeros((fft_symbols.shape[0], N_SC), dtype=np.complex64)
    half = N_SC // 2
    blocks[:, half:] = fft_symbols[:, 1 : half + 1]
    blocks[:, :half] = fft_symbols[:, -half:]
    return blocks


def _ofdm_modulate_blocks(blocks: np.ndarray) -> np.ndarray:
    mapped = _map_to_fft_bins(blocks)
    return np.fft.ifft(mapped, axis=-1, norm="ortho").astype(np.complex64)


def _ofdm_demodulate_blocks(time_blocks: np.ndarray) -> np.ndarray:
    fft_symbols = np.fft.fft(time_blocks, axis=-1, norm="ortho").astype(np.complex64)
    return _unmap_from_fft_bins(fft_symbols)


def payload_to_tx_waveform(symbols: np.ndarray, waveform: WaveformConfig, base_seed: int = 1234):
    symbols = np.asarray(symbols, dtype=np.complex64).reshape(-1)
    payload_power = float(np.mean(np.abs(symbols) ** 2))
    payload_scale = math.sqrt(max(payload_power, 1e-12))
    symbols_norm = (symbols / payload_scale).astype(np.complex64)
    n_zero_pad = (N_SC - (symbols_norm.size % N_SC)) % N_SC
    payload_padded = np.pad(symbols_norm, (0, n_zero_pad), mode="constant").astype(np.complex64)
    interleaving_sequence = np.arange(symbols_norm.size, dtype=np.int32)
    np.random.default_rng(int(base_seed)).shuffle(interleaving_sequence)
    payload_tx, sqr_len = apply_transform_sequence(
        payload_padded,
        waveform,
        interleaving_sequence=interleaving_sequence,
        base_seed=base_seed,
        inverse=False,
    )
    payload_blocks = payload_tx.reshape(-1, N_SC)
    time_blocks = _ofdm_modulate_blocks(payload_blocks)
    return {
        "waveform": time_blocks.reshape(-1).astype(np.complex64),
        "base_seed": int(base_seed),
        "payload_scale": float(payload_scale),
        "n_zero_pad": int(n_zero_pad),
        "interleaving_sequence": interleaving_sequence,
        "sqr_len": sqr_len,
        "n_blocks": int(payload_blocks.shape[0]),
        "payload_size": int(symbols.size),
        "waveform_cfg": waveform,
    }


def recover_payload_from_waveform(tx_waveform: np.ndarray, meta: dict) -> np.ndarray:
    return recover_payload_from_waveform_with_seed(
        tx_waveform,
        meta,
        base_seed=int(meta["base_seed"]),
    )


def recover_payload_from_waveform_with_seed(tx_waveform: np.ndarray, meta: dict, base_seed: int) -> np.ndarray:
    tx_waveform = np.asarray(tx_waveform, dtype=np.complex64).reshape(int(meta["n_blocks"]), FFT_SIZE)
    payload_blocks = _ofdm_demodulate_blocks(tx_waveform).reshape(-1)
    recovered, _ = apply_transform_sequence(
        payload_blocks,
        config=meta["waveform_cfg"],
        interleaving_sequence=np.asarray(meta["interleaving_sequence"], dtype=np.int32),
        base_seed=int(base_seed),
        inverse=True,
        sqr_len=meta["sqr_len"],
    )
    if int(meta["n_zero_pad"]) > 0:
        recovered = recovered[: -int(meta["n_zero_pad"])]
    recovered = recovered[: int(meta["payload_size"])]
    recovered = recovered * float(meta["payload_scale"])
    return recovered.astype(np.complex64)


def soft_clip_waveform(tx_waveform: np.ndarray, ibo_db: float) -> np.ndarray:
    tx_waveform = np.asarray(tx_waveform, dtype=np.complex64)
    rms = math.sqrt(max(float(np.mean(np.abs(tx_waveform) ** 2)), 1e-12))
    limit = rms * (10.0 ** (float(ibo_db) / 20.0))
    mag = np.abs(tx_waveform)
    clipped_mag = np.minimum(mag, limit)
    phase = np.exp(1j * np.angle(tx_waveform)).astype(np.complex64)
    return (clipped_mag.astype(np.float32) * phase).astype(np.complex64)


def compute_esnr_db(x_ref: np.ndarray, x_hat: np.ndarray) -> float:
    ref = np.asarray(x_ref, dtype=np.complex64).reshape(-1)
    hat = np.asarray(x_hat, dtype=np.complex64).reshape(-1)
    sig = float(np.mean(np.abs(ref) ** 2))
    err = float(np.mean(np.abs(ref - hat) ** 2))
    return float(10.0 * np.log10(sig / max(err, 1e-12)))


def compute_papr_db(tx_waveform: np.ndarray) -> float:
    tx_waveform = np.asarray(tx_waveform, dtype=np.complex64).reshape(-1)
    peak = float(np.max(np.abs(tx_waveform) ** 2))
    mean = float(np.mean(np.abs(tx_waveform) ** 2))
    return float(10.0 * np.log10(peak / max(mean, 1e-12)))


def normalize_amplitude(tx_waveform: np.ndarray) -> np.ndarray:
    tx_waveform = np.asarray(tx_waveform, dtype=np.complex64).reshape(-1)
    rms = math.sqrt(max(float(np.mean(np.abs(tx_waveform) ** 2)), 1e-12))
    return (np.abs(tx_waveform) / rms).astype(np.float32)


def downsample_1d(values: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values)
    if values.size <= int(max_points):
        return values
    idx = rng.choice(values.size, size=int(max_points), replace=False)
    return values[idx]


def load_symbol_sources(
    samples_per_source: int,
    seed: int,
    qam_order: int = 16,
    qam_length: int = 16384,
    root_dir: str | Path | None = None,
):
    rng = np.random.default_rng(int(seed))
    candidates = [
        Path(root_dir) if root_dir is not None else Path("semantic_symbols"),
        Path(os.environ.get("SEMANTIC_SYMBOL_ROOT", "semantic_symbols")),
    ]
    required = [spec["source_id"].replace("_sym_", "|sym_") + ".npy" for spec in SOURCE_SPECS]
    selected_root = next(
        (
            candidate
            for candidate in dict.fromkeys(path.resolve() for path in candidates)
            if all((candidate / name).is_file() for name in required)
        ),
        None,
    )
    if selected_root is None:
        raise FileNotFoundError(
            "semantic symbol arrays are unavailable; set SEMANTIC_SYMBOL_ROOT"
        )


    symbol_sets = {}
    source_meta = {}
    for spec in SOURCE_SPECS:
        filename = spec["source_id"].replace("_sym_", "|sym_") + ".npy"
        arr = np.load(selected_root / filename, mmap_mode="r", allow_pickle=False)
        total = int(arr.shape[0])
        count = min(int(samples_per_source), total)
        indices = rng.choice(total, size=count, replace=False)
        samples = [np.asarray(arr[idx]).reshape(-1).astype(np.complex64) for idx in indices]
        symbol_sets[spec["label"]] = samples
        source_meta[spec["label"]] = {
            "kind": "semantic_symbols",
            "exp": spec["exp"],
            "source_id": spec["source_id"],
            "total_available": total,
            "selected_count": count,
            "sample_length": int(samples[0].size) if samples else 0,
            "selected_indices": indices.tolist(),
            "symbol_root": str(selected_root),
        }

    qam_bits_per_symbol = int(math.log2(int(qam_order)))
    qam_samples = []
    for _ in range(int(samples_per_source)):
        bits = rng.integers(0, 2, size=qam_length * qam_bits_per_symbol, dtype=np.uint8)
        qam_samples.append(modulate(bits, modulation_order=qam_order).astype(np.complex64))
    symbol_sets[f"QAM-{qam_order}"] = qam_samples
    source_meta[f"QAM-{qam_order}"] = {
        "kind": "qam",
        "qam_order": int(qam_order),
        "selected_count": int(samples_per_source),
        "sample_length": int(qam_length),
    }
    return symbol_sets, source_meta

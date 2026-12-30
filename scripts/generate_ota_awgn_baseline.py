#!/usr/bin/env python3
"""Generate saved direct-symbol AWGN curves for the combined OTA bundle."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_otfs.metrics import compute_nmse, compute_psnr, compute_ssim
from semantic_otfs.models import (
    ADJSCCCsiCodec,
    PackedADJSCCCsiCodec,
    SemanticImageCodec,
)
from semantic_otfs.types import RecoveredSymbols
from semantic_otfs.usrp_multisession import load_any_usrp_bundle


def noisy_batch(symbols, snr_db: float, trials: int, rng) -> np.ndarray:
    reference = np.asarray(symbols, np.complex64).reshape(1, -1)
    noise = (
        rng.normal(size=(trials, reference.shape[1]))
        + 1j * rng.normal(size=(trials, reference.shape[1]))
    ).astype(np.complex64)
    target_noise_power = float(np.mean(np.abs(reference) ** 2)) / (
        10.0 ** (float(snr_db) / 10.0)
    )
    realized = np.mean(np.abs(noise) ** 2, axis=1, keepdims=True)
    noise *= np.sqrt(target_noise_power / np.maximum(realized, 1e-20))
    return (reference + noise).astype(np.complex64)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--bundle", type=Path, default=Path("usrp_combined_10db_compact.npz"))
    parser.add_argument(
        "--output", type=Path, default=Path("configs/ota/awgn_baseline.csv")
    )
    parser.add_argument("--snr-min-db", type=float, default=8.0)
    parser.add_argument("--snr-max-db", type=float, default=12.0)
    parser.add_argument("--snr-step-db", type=float, default=0.25)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--decode-batch-size", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260902)
    args = parser.parse_args(argv)
    if args.trials <= 0 or args.decode_batch_size <= 0:
        raise ValueError("--trials and --decode-batch-size must be positive")

    bundle = load_any_usrp_bundle(args.bundle)
    models = []
    for task_id, task_kind in enumerate(bundle.task_kinds):
        metadata = bundle.decoder_metadata_for_task(task_id)
        if task_kind == "image_reconstruction":
            model = SemanticImageCodec(
                bundle.waveforms[0].model_snr_db,
                checkpoint_root=ROOT / "logs",
            )
        elif task_kind == "csi_compression":
            packed_sources = int(metadata.get("packed_sources", 1))
            codec = PackedADJSCCCsiCodec if packed_sources > 1 else ADJSCCCsiCodec
            kwargs = (
                {"sources_per_packet": packed_sources}
                if packed_sources > 1
                else {}
            )
            model = codec(
                bundle.model_checkpoint,
                snr_db=metadata["decoder_snr_db"],
                **kwargs,
            )
        else:
            raise ValueError(f"unsupported bundle task: {task_kind!r}")
        model.load(args.device)
        models.append(model)
    rng = np.random.default_rng(args.seed)
    rows = []
    snr_values = np.arange(
        args.snr_min_db,
        args.snr_max_db + args.snr_step_db / 2.0,
        args.snr_step_db,
    )
    try:
        for snr_db in snr_values:
            for task_id, (task, model) in enumerate(
                zip(bundle.task_kinds, models, strict=True)
            ):
                symbols = (
                    bundle.encoded_symbols_by_task[task_id]
                    if hasattr(bundle, "encoded_symbols_by_task")
                    else bundle.encoded_symbols
                )
                noisy = noisy_batch(symbols, snr_db, args.trials, rng)
                predictions = []
                decoder_metadata = bundle.decoder_metadata_for_task(task_id)
                packed_sources = int(decoder_metadata.get("packed_sources", 1))
                for start in range(0, args.trials, args.decode_batch_size):
                    batch = noisy[start : start + args.decode_batch_size]
                    recovered = [RecoveredSymbols(value) for value in batch]
                    metadata = [dict(decoder_metadata) for _ in recovered]
                    decode = (
                        model.decode_all_sources_batch
                        if task == "csi_compression" and packed_sources > 1
                        else model.decode_batch
                    )
                    predictions.extend(decode(recovered, metadata))
                row = {
                    "task_kind": task,
                    "esnr_db": float(snr_db),
                    "trials": int(args.trials),
                    "psnr_mean_db": "",
                    "psnr_std_db": "",
                    "ssim_mean": "",
                    "ssim_std": "",
                    "nmse_mean_db": "",
                    "nmse_std_db": "",
                }
                target = bundle.target_for_task(task_id)
                if task == "image_reconstruction":
                    psnr = np.asarray(
                        [compute_psnr(target, value) for value in predictions]
                    )
                    ssim = np.asarray(
                        [compute_ssim(target, value) for value in predictions]
                    )
                    row.update(
                        {
                            "psnr_mean_db": float(np.mean(psnr)),
                            "psnr_std_db": float(np.std(psnr)),
                            "ssim_mean": float(np.mean(ssim)),
                            "ssim_std": float(np.std(ssim)),
                        }
                    )
                else:
                    if packed_sources > 1:
                        targets = np.asarray(bundle.targets_for_task(task_id))
                        nmse = np.asarray(
                            [
                                10.0
                                * np.log10(
                                    max(
                                        float(
                                            np.mean(
                                                [
                                                    compute_nmse(
                                                        targets[source_index],
                                                        value[source_index],
                                                        db=False,
                                                    )
                                                    for source_index in range(
                                                        packed_sources
                                                    )
                                                ]
                                            )
                                        ),
                                        1e-12,
                                    )
                                )
                                for value in predictions
                            ]
                        )
                    else:
                        nmse = np.asarray(
                            [compute_nmse(target, value) for value in predictions]
                        )
                    row.update(
                        {
                            "nmse_mean_db": float(np.mean(nmse)),
                            "nmse_std_db": float(np.std(nmse)),
                        }
                    )
                rows.append(row)
                print(f"task={task} ESNR={snr_db:.2f} dB", flush=True)
    finally:
        for model in models:
            model.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"output={args.output}")


if __name__ == "__main__":
    main()

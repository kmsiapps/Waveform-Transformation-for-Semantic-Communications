#!/usr/bin/env python3
"""Train a configured CSI feedback model over complex AWGN."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from models.csi_adjscc import complex_awgn, nmse
from models.csi_feedback import build_csi_feedback_model, normalize_csi_architecture
from semantic_otfs.data.csi_tr38901 import CSIArrayDataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_snr(settings: dict, batch_size: int, device) -> torch.Tensor:
    if bool(settings.get("adaptive_snr", True)):
        low, high = (float(value) for value in settings["train_snr_db"])
        return torch.empty(batch_size, device=device).uniform_(low, high)
    return torch.full(
        (batch_size,), float(settings["train_snr_db"]), device=device
    )


def normalized_forward(model, csi, snr_db):
    target, rms = model.normalize_csi(csi)
    symbols = model.encode_normalized(target, snr_db)
    reconstruction = model.decode_normalized(complex_awgn(symbols, snr_db), snr_db)
    estimate = model.denormalize_csi(reconstruction, rms)
    return target, reconstruction, estimate


@torch.inference_mode()
def validate(model, loader, snr_values, device, use_amp: bool) -> dict:
    model.eval()
    by_snr = {}
    for snr_db in snr_values:
        total_nmse = 0.0
        total_mse = 0.0
        total_samples = 0
        for csi in loader:
            csi = csi.to(device, non_blocking=True)
            snr = torch.full((csi.shape[0],), float(snr_db), device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                target, reconstruction, estimate = normalized_forward(model, csi, snr)
                loss = F.mse_loss(reconstruction, target)
            total_mse += float(loss) * csi.shape[0]
            total_nmse += float(nmse(csi, estimate).sum())
            total_samples += csi.shape[0]
        by_snr[str(float(snr_db))] = {
            "mse": total_mse / total_samples,
            "nmse": total_nmse / total_samples,
            "nmse_db": 10.0 * np.log10(max(total_nmse / total_samples, 1e-15)),
        }
    by_snr["mean_nmse"] = float(
        np.mean([value["nmse"] for key, value in by_snr.items() if key != "mean_nmse"])
    )
    return by_snr


def checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best_nmse, config):
    return {
        "epoch": int(epoch),
        "best_nmse": float(best_nmse),
        "model_config": model.config.to_dict(),
        "model_architecture": model.architecture_name,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "training_config": config,
        "paper": model.paper_reference,
        "feedback_channel": "complex AWGN",
    }


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(resolve(args.config).read_text())
    training = config["training"]
    seed_everything(int(training["seed"]))
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    use_amp = bool(training.get("amp", True) and device.type == "cuda")

    dataset_root = resolve(config["dataset"]["root"])
    run_root = resolve(config["output"]["root"])
    checkpoint_dir = run_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (run_root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    train_dataset = CSIArrayDataset(dataset_root / "train.npy")
    val_dataset = CSIArrayDataset(dataset_root / "val.npy")
    loader_args = dict(
        batch_size=int(training.get("batch_size", 200)),
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_args)

    model_settings = dict(config["model"])
    architecture = normalize_csi_architecture(model_settings.pop("architecture", None))
    model_settings["adaptive_snr"] = bool(training.get("adaptive_snr", True))
    model = build_csi_feedback_model(architecture, model_settings).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training.get("learning_rate", 1e-3))
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=int(training.get("lr_patience", 20)),
        min_lr=float(training.get("min_learning_rate", 1e-4)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    latest_path = checkpoint_dir / "latest.pt"
    start_epoch = 1
    best_nmse = float("inf")
    if args.resume and latest_path.exists():
        state = torch.load(latest_path, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state.get("scaler_state_dict", {}))
        start_epoch = int(state["epoch"]) + 1
        best_nmse = float(state["best_nmse"])

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "architecture": architecture,
                "device": str(device),
                "parameters": parameter_count,
                "run_root": str(run_root),
            }
        ),
        flush=True,
    )
    history_path = run_root / "history.jsonl"
    epochs = int(training.get("epochs", 500))
    validation_snr = [
        float(value) for value in training.get("validation_snr_db", [0.0])
    ]
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        started = time.perf_counter()
        total_loss = 0.0
        total_samples = 0
        for csi in train_loader:
            csi = csi.to(device, non_blocking=True)
            snr_db = sample_snr(training, csi.shape[0], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                target, reconstruction, _ = normalized_forward(model, csi, snr_db)
                loss = F.mse_loss(reconstruction, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * csi.shape[0]
            total_samples += csi.shape[0]

        validation = validate(model, val_loader, validation_snr, device, use_amp)
        validation_nmse = float(validation["mean_nmse"])
        scheduler.step(validation_nmse)
        row = {
            "epoch": epoch,
            "train_mse": total_loss / total_samples,
            "validation": validation,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - started,
        }
        with history_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        improved = validation_nmse < best_nmse
        if improved:
            best_nmse = validation_nmse
        payload = checkpoint_payload(
            model, optimizer, scheduler, scaler, epoch, best_nmse, config
        )
        torch.save(payload, latest_path)
        if improved:
            torch.save(payload, checkpoint_dir / "best.pt")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

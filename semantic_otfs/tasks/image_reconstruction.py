"""Image reconstruction task used by the current Semantic-OTFS experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from semantic_otfs.metrics import compute_esnr, compute_papr, compute_psnr, compute_ssim
from semantic_otfs.tasks.base import Task
from semantic_otfs.types import EncodedPayload, RecoveredSymbols, TaskSample, TxFrame


class ImageReconstructionTask(Task):
    name = "image_reconstruction"

    def __init__(self, image_root: str | Path = ".", image_size: tuple[int, int] = (256, 256)):
        self.image_root = Path(image_root)
        self.image_size = tuple(int(v) for v in image_size)

    def load_sample(self, sample_id: str) -> TaskSample:
        path = Path(sample_id)
        if not path.is_absolute():
            path = self.image_root / path
        image = Image.open(path).convert("RGB")
        if image.size != self.image_size:
            raise ValueError(f"expected image size {self.image_size}, got {image.size}: {path}")
        image_u8 = np.asarray(image, dtype=np.uint8)
        return TaskSample(
            sample_id=str(sample_id),
            model_input=image_u8,
            target=image_u8,
            metadata={"path": str(path.resolve())},
        )

    def default_metrics(self) -> Iterable[str]:
        return ("psnr", "ssim", "esnr", "papr")

    def evaluate(
        self,
        sample: TaskSample,
        output,
        encoded: EncodedPayload,
        recovered: RecoveredSymbols,
        tx_frame: TxFrame,
        metric_names: Iterable[str] | None = None,
    ) -> dict[str, float]:
        names = tuple(metric_names or self.default_metrics())
        result: dict[str, float] = {}
        for name in names:
            if name == "psnr":
                result[name] = compute_psnr(sample.target, output)
            elif name == "ssim":
                result[name] = compute_ssim(sample.target, output)
            elif name == "esnr":
                result[name] = compute_esnr(encoded.symbols, recovered.symbols)
            elif name == "papr":
                result[name] = compute_papr(tx_frame.samples)
            else:
                raise KeyError(f"unsupported image metric: {name}")
        return result

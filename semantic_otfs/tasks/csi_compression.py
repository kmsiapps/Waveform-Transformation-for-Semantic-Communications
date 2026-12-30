"""Tensor reconstruction task suitable for CSI-compression models."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from semantic_otfs.metrics import compute_esnr, compute_nmse
from semantic_otfs.tasks.base import Task
from semantic_otfs.types import TaskSample


class CSICompressionTask(Task):
    name = "csi_compression"

    def __init__(self, data_root: str | Path = "."):
        self.data_root = Path(data_root)

    def load_sample(self, sample_id: str) -> TaskSample:
        path = Path(sample_id)
        if not path.is_absolute():
            path = self.data_root / path
        value = np.load(path)
        return TaskSample(
            sample_id=sample_id,
            model_input=value,
            target=value,
            metadata={"path": str(path.resolve())},
        )

    def default_metrics(self):
        return ("nmse", "esnr")

    def evaluate(
        self,
        sample,
        output,
        encoded,
        recovered,
        tx_frame,
        metric_names=None,
    ):
        del tx_frame
        result = {}
        for name in metric_names or self.default_metrics():
            if name == "nmse":
                result[name] = compute_nmse(sample.target, output)
            elif name == "esnr":
                result[name] = compute_esnr(encoded.symbols, recovered.symbols)
            else:
                raise KeyError(f"unsupported CSI metric: {name}")
        return result


class PackedCSICompressionTask(CSICompressionTask):
    """Load a multi-source packet and evaluate its designated CSI target."""

    name = "packed_csi_compression"

    def load_sample(self, sample_id: str) -> TaskSample:
        path = Path(sample_id)
        if not path.is_absolute():
            path = self.data_root / path
        with np.load(path) as values:
            packet = np.asarray(values["csi"], dtype=np.complex64)
            target_index = int(values["target_index"])
        if packet.ndim != 3 or not 0 <= target_index < packet.shape[0]:
            raise ValueError(f"invalid packed CSI sample: {path}")
        return TaskSample(
            sample_id=sample_id,
            model_input={"csi": packet, "target_index": target_index},
            target=packet[target_index],
            metadata={
                "path": str(path.resolve()),
                "sources_per_packet": int(packet.shape[0]),
                "target_index": target_index,
            },
        )

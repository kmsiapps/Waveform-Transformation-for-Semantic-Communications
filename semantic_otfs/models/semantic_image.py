"""In-process semantic image codec used by the paper experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from semantic_otfs.models.base import ModelAdapter
from semantic_otfs.types import EncodedPayload, RecoveredSymbols


EXPERIMENTS = {
    0: "imgnt_0dB_o25",
    10: "imgnt_10dB_o25",
    20: "imgnt_20dB_o25",
}


class SemanticImageCodec(ModelAdapter):
    """Load the encoder and decoder directly, without a socket server."""

    name = "semantic_image_codec"

    def __init__(self, model_snr_db: int, checkpoint_root: str | Path = "logs"):
        if int(model_snr_db) not in EXPERIMENTS:
            raise ValueError("the bundled paper checkpoints are 0, 10, and 20 dB")
        self.model_snr_db = int(model_snr_db)
        self.checkpoint_root = Path(checkpoint_root)
        self.encoder = None
        self.decoder = None
        self.device = None

    def load(self, device: str | None = None) -> None:
        if self.encoder is not None:
            return
        import torch

        from models.SemELIC.model import SemELIC_dec, SemELIC_enc

        selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected)
        experiment_dir = self.checkpoint_root / EXPERIMENTS[self.model_snr_db]
        config = yaml.safe_load((experiment_dir / "config.yaml").read_text())
        parameters = dict(config["model_params"])
        checkpoints = sorted(experiment_dir.glob("best_ckpt*"))
        if not checkpoints:
            checkpoints = sorted(experiment_dir.glob("latest_ckpt*"))
        if not checkpoints:
            raise FileNotFoundError(f"checkpoint not found below {experiment_dir}")
        state = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)["state_dict"]
        self.encoder = SemELIC_enc(**parameters).to(self.device).eval()
        self.decoder = SemELIC_dec(**parameters).to(self.device).eval()
        self.encoder.load_state_dict(state)
        self.decoder.load_state_dict(state)

    def encode(self, model_input) -> EncodedPayload:
        return self.encode_batch([model_input])[0]

    def encode_batch(self, model_inputs) -> list[EncodedPayload]:
        import torch

        if self.encoder is None:
            raise RuntimeError("model is not loaded")
        images = np.asarray(model_inputs, dtype=np.float32) / 255.0
        batch = torch.as_tensor(images, device=self.device)
        with torch.inference_mode():
            latent = self.encoder(batch)
        latent_values = latent.detach().cpu().numpy().astype(np.complex64)
        return [
            EncodedPayload(
                symbols=value.reshape(-1),
                metadata={"latent_shape": list(value.shape)},
            )
            for value in latent_values
        ]

    def decode(self, recovered: RecoveredSymbols, encoded_metadata: dict) -> np.ndarray:
        return self.decode_batch([recovered], [encoded_metadata])[0]

    def decode_batch(self, recovered_batch, encoded_metadata_batch) -> list[np.ndarray]:
        import torch

        if self.decoder is None:
            raise RuntimeError("model is not loaded")
        shapes = {tuple(metadata["latent_shape"]) for metadata in encoded_metadata_batch}
        if len(shapes) != 1:
            raise ValueError("one decoder batch must use a single latent shape")
        latent_shape = next(iter(shapes))
        values = np.stack(
            [
                np.asarray(recovered.symbols, dtype=np.complex64).reshape(latent_shape)
                for recovered in recovered_batch
            ]
        )
        latent = torch.as_tensor(values, device=self.device)
        with torch.inference_mode():
            images = self.decoder(latent).clamp_(0.0, 1.0)
        return [value for value in images.detach().cpu().numpy().astype(np.float32)]

    def close(self) -> None:
        self.encoder = None
        self.decoder = None

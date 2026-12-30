"""Send one synthetic image over a simulated TDL-A link on the CPU."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.jsac_minor_receiver import install
from semantic_otfs.metrics import compute_esnr, compute_psnr
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.studies.jsac_multi_image import load_config
from semantic_otfs.studies.jsac_new import _receiver_config, build_channel
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform


def main():
    config = load_config(ROOT / "configs/paper/jsac_minor.yaml")
    install()
    codec = SemanticImageCodec(10, ROOT / "logs")
    codec.load("cpu")
    y, x = np.indices((256, 256))
    image = np.stack([x, y, (x + y) // 2], axis=-1).astype(np.uint8)
    payload = codec.encode(image)
    print("One synthetic frame at a fixed input SNR of 20 dB. This is a link check.")
    for equalizer in ("ZF", "MMSE"):
        for preset in ("raw", "DUP"):
            context = TrialContext(0, "gradient", "TDL-A/" + preset, 123, 1234, 12345, 123456,
                                   metadata={"snr_db": 20.0})
            channel = build_channel("TDL-A", "cpu", "cpu", 2, config["legacy_phy"], 300.0)
            waveform = FramedMIMOWaveform(preset, model_snr_db=10, scs_khz=15)
            receiver = Receiver(config=_receiver_config(config), layout=waveform.layout,
                                equalizer=equalizer, device="cpu")
            frame = waveform.transmit(payload, context)
            received = SimulationTransport(channel).transmit(frame, context)
            symbols = waveform.receive(received, receiver, frame, context)
            decoded = codec.decode(symbols, payload.metadata)
            esnr = compute_esnr(payload.symbols, symbols.symbols)
            psnr = compute_psnr(image, decoded)
            if not np.isfinite([esnr, psnr]).all():
                raise ValueError("Unexpected non-finite link metric")
            print(f"{equalizer:4} {preset:3}  ESNR {esnr:6.2f} dB  PSNR {psnr:6.2f} dB")
    codec.close()


if __name__ == "__main__":
    main()


"""BPG source coding and Sionna 1.x 5G LDPC transmission baseline."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from semantic_otfs.channels.sionna_backend import load_sionna_stack
from semantic_otfs.paths import temporary_run_directory


def _executable(value: str | Path | None, name: str) -> str:
    candidate = shutil.which(name) if value is None else str(Path(value).resolve())
    if candidate is None or not Path(candidate).is_file():
        raise FileNotFoundError(
            f"{name} was not found; install libbpg or pass its executable path"
        )
    return candidate


class _BPGTool:
    def __init__(self, executable=None, working_directory=None):
        self.executable = executable
        self.working_directory = Path(
            working_directory or temporary_run_directory("bpg-ldpc")
        )


class BPGEncoder(_BPGTool):
    """Rate-match an RGB image to a byte budget using the BPG CLI."""

    def _encode_file(self, qp: int, source: Path, target: Path) -> int:
        completed = subprocess.run(
            [
                _executable(self.executable, "bpgenc"),
                str(source),
                "-q",
                str(int(qp)),
                "-o",
                str(target),
                "-f",
                "444",
            ],
            check=False,
            capture_output=True,
        )
        return target.stat().st_size if completed.returncode == 0 and target.exists() else -1

    def encode(self, image_array, max_bytes: int, header_bytes: int = 22):
        if int(max_bytes) <= 0:
            raise ValueError("max_bytes must be positive")
        self.working_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.working_directory) as temporary:
            source = Path(temporary) / "source.png"
            target = Path(temporary) / "encoded.bpg"
            Image.fromarray(np.asarray(image_array, dtype=np.uint8), "RGB").save(source)
            budget = int(max_bytes) + int(header_bytes)
            low, high = 0, 51
            while low < high:
                qp = (low + high) // 2
                size = self._encode_file(qp, source, target)
                if size >= 0 and size <= budget:
                    high = qp
                else:
                    low = qp + 1
            if self._encode_file(low, source, target) < 0:
                raise RuntimeError("BPG encoding failed")
            return np.unpackbits(np.fromfile(target, dtype=np.uint8)).astype(np.float32)


class BPGDecoder(_BPGTool):
    """Decode BPG bits, returning the historical CIFAR mean on failure."""

    CIFAR_MEAN = np.array(
        [0.4913997551666284, 0.48215855929893703, 0.4465309133731618]
    ) * 255

    def decode(self, bit_array, image_shape, return_flag: bool = False):
        self.working_directory.mkdir(parents=True, exist_ok=True)
        fallback = np.broadcast_to(
            self.CIFAR_MEAN.astype(np.uint8), tuple(image_shape)
        ).copy()
        with tempfile.TemporaryDirectory(dir=self.working_directory) as temporary:
            source = Path(temporary) / "encoded.bpg"
            target = Path(temporary) / "decoded.png"
            source.write_bytes(
                np.packbits(np.asarray(bit_array, dtype=np.uint8)).tobytes()
            )
            completed = subprocess.run(
                [_executable(self.executable, "bpgdec"), str(source), "-o", str(target)],
                check=False,
                capture_output=True,
            )
            success = completed.returncode == 0 and target.exists()
            output = np.asarray(Image.open(target).convert("RGB")) if success else fallback
            success = success and output.shape == tuple(image_shape)
            if not success:
                output = fallback
        return (output, success) if return_flag else output


class LDPCTransmitter:
    """Sionna 1.x 5G LDPC, QAM/PAM, and AWGN/SISO-Rayleigh link."""

    def __init__(
        self,
        k: int,
        n: int,
        m: int,
        esno_db: float,
        channel: str = "AWGN",
        device: str = "auto",
    ):
        if m < 2 or m & (m - 1):
            raise ValueError("m must be a power of two")
        self.k = int(k)
        self.n = int(n)
        self.num_bits_per_symbol = round(math.log2(m))
        self.esno_db = float(esno_db)
        self.channel_name = str(channel).upper()
        if self.channel_name not in {"AWGN", "RAYLEIGH"}:
            raise ValueError("channel must be AWGN or Rayleigh")

        stack = load_sionna_stack(device)
        self.tf = stack["tf"]
        from sionna.phy.channel import AWGN, FlatFadingChannel
        from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
        from sionna.phy.mapping import Constellation, Demapper, Mapper

        tf_device = "/GPU:0" if stack["device"].startswith("cuda") else "/CPU:0"
        self.tf_device = tf_device
        constellation_type = "pam" if m == 2 else "qam"
        with self.tf.device(tf_device):
            constellation = Constellation(
                constellation_type,
                num_bits_per_symbol=self.num_bits_per_symbol,
                precision="single",
            )
            self.mapper = Mapper(constellation=constellation, precision="single")
            self.demapper = Demapper(
                "app", constellation=constellation, precision="single"
            )
            self.encoder = LDPC5GEncoder(k=self.k, n=self.n, precision="single")
            self.decoder = LDPC5GDecoder(
                self.encoder, num_iter=10, hard_out=True, precision="single"
            )
            self.channel = (
                AWGN(precision="single")
                if self.channel_name == "AWGN"
                else FlatFadingChannel(
                    1, 1, return_channel=True, precision="single"
                )
            )

    @property
    def noise_variance(self):
        return self.tf.constant(10.0 ** (-self.esno_db / 10.0), self.tf.float32)

    def _blocks(self, source_bits):
        bits = self.tf.reshape(
            self.tf.cast(self.tf.convert_to_tensor(source_bits), self.tf.float32), [-1]
        )
        source_length = int(bits.shape[0])
        block = int(np.lcm(self.k, self.num_bits_per_symbol))
        padded_length = math.ceil(source_length / block) * block
        bits = self.tf.pad(bits, [[0, padded_length - source_length]])
        return self.tf.reshape(bits, [-1, self.k]), source_length

    def encode(self, source_bits):
        with self.tf.device(self.tf_device):
            blocks, _ = self._blocks(source_bits)
            return self.mapper(self.encoder(blocks))

    def decode(self, received_symbols, source_length: int, noise_variance=None):
        noise = self.noise_variance if noise_variance is None else noise_variance
        with self.tf.device(self.tf_device):
            llr = self.demapper(received_symbols, noise)
            decoded = self.decoder(llr)
            return self.tf.reshape(decoded, [-1])[: int(source_length)]

    def send(self, source_bits):
        with self.tf.device(self.tf_device):
            blocks, source_length = self._blocks(source_bits)
            symbols = self.mapper(self.encoder(blocks))
            noise = self.noise_variance
            if self.channel_name == "AWGN":
                received = self.channel(symbols, noise)
                return self.decode(received, source_length, noise)

            shape = self.tf.shape(symbols)
            received, channel = self.channel(self.tf.reshape(symbols, [-1, 1]), noise)
            gain = channel[:, 0, 0]
            equalized = self.tf.reshape(received[:, 0] / gain, shape)
            effective_noise = self.tf.reshape(
                noise / self.tf.maximum(self.tf.abs(gain) ** 2, 1e-12), shape
            )
            return self.decode(equalized, source_length, effective_noise)

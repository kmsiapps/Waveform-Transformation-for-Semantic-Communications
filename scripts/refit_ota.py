"""Recompute the two OTA studies from measurements and verify their fitted curves."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.aggregate_magazine_ota import _curves
from scripts.analysis.plot_usrp_jsac_curve import _bootstrap_global_cubic_curves
from scripts.reproduce_paper import verify_inputs

DATA = ROOT / "paper_data"
OUTPUT = ROOT / "results/paper/refit"


def check(refit, reference, name):
    saved = pd.read_csv(reference)
    if not refit.waveform.equals(saved.waveform):
        raise ValueError("Waveform labels do not match")
    cols = ["esnr_db", "estimate", "ci95_lower", "ci95_upper"]
    error = (refit[cols] - saved[cols]).abs().to_numpy()
    print(f"{name}: {len(refit)} rows, max absolute difference {np.max(error):.3g}")
    np.testing.assert_allclose(refit[cols], saved[cols], rtol=0, atol=1e-7)
    refit.to_csv(OUTPUT / (name + ".csv"), index=False)


def main():
    verify_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jsac = pd.read_csv(DATA / "jsac/points_ota.csv").rename(
        columns={"waveform": "config", "esnr": "esnr_db", "psnr": "psnr_db"}
    )
    if len(jsac) != 700 or not (jsac.groupby("config").trial_id.nunique() == 100).all():
        raise ValueError("Expected 100 measurements for each of seven waveforms")
    check(_bootstrap_global_cubic_curves(jsac), DATA / "jsac/psnr_ota.csv", "jsac_psnr")
    frame = pd.read_csv(DATA / "wcm/points.csv.gz").rename(columns={"setup": "ota_setup"})
    counts = frame.groupby(["ota_setup", "task_kind", "waveform"]).size()
    if len(counts) != 120 or not (counts == 100).all():
        raise ValueError("Unexpected WCM data coverage")
    # The original analysis placed SSIM between PSNR and NMSE in its seed schedule.
    for metric, offset in (("psnr", 0), ("nmse", 200000)):
        curves, _, _ = _curves(frame, metric, np.linspace(9, 11, 121), 2000, 20260904 + offset)
        check(curves, DATA / f"wcm/{metric}.csv", "wcm_" + metric)


if __name__ == "__main__":
    main()


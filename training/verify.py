"""Check the release locally, or re-export a checkpoint and compare it with the firmware."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from dataset import ARCHIVE, Split, check_dataset
from network import HERE, LARGE, RELEASE, load_integer_model
from train import predict

ROOT = HERE.parent
REFERENCE = json.loads((HERE / "release.json").read_text())


def check_release(cells):
    if hashlib.sha256(RELEASE.read_bytes()).hexdigest() != REFERENCE["checkpoint"]:
        raise SystemExit("Released checkpoint differs from the original training run.")
    if hashlib.sha256(cells.tobytes()).hexdigest() != REFERENCE["signed_cells"]:
        raise SystemExit("Signed test heatmaps differ from the original training run.")
    for name, digest in REFERENCE["firmware"].items():
        # Git may convert LF to CRLF on checkout.
        if hashlib.sha256((ROOT / name).read_text().encode()).hexdigest() != digest:
            raise SystemExit(f"Firmware differs from the release export in {name}.")
    print(
        f"Release matches all {cells.size} signed test cells and all five firmware file hashes."
    )


def compare_export(checkpoint, maps, sdk):
    if not (sdk / "Tools/cfsai/python/bin/python3").is_file():
        raise SystemExit(
            "Expected --sdk to point to CFS with the Linux CFS AI tools installed."
        )
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        np.save(work / "test_heatmaps.npy", maps)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "model/synthesize.py"),
                "--run",
                str(work),
                "--archive",
                str(ARCHIVE),
                "--checkpoint",
                str(checkpoint),
                "--sdk",
                str(sdk),
            ],
            check=True,
        )
        changed = [
            name
            for name in REFERENCE["firmware"]
            if (work / "firmware" / name).read_text() != (ROOT / name).read_text()
        ]
        if changed:
            raise SystemExit(
                "Re-export differs from checked-in firmware in " + ", ".join(changed)
            )
    print("CFS regenerated all five firmware model files exactly.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk", type=Path, help="CFS 2.1.0 directory for a fresh export"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Compare a retrained large checkpoint using CFS"
    )
    args = parser.parse_args()
    if args.checkpoint and not args.sdk:
        parser.error("Pass --sdk to regenerate firmware from a custom checkpoint.")
    check_dataset()
    checkpoint = args.checkpoint or RELEASE
    model, artifact = load_integer_model(checkpoint, "cpu")
    if artifact["family"] != LARGE:
        parser.error("Select the large detector from the second training stage.")
    test = Split("test", "cpu")
    maps = predict(model, test)
    cells = np.rint(16 * np.log(maps / (1 - maps))).astype(np.int8)
    probability = artifact["threshold"]
    threshold = math.ceil(16 * math.log(probability / (1 - probability)))
    decisions = cells.max((1, 2)) >= threshold
    correct = int((decisions == test.present.numpy()).sum())
    print(
        f"Test accuracy {correct}/{len(test.rows)} ({correct / len(test.rows):.2%}) "
        f"at signed threshold {threshold}.",
        flush=True,
    )
    if args.checkpoint is None:
        check_release(cells)
    if args.sdk:
        compare_export(checkpoint, maps, args.sdk)


if __name__ == "__main__":
    main()

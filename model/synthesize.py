"""Generate firmware sources or verify the AI85 mapping with CodeFusion Studio 2.1.0."""

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT.parent / "Faster-Objects-More-Objects-PyTorch"
RUN = TRAINER / "runs/human_presence/efficientnet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--archive", type=Path, default=ROOT.parent / "MAX.v2i.coco.zip")
    parser.add_argument("--sdk", type=Path, default=Path.home() / "analog/cfs/2.1.0")
    parser.add_argument(
        "--verify-test",
        action="store_true",
        help="Check every test frame without writing firmware sources",
    )
    args = parser.parse_args()
    artifact = torch.load(args.run / "integer_model.pt", map_location="cpu", weights_only=True)
    assert artifact["family"] == "efficientnet"
    artifact["arch"] = "human_presence"
    threshold = math.ceil(16 * math.log(artifact["threshold"] / (1 - artifact["threshold"])))
    saved_maps = np.load(args.run / "test_heatmaps.npy")
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        shutil.copyfile(ROOT / "model/efficientnet.yaml", work / "efficientnet.yaml")
        torch.save(artifact, work / "efficientnet.pth.tar")
        with ZipFile(args.archive) as archive:
            images = json.loads(archive.read("test/_annotations.coco.json"))["images"]
            assert saved_maps.shape == (len(images), 6, 8)
            for index, im in enumerate(images if args.verify_test else images[:1]):
                folder = work / str(index)
                folder.mkdir()
                jpeg = archive.read("test/" + im["file_name"])
                bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(
                    cv2.resize(bgr, (64, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
                )
                sample = (rgb & [248, 252, 248]).astype(np.int64) - 128
                np.save(folder / "input.npy", sample.transpose(2, 0, 1))

        def synthesize(index):
            folder = work / str(index)
            command = [
                args.sdk / "Tools/cfsai/python/bin/python3",
                "-c",
                "from cfsai_backend_max7800x.izer.izer import main; main()",
                "--device",
                "MAX78000",
                "--board-name",
                "FTHR_RevA",
                "--prefix",
                "presence",
                "--config-file",
                "../efficientnet.yaml",
                "--checkpoint-file",
                "../efficientnet.pth.tar",
                "--test-dir",
                ".",
                "--sample-input",
                "input.npy",
                "--sample-numpy-filename",
                "output",
                "--timer",
                "0",
                "--output-width",
                "8",
                "--compact-data",
                "--mexpress",
                "--no-progress",
            ]
            result = subprocess.run(
                command,
                cwd=folder,
                capture_output=True,
                text=True,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            output = folder / "presence"
            heat = np.load(output / "output.npy").reshape(6, 8)
            prob = saved_maps[index]
            expected = np.rint(16 * np.log(prob / (1 - prob))).astype(int)
            np.testing.assert_array_equal(heat, expected, err_msg=f"test frame {index + 1}")
            assert (heat.max() >= threshold) == (prob.max() >= artifact["threshold"])
            return output, expected

        if args.verify_test:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                for index, _ in enumerate(pool.map(synthesize, range(len(images))), 1):
                    if index % 10 == 0:
                        print(f"Verified {index}/{len(images)}", flush=True)
            print(f"Matched {saved_maps.size} cells and {len(images)} presence decisions.")
        else:
            output, expected = synthesize(0)
            for name in ("cnn.c", "cnn.h", "weights.h", "sampledata.h"):
                (ROOT / name).write_text((output / name).read_text().rstrip() + "\n")
            rows = [", ".join(map(str, row)) for row in expected]
            (ROOT / "model/presence_output.h").write_text(
                "/* Generated from the calibrated EfficientNetV2 integer checkpoint. */\n"
                "#pragma once\n#include <stdint.h>\n"
                f"#define PRESENCE_THRESHOLD {threshold}\n"
                "static const int8_t expected_heatmap[48] = {\n    "
                + ",\n    ".join(rows)
                + "\n};\n"
            )
            print(
                f"Generated accelerator sources and boot self-test. Signed peak threshold {threshold}."
            )


if __name__ == "__main__":
    main()

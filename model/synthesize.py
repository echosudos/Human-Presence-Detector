"""Export an EfficientNet run for the MAX78000 or compare every saved test heatmap."""

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT.parent / "Faster-Objects-More-Objects-PyTorch/runs/v3/efficientnet_deep"


def write_layout(destination, widths, size=(64, 48)):
    """The processor mask names the input channels consumed by each layer."""
    layers = yaml.safe_load((ROOT / "model/efficientnet.yaml").read_text())
    expansion = widths["expansion_channels"]
    head = widths["head_channels"]
    # This layout uses one pass across at most 64 processors. The zoo's
    # smallest transferred expand_conv also has 64 available output channels.
    if not (1 <= expansion <= 64 and 1 <= head <= 64):
        raise ValueError(
            "This single-pass layout supports expansion and head widths from 1 to 64."
        )
    for layer in layers["layers"]:
        if layer["name"] in ("project2", "project3", "project4"):
            layer["processors"] = (1 << expansion) - 1
        elif layer["name"] == "heatmap":
            layer["processors"] = (1 << head) - 1
    graph = layers["layers"]
    by_name = {layer["name"]: layer for layer in graph}
    if size == (96, 72):
        # The 27 KiB RGB input occupies most of its bank. Send the pooled
        # stem output to the upper 32 processors, away from the input.
        upper = 0xFFFFFFFF00000000
        by_name["stem"]["output_processors"] = upper
        by_name["project1"]["processors"] = upper
    elif size != (64, 48):
        raise ValueError(f"No verified input memory layout for {size}.")

    if widths.get("deep"):
        # Blocks 5 and 6 reuse the interleaved residual pattern of block 3.
        blocks = []
        previous = "project4"
        channels48 = (1 << 48) - 1
        for stage in (5, 6):
            skip = dict(
                by_name["skip3"],
                name=f"skip{stage}",
                processors=channels48,
                output_processors=channels48,
            )
            expand = dict(
                by_name["expand3"],
                name=f"expand{stage}",
                processors=channels48,
                in_sequences=previous,
            )
            project = dict(
                by_name["project3"],
                name=f"project{stage}",
                output_processors=channels48,
            )
            add = dict(
                by_name["residual3"],
                name=f"residual{stage}",
                processors=channels48,
                in_sequences=[skip["name"], project["name"]],
            )
            blocks.extend([skip, expand, project, add])
            previous = add["name"]
        position = graph.index(by_name["head"])
        graph[position:position] = blocks
        head_inputs = (1 << head) - 1
        graph[-1:-1] = [
            dict(
                by_name["head"],
                name=f"refine{i}",
                processors=head_inputs,
                out_offset=offset,
            )
            for i, offset in [(1, 0), (2, 0x2000)]
        ]
    destination.write_text(yaml.safe_dump(layers, sort_keys=False))


def prepare_frame(work, archive, image, index, size):
    folder = work / str(index)
    folder.mkdir()
    jpeg = archive.read("test/" + image["file_name"])
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(
        cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    # Match the OV7692's RGB565 precision and signed channel values.
    sample = (rgb & [248, 252, 248]).astype(np.int64) - 128
    np.save(folder / "input.npy", sample.transpose(2, 0, 1))


def synthesize_frame(
    folder, sdk, probabilities, probability_threshold, signed_threshold
):
    command = [
        sdk / "Tools/cfsai/python/bin/python3",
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
    heat = np.load(output / "output.npy").reshape(probabilities.shape)
    # Training saved sigmoid(signed_cell / 16). Recover each signed cell.
    expected = np.rint(16 * np.log(probabilities / (1 - probabilities))).astype(int)
    np.testing.assert_array_equal(
        heat, expected, err_msg=f"test frame index {folder.name}"
    )
    if (heat.max() >= signed_threshold) != (
        probabilities.max() >= probability_threshold
    ):
        raise ValueError(f"Presence decision mismatch on frame {folder.name}")
    return output, expected


def write_firmware(directory, output, expected, threshold, size):
    (directory / "model").mkdir(parents=True, exist_ok=True)
    for name in ("cnn.c", "cnn.h", "weights.h", "sampledata.h"):
        (directory / name).write_text((output / name).read_text().rstrip() + "\n")
    rows = [", ".join(map(str, row)) for row in expected]
    (directory / "model/presence_output.h").write_text(
        "/* Generated from the calibrated EfficientNetV2 integer checkpoint. */\n"
        "#pragma once\n#include <stdint.h>\n"
        f"#define PRESENCE_THRESHOLD {threshold}\n"
        f"#define PRESENCE_INPUT_WIDTH {size[0]}\n#define PRESENCE_INPUT_HEIGHT {size[1]}\n"
        f"static const int8_t expected_heatmap[{expected.size}] = {{\n    "
        + ",\n    ".join(rows)
        + "\n};\n"
    )
    print(f"Generated {directory} with signed threshold {threshold}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Use a packaged checkpoint (default: RUN/integer_model.pt)",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="COCO ZIP; defaults to checkpoint archive in workspace",
    )
    parser.add_argument("--sdk", type=Path, default=Path.home() / "analog/cfs/2.1.0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Generated source directory (default: RUN/firmware)",
    )
    parser.add_argument(
        "--verify-test",
        action="store_true",
        help="Compare every frame without writing sources",
    )
    args = parser.parse_args()
    artifact = torch.load(
        args.checkpoint or args.run / "integer_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    if not artifact["family"].startswith("efficientnet"):
        raise ValueError(
            "This hardware layout requires the EfficientNet presence graph."
        )
    archive_path = args.archive or ROOT.parent / artifact.get(
        "archive_name", "MAX.v2i.coco.zip"
    )
    artifact["arch"] = "human_presence"
    probability = artifact["threshold"]
    threshold = math.ceil(16 * math.log(probability / (1 - probability)))
    size = tuple(artifact.get("input_size", [64, 48]))
    maps = np.load(args.run / "test_heatmaps.npy")
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        widths = artifact.get("widths") or {
            "expansion_channels": 48,
            "head_channels": 32,
        }
        write_layout(work / "efficientnet.yaml", widths, size)
        torch.save(artifact, work / "efficientnet.pth.tar")
        with ZipFile(archive_path) as archive:
            images = json.loads(archive.read("test/_annotations.coco.json"))["images"]
            if maps.shape != (len(images), size[1] // 8, size[0] // 8) or not images:
                raise ValueError(
                    "Expected one saved correctly sized heatmap per test image."
                )
            frames = images if args.verify_test else images[:1]
            for index, image in enumerate(frames):
                prepare_frame(work, archive, image, index, size)

        def compare(index):
            return synthesize_frame(
                work / str(index),
                args.sdk.resolve(),
                maps[index],
                probability,
                threshold,
            )

        if args.verify_test:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                for count, _ in enumerate(pool.map(compare, range(len(images))), 1):
                    if count % 10 == 0:
                        print(f"Verified {count}/{len(images)}", flush=True)
            print(f"Matched {maps.size} cells and {len(images)} presence decisions.")
        else:
            output, expected = compare(0)
            write_firmware(
                args.output_dir or args.run / "firmware",
                output,
                expected,
                threshold,
                size,
            )


if __name__ == "__main__":
    main()

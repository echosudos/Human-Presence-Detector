"""Measure single-frame human detection on the Feather using the bundled test split."""

import argparse
import json
import math
import re
import struct
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from capture import Capture


def person_boxes(data):
    people = {c["id"] for c in data["categories"] if c["name"].lower() == "person"}
    if not people or not 1 <= len(data["images"]) <= 65535:
        raise ValueError("Expected a Person category and 1–65535 test images")
    boxes = defaultdict(list)
    for annotation in data["annotations"]:
        if annotation["category_id"] in people:
            boxes[annotation["image_id"]].append(annotation["bbox"])
    return boxes


def test_frames(archive, images, boxes, size):
    for image in images:
        jpeg = archive.read("test/" + image["file_name"])
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {image['file_name']}")
        # Match the exporter's resize and OV7692 high-byte-first RGB565.
        resized = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        b, g, r = cv2.split(resized.astype(np.uint16))
        pixels = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
        rects = boxes[image["id"]]
        payload = bytes([bool(rects)]) + pixels.astype(">u2").tobytes()
        yield image, rects, payload + struct.pack("<I", zlib.crc32(payload))


def location(image, rects, size, result):
    # One peak per detected frame, even when multiple people are annotated.
    col, row = int(result["col"]), int(result["row"])
    x, y = col * 8 + 4, row * 8 + 4
    sx, sy = size[0] / image["width"], size[1] / image["height"]
    inside = False
    same_cell = False
    nearest = math.inf
    for left, top, width, height in rects:
        cx, cy = (left + width / 2) * sx, (top + height / 2) * sy
        nearest = min(nearest, math.hypot(cx - x, cy - y))
        same_cell |= (int(cx / 8), int(cy / 8)) == (col, row)
        inside |= left * sx <= x < (left + width) * sx and top * sy <= y < (top + height) * sy
    return inside, same_cell, nearest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    args = parser.parse_args()
    with zipfile.ZipFile(Path(__file__).with_name("test.zip")) as archive, Capture(args.port, "replay") as run:
        data = json.loads(archive.read("test/_annotations.coco.json"))
        boxes = person_boxes(data)
        count = len(data["images"])
        window = run.wait_for_boot("benchmark")
        width, height = re.search(r"width=(\d+) height=(\d+)", window).groups()
        size = int(width), int(height)
        frames = test_frames(archive, data["images"], boxes, size)
        run.port.write(struct.pack("<4sH", b"TEST", count))
        ready = run.expect("TEST ready ")
        if ready != f"TEST ready n={count}":
            raise RuntimeError("Frame count mismatch")
        locations = []
        totals = Counter()
        rows = []
        for index, (image, rects, frame) in enumerate(frames, 1):
            run.port.write(frame)
            line = run.expect(f"TEST seq={index} ")
            result = dict(field.split("=") for field in line.split()[1:])
            actual, predicted = int(result["label"]), int(result["predicted"])
            if actual != bool(rects) or predicted not in (0, 1):
                raise RuntimeError(f"Invalid result for frame {index}")
            outcome = ("T" if actual == predicted else "F") + ("P" if predicted else "N")
            totals[outcome] += 1
            extra = ("", "", "")
            if outcome == "TP":
                inside, matched, distance = location(image, rects, size, result)
                locations.append((inside, matched, distance))
                extra = (int(inside), int(matched), f"{distance:.3f}")
            rows.append((index, image["id"], len(rects), actual, predicted, outcome,
                         result["peak"], result["infer_us"], result["col"], result["row"],
                         *extra, "test/" + image["file_name"]))
        summary = run.expect("TEST accuracy=")
        run.expect(f"TEST n={count} ")
        for key in ("TP", "TN", "FP", "FN"):
            if f"{key.lower()}={totals[key]}" not in summary.split():
                raise RuntimeError("Board totals disagree with per-frame results")
        run.save_csv("held-out.csv", (
            "seq", "image_id", "people", "actual", "predicted", "outcome", "peak", "infer_us",
            "col", "row", "inside_box", "centroid_cell", "distance_px", "file_name",
        ), rows)
        tp, tn, fp, fn = (totals[key] for key in ("TP", "TN", "FP", "FN"))
        for name, hits, total in (
            ("Precision", tp, tp + fp), ("Recall", tp, tp + fn),
            ("Human F1", 2 * tp, 2 * tp + fp + fn), ("Specificity", tn, tn + fp),
        ):
            print(f"{name} {hits / total:.2%}" if total else f"{name} undefined")
        if locations:
            inside, matched, distances = zip(*locations)
            print(f"LOCATION true_positives={len(locations)} inside_box={sum(inside)} "
                  f"centroid_cell={sum(matched)} mean_distance_px={np.mean(distances):.2f}")


if __name__ == "__main__":
    main()

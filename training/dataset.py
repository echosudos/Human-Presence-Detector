"""MAX v3 COCO loading, camera preprocessing and reviewed validation crops."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "MAX.v3i.coco.zip"
ARCHIVE_SHA256 = "31bec8c0300f2bbad176c3bb8ba0a87d2288cc0fa4d9149c6a05aac5da1052e0"
REVIEWED_CROPS = json.loads((HERE / "reviewed_validation_crops.json").read_text())
SEED = 3706451755
WIDTH, HEIGHT = 96, 72
STRIDE = 8


def check_dataset():
    # The crop IDs and excluded images are specific to this exact Roboflow export.
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected dataset. Restore {ARCHIVE.name} from Git.")


def paint_reduced_punishment(
    grid: np.ndarray,
    channel: int,
    center_y: int,
    center_x: int,
    radius: int = 1,
    surround_value: float = 0.3,
) -> None:
    """Set the center to 1 and raise nearby cells to at least surround_value."""
    grid_height, grid_width = grid.shape[1:]
    top = max(0, center_y - radius)
    bottom = min(grid_height, center_y + radius + 1)
    left = max(0, center_x - radius)
    right = min(grid_width, center_x + radius + 1)

    neighborhood = grid[channel, top:bottom, left:right]
    np.maximum(neighborhood, surround_value, out=neighborhood)
    grid[channel, center_y, center_x] = 1.0


def camera_input(frame, size=(WIDTH, HEIGHT), quantize=True):
    rgb = cv2.cvtColor(
        cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    )
    if quantize:
        rgb &= np.array([248, 252, 248], dtype=np.uint8)
    return rgb.transpose(2, 0, 1)


def background_crop(frame, rects, image_id, seed):
    """Use the largest sampled 4:3 crop clear of all boxes plus a safety margin."""
    rng = np.random.default_rng(seed + image_id)
    h, w = frame.shape[:2]
    for fraction in (0.625, 0.5, 0.375):
        width = max(1, int(min(w, h * 4 / 3) * fraction))
        height = max(1, width * 3 // 4)
        for _ in range(20):
            x = int(rng.integers(w + 1 - width))
            y = int(rng.integers(h + 1 - height))
            if all(
                x + width + 6 <= bx
                or x >= bx + bw + 6
                or y + height + 6 <= by
                or y >= by + bh + 6
                for bx, by, bw, bh in rects
            ):
                return frame[y : y + height, x : x + width]
    return None


class Split:
    def __init__(
        self,
        split,
        device,
        size=(WIDTH, HEIGHT),
        quantize=True,
    ):
        self.size = size
        width, height = size
        self.split = split
        with ZipFile(ARCHIVE) as z:
            data = json.loads(z.read(f"{split}/_annotations.coco.json"))
            ids = {c["id"] for c in data["categories"] if c["name"].lower() == "person"}
            if not ids:
                raise ValueError("Missing Person category")
            boxes = defaultdict(list)
            for a in data["annotations"]:
                if a["category_id"] in ids and min(a["bbox"][2:]) > 0:
                    boxes[a["image_id"]].append(a["bbox"])
            images, grids = [], []
            self.crops = []
            self.crop_ids = []
            self.rows = []
            self.sizes = []
            for im in data["images"]:
                name = f"{split}/{im['file_name']}"
                frame = self.decode(z, name)
                h, w = frame.shape[:2]
                if (w, h) != (im["width"], im["height"]):
                    raise ValueError(
                        f"COCO dimensions disagree with {name}: decoded {w}x{h}"
                    )
                rects = boxes[im["id"]]
                # These annotation-free training sources visibly contain people.
                if (
                    split == "train"
                    and not rects
                    and im["extra"]["name"] in {"174.png", "451.png", "223.png"}
                ):
                    continue
                reviewed_patch = split == "valid" and im["file_name"] in REVIEWED_CROPS
                if (split == "train" or reviewed_patch) and rects:
                    crop_id = (
                        REVIEWED_CROPS[im["file_name"]] if reviewed_patch else im["id"]
                    )
                    crop = background_crop(frame, rects, crop_id, SEED)
                    if crop is not None:
                        self.crops.append(camera_input(crop, size, quantize))
                        self.crop_ids.append(crop_id)
                images.append(camera_input(frame, size, quantize))
                grid = np.zeros((1, height // STRIDE, width // STRIDE), np.float32)
                for x, y, bw, bh in rects:
                    cx = int(
                        np.clip((x + bw / 2) * grid.shape[2] / w, 0, grid.shape[2] - 1)
                    )
                    cy = int(
                        np.clip((y + bh / 2) * grid.shape[1] / h, 0, grid.shape[1] - 1)
                    )
                    paint_reduced_punishment(grid, 0, cy, cx, 1, 0.4)
                grids.append(grid)
                self.rows.append((name, rects))
                self.sizes.append((w, h))
        if not images:
            raise ValueError(f"The {split} split contains no usable images.")
        self.images = (
            torch.from_numpy(np.stack(images)).to(device, dtype=torch.float32).sub_(128)
        )
        self.grids = torch.from_numpy(np.stack(grids)).to(device)
        self.present = self.grids.amax((1, 2, 3))

    @staticmethod
    def decode(z, name):
        frame = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode image: {name}")
        return frame


def calibration_set(valid):
    # Both annotation-free frames contain people. Calibrate on reviewed crops instead.
    if sorted(valid.crop_ids) != sorted(REVIEWED_CROPS.values()):
        raise ValueError(
            "Expected every reviewed validation crop from the recognized export"
        )
    bg = torch.from_numpy(np.stack(valid.crops)).to(valid.images).sub_(128)
    positives = valid.present.bool()
    valid.images = torch.cat([valid.images[positives], bg])
    valid.sizes = [size for size, keep in zip(valid.sizes, positives.tolist()) if keep]
    valid.sizes.extend([valid.size] * len(bg))
    valid.rows = [row for row, keep in zip(valid.rows, positives.tolist()) if keep]
    valid.rows.extend([("reviewed background crop", [])] * len(bg))
    empty_grids = torch.zeros_like(valid.grids[:1]).expand(len(bg), -1, -1, -1)
    valid.grids = torch.cat([valid.grids[positives], empty_grids])
    valid.present = valid.grids.amax((1, 2, 3))


def augment_white_balance(centered):
    """Vary temperature (red vs blue) and tint (green) before simulating RGB565."""
    shape = (len(centered), 1, 1, 1)
    enabled = torch.rand(shape, device=centered.device) < 0.5
    warm = torch.empty(shape, device=centered.device).uniform_(-0.12, 0.16)
    tint = torch.empty_like(warm).uniform_(-0.06, 0.12)
    gains = torch.cat([1 + warm, 1 + tint, 1 - warm], dim=1)
    rgb = ((centered + 128) * torch.where(enabled, gains, 1.0)).round().clamp_(0, 255)
    step = rgb.new_tensor([8, 4, 8]).view(1, 3, 1, 1)
    return torch.floor(rgb / step) * step - 128

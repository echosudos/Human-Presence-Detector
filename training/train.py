"""Fine-tune the ADI backbone, then expand the best deep detector for the Feather."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dataset import (
    ARCHIVE,
    SEED,
    WIDTH,
    HEIGHT,
    Split,
    augment_white_balance,
    calibration_set,
    check_dataset,
)
from network import ADI, DEEP, HERE, LARGE, PresenceNet, load_integer_model

BATCH_SIZE = 128
WARMUP = 15
RATES = {DEEP: 0.001, LARGE: 0.00035}


def choose_device(requested):
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        # PyTorch exposes AMD ROCm devices through the torch.cuda API.
        names = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        for index, name in enumerate(names):
            if torch.version.hip and "9060 XT" in name.upper():
                print(f"GPU {index} — {name}", flush=True)
                return f"cuda:{index}"
        if requested == "gpu" and names:
            print(f"GPU 0 — {names[0]}", flush=True)
            return "cuda:0"
    if requested == "gpu":
        raise RuntimeError(
            "PyTorch cannot see a GPU. Check the driver and PyTorch installation."
        )
    print("RX 9060 XT unavailable to ROCm PyTorch. Using CPU.", flush=True)
    return "cpu"


def cell_loss(logits, targets):
    """Single-channel form of the FOMO weighted focal loss."""
    positive = targets >= 0.99
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    with torch.no_grad():
        p = logits.sigmoid()
        pt = targets * p + (1 - targets) * (1 - p)
        modulation = (1 - pt).square()
    weights = torch.where(positive, 200.0, 0.9)
    focal = (bce * modulation * weights).sum() / positive.sum().clamp(min=1).float()
    return focal + 1e-6 * logits.square().mean()


@torch.no_grad()
def predict(model, split):
    model.eval()
    divisor = 1 if model.simulate else 128
    return torch.cat(
        [
            model(batch / divisor).sigmoid()[:, 0].cpu()
            for batch in split.images.split(64)
        ]
    ).numpy()


def choose_threshold(maps, split):
    scores = maps.max((1, 2))
    labels = split.present.cpu().numpy().astype(bool)
    # Balanced accuracy gives empty scenes equal importance despite class imbalance.
    # For equivalent decisions use the middle of the available score interval.
    levels = np.unique(np.r_[0.0, scores, 1.0])
    candidates = (levels[1:] + levels[:-1]) / 2

    def rank(t):
        pred = scores >= t
        return (pred[labels].mean() + (~pred[~labels]).mean(), -abs(t - 0.5))

    return float(max(candidates, key=rank))


def peak_hits(maps, split):
    hits = []
    for heat, (_, rects), (width, height) in zip(maps, split.rows, split.sizes):
        if rects:
            y, x = np.unravel_index(heat.argmax(), heat.shape)
            px, py = (
                (x + 0.5) * width / heat.shape[1],
                (y + 0.5) * height / heat.shape[0],
            )
            hits.append(
                any(bx <= px < bx + w and by <= py < by + h for bx, by, w, h in rects)
            )
    return hits


def train_stage(family, output, device, epochs):
    out = output / family
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "integer_model.pt"
    torch.manual_seed(SEED)
    train_set = Split("train", device, quantize=False)
    valid = Split("valid", device)
    calibration_set(valid)
    if valid.present.unique().numel() != 2:
        raise ValueError(
            "Calibration needs both annotated people and genuinely empty validation frames."
        )
    backgrounds = train_set.images[:0]
    if train_set.crops:
        backgrounds = (
            torch.from_numpy(np.stack(train_set.crops)).to(train_set.images).sub_(128)
        )
    original_count = len(train_set.rows)
    train_set.images = torch.cat([train_set.images, backgrounds])
    train_set.grids = torch.cat(
        [
            train_set.grids,
            torch.zeros_like(train_set.grids[:1]).expand(len(backgrounds), -1, -1, -1),
        ]
    )
    train_set.present = train_set.grids.amax((1, 2, 3))
    model = PresenceNet(family)
    if family == DEEP:
        model.initialize_from_adi()
    else:
        model.initialize_from_deep(output / DEEP / "integer_model.pt")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=RATES[family], weight_decay=0.001
    )
    negatives = torch.where(train_set.present[:original_count] == 0)[0]
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        progress = max(0, epoch - WARMUP) / max(1, epochs - WARMUP)
        rate = (
            RATES[family]
            * min(1, (epoch + 1) / max(1, WARMUP))
            * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
        )
        for group in optimizer.param_groups:
            group["lr"] = rate
        # Show the scarce empty frames more often.
        repeats = negatives.repeat(
            max(0, len(train_set.rows) // (8 * max(len(negatives), 1)) - 1)
        )
        crop_indices = (
            original_count
            + torch.randperm(len(backgrounds), device=device)[: original_count // 2]
        )
        indices = torch.cat(
            [torch.arange(original_count, device=device), repeats, crop_indices]
        )
        for batch in indices[torch.randperm(len(indices), device=device)].split(
            BATCH_SIZE
        ):
            pixels = train_set.images[batch]
            pixels = augment_white_balance(pixels)
            inputs, targets = pixels / 128, train_set.grids[batch]
            if torch.rand(()).item() < 0.5:
                inputs, targets = inputs.flip(-1), targets.flip(-1)
            logits = model(inputs)
            grid_loss = cell_loss(logits, targets)
            frame_loss = F.binary_cross_entropy_with_logits(
                logits.amax((1, 2, 3)), train_set.present[batch]
            )
            loss = grid_loss / 20 + frame_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        maps = predict(model, valid)
        score = maps.max((1, 2)).clip(1e-6, 1 - 1e-6)
        truth = valid.present.cpu().numpy().astype(bool)
        balanced_loss = (
            -(np.log(score[truth]).mean() + np.log1p(-score[~truth]).mean()) / 2
        )
        # Also reward a peak on a person (within a labelled box) for positive frames.
        hit = peak_hits(maps, valid)
        quality = balanced_loss + 1 - np.mean(hit)
        if quality < best:
            best = quality
            torch.save(
                dict(
                    family=family,
                    source=ADI.name,
                    widths=model.widths,
                    epoch=epoch + 1,
                    input_size=[WIDTH, HEIGHT],
                    archive_name=ARCHIVE.name,
                    white_balance=True,
                    validation_quality=float(quality),
                    state_dict=model.integer_state(),
                ),
                checkpoint,
            )
        print(
            f"{family} epoch {epoch + 1}/{epochs} validation loss {balanced_loss:.3f} "
            f"peak in person {np.mean(hit):.3f}",
            flush=True,
        )

    model, artifact = load_integer_model(checkpoint, device)
    threshold = choose_threshold(predict(model, valid), valid)
    artifact["threshold"] = threshold
    torch.save(artifact, checkpoint)
    print(f"Selected {family} epoch {artifact['epoch']} -> {checkpoint}", flush=True)
    return model, threshold


def evaluate(model, threshold, device, out):
    test = Split("test", device)
    maps = predict(model, test)
    np.save(out / "test_heatmaps.npy", maps)
    truth = test.present.cpu().numpy().astype(bool)
    predicted = maps.max((1, 2)) >= threshold
    results = {
        "test_frames": len(truth),
        "tp": int((truth & predicted).sum()),
        "tn": int((~truth & ~predicted).sum()),
        "fp": int((~truth & predicted).sum()),
        "fn": int((truth & ~predicted).sum()),
        "accuracy": float((truth == predicted).mean()),
        "threshold": threshold,
        "signed_threshold": math.ceil(16 * math.log(threshold / (1 - threshold))),
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per stage")
    parser.add_argument("--output", type=Path, default=HERE.parent / "build/training")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if any((args.output / stage / "integer_model.pt").exists() for stage in RATES):
        parser.error(
            "This run already has a checkpoint. Choose a fresh --output directory."
        )
    check_dataset()
    device = choose_device(args.device)
    print(
        f"Training on {device} with seed {SEED}. Epochs per stage = {args.epochs}",
        flush=True,
    )
    print(f"Stage 1/2 — {ADI.name} to deep detector", flush=True)
    train_stage(DEEP, args.output, device, args.epochs)
    print("Stage 2/2 — trained deep detector to large detector", flush=True)
    model, threshold = train_stage(LARGE, args.output, device, args.epochs)
    evaluate(model, threshold, device, args.output / LARGE)


if __name__ == "__main__":
    main()

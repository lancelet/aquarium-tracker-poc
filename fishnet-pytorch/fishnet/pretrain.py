#!/usr/bin/env python3
"""Pre-train the network on unlabelled real frames: hide half of each crop in square cells and fill them in.

    python -m fishnet.pretrain --pool /data/fishnet/real/pool-train --val-pool /data/fishnet/real/pool-val --out /data/fishnet/runs/pre-a

The network is given the masked crop and scored, on the hidden cells only, against the crop itself. Each crop
draws its own cell size (16, 32 or 64 pixels). Writes OUT/model.pt (and last.pt to resume from), log.jsonl, run.json
and, at each validation, sample.jpg: the crop, what the network was shown and what it made, for eight crops.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from .common import Average, cosine, cycle, log_line, save, start_run
from .data import RealCrops, photometric
from .losses import hide_cells, picture_loss
from .model import FishNet


def prepare(crops, dev, strength):
    x = crops.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if strength:
        x = photometric(x[:, None], strength)[:, 0]
    return (x - C.MEAN) / C.STD


def sample_picture(path, x, masked, pred, hidden, n=8):
    un = lambda t: ((t[:n].float() * C.STD + C.MEAN).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    filled = torch.where(hidden, pred.float(), x)
    rows = [np.concatenate(list(un(t)), 1) for t in (x, masked, filled)]
    cv2.imwrite(path, np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--val-pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--share", type=float, default=1.0, help="use only this share of the pool's frames (to see how much footage is needed)")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model = FishNet().to(dev).to(memory_format=torch.channels_last)
    average = Average(model)
    optimiser = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.01)
    start_run(a.out, a, model)

    train = RealCrops(a.pool, a.size)
    train.n = max(1, int(train.n * a.share))
    loader = cycle(DataLoader(train, a.batch, num_workers=a.workers, drop_last=True, pin_memory=True, persistent_workers=a.workers > 0))
    val = [b for b in DataLoader(RealCrops(a.val_pool, a.size, length=256, fixed=True), 32, num_workers=min(a.workers, 4))]
    gen = torch.Generator(device=dev).manual_seed(1)

    step, last = 0, os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), average.model.load_state_dict(ck["ema"]), optimiser.load_state_dict(ck["optimiser"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)

    running = 0.0
    while step < a.steps:
        for g in optimiser.param_groups:
            g["lr"] = a.lr * cosine(step, a.steps, 500)
        x = prepare(next(loader), dev, 0.5).contiguous(memory_format=torch.channels_last)
        masked, hidden = hide_cells(x)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pred, _ = model(masked, picture=True)
        loss = picture_loss(pred, x, hidden)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        average.update(model, step)
        step += 1
        running += loss.item()
        if step % 100 == 0:
            log_line(a.out, {"step": step, "loss": running / 100, "lr": optimiser.param_groups[0]["lr"]})
            running = 0.0
        if step % a.every == 0 or step == a.steps:
            total = 0.0
            with torch.no_grad():
                for i, crops in enumerate(val):
                    x = prepare(crops, dev, 0)
                    masked, hidden = hide_cells(x, gen)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pred, _ = average.model(masked, picture=True)
                    total += picture_loss(pred, x, hidden).item()
                    if i == 0:
                        sample_picture(os.path.join(a.out, "sample.jpg"), x, masked, pred, hidden)
            log_line(a.out, {"step": step, "val_loss": total / len(val)})
            save(last, model, average, optimiser, step)
    save(os.path.join(a.out, "model.pt"), model, average, optimiser, step, {"kind": "pretrain"})
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())

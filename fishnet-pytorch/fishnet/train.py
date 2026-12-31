#!/usr/bin/env python3
"""Train the network on the labelled synthetic sequences, with the hidden-cells task on real frames alongside.

    python -m fishnet.train --packed /data/fishnet/packed --val set3-0309,set3-0312 --real-pool /data/fishnet/real/pool-train \\
        --init /data/fishnet/runs/pre-a/model.pt --out /data/fishnet/runs/a

Each step takes `--pairs` pairs of windows of `--frames` consecutive frames, cropped to `--size`, runs the network
over each window with its recurrent state carried from frame to frame, and scores every output against the labels
(fishnet.losses). With --real-pool it also fills in hidden cells of real crops and of some of the step's synthetic
frames, through the same network, so that its features stay good for real pictures while the labels are synthetic.

Writes OUT/model.pt (and last.pt to resume from), log.jsonl, run.json.
"""
import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

from . import config as C
from .common import Average, cosine, cycle, log_line, save, start_run
from .data import RealCrops, SyntheticPairs, collate_pairs, hide_fish, load_sequences, photometric
from .losses import WEIGHTS, hide_cells, losses, picture_loss, targets
from .model import FishNet, load_weights


def to_device(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


def frames_of(batch, strength):
    """The batch's pictures as network input: (windows * frames, 3, S, S)."""
    x = batch["rgb"].permute(0, 1, 4, 2, 3).float() / 255.0
    if strength:
        x = photometric(x, strength)
    return ((x - C.MEAN) / C.STD).flatten(0, 1).contiguous(memory_format=torch.channels_last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True)
    ap.add_argument("--val", default="", help="comma-separated sequences held out")
    ap.add_argument("--real-pool")
    ap.add_argument("--init")
    ap.add_argument("--init-which", default="trunk", choices=["all", "trunk", "encoder"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--encoder-lr", type=float, default=1.0, help="the encoder's learning rate as a share of --lr")
    ap.add_argument("--picture-weight", type=float, default=2.0)
    ap.add_argument("--picture-batch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--augment", type=float, default=1.0)
    ap.add_argument("--attention", type=int, default=0, help="attention blocks at 1/32")
    ap.add_argument("--pair", action="store_true", help="a second stem that sees each frame beside the one before")
    ap.add_argument("--fins", action="store_true", help="outputs and losses for fins: fin membrane or not, motion at full size")
    ap.add_argument("--hide", type=float, default=0.0, help="share of windows in which part of a fish is covered for a few frames")
    ap.add_argument("--favour", default="", help="e.g. set5=4,set4=2: draw sequences whose names start so that many times as often")
    ap.add_argument("--leave-out", default="", help="prefixes of sequence names not to train on")
    ap.add_argument("--weigh", default="", help="e.g. fins=0.1: loss weights other than those of losses.WEIGHTS")
    a = ap.parse_args()
    for k, v in (kv.split("=") for kv in a.weigh.split(",") if kv):
        WEIGHTS[k] = float(v) if k in WEIGHTS else sys.exit(f"no loss called {k}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    torch.backends.cudnn.benchmark = True
    held = [n for n in a.val.split(",") if n]
    seqs = load_sequences(a.packed)
    train_seqs, val_seqs = [s for s in seqs if s.meta["name"] not in held], [s for s in seqs if s.meta["name"] in held]
    train_seqs = [s for s in train_seqs if not any(s.meta["name"].startswith(p) for p in a.leave_out.split(",") if p)]
    favour = {k: float(v) for k, v in (kv.split("=") for kv in a.favour.split(",") if kv)}
    assert len(val_seqs) == len(held), "a held-out sequence is not packed"
    print(f"training on {len(train_seqs)} sequences ({sum(s.frames for s in train_seqs)} frames, {sum(s.meta['has_flow'] for s in train_seqs)} with motion); "
          f"held out: {[s.meta['name'] for s in val_seqs]}", flush=True)

    arch = {"attention": a.attention, "pair": a.pair, "fins": a.fins}
    model = FishNet(**arch).to(dev).to(memory_format=torch.channels_last)
    if a.init:
        missing = load_weights(model, a.init, a.init_which)
        print(f"started from {a.init} ({a.init_which}); not loaded: {sorted({m.split('.')[0] for m in missing})}", flush=True)

    average = Average(model)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimiser = torch.optim.AdamW([{"params": enc, "scale": a.encoder_lr}, {"params": rest, "scale": 1.0}], a.lr, weight_decay=0.01)
    start_run(a.out, a, model)

    loader = cycle(DataLoader(SyntheticPairs(train_seqs, a.frames, a.size, favour=favour), a.pairs, num_workers=a.workers, collate_fn=collate_pairs,
                              drop_last=True, pin_memory=True, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None))
    real = cycle(DataLoader(RealCrops(a.real_pool, 384), a.picture_batch, num_workers=min(a.workers, 6), drop_last=True, pin_memory=True,
                            persistent_workers=a.workers > 0)) if a.real_pool else None
    val = [b for b in DataLoader(SyntheticPairs(val_seqs, a.frames, a.size, length=24, fixed=True), 2, num_workers=min(a.workers, 4),
                                 collate_fn=collate_pairs)] if val_seqs else []

    step, last = 0, os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), average.model.load_state_dict(ck["ema"]), optimiser.load_state_dict(ck["optimiser"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)

    sums, count, t_start = {}, 0, time.time()
    while step < a.steps:
        for g in optimiser.param_groups:
            g["lr"] = a.lr * g["scale"] * cosine(step, a.steps, 1000)
        batch = to_device(next(loader), dev)
        if a.hide:
            hide_fish(batch, a.hide)
        x = frames_of(batch, a.augment)
        tgt = targets(batch)
        with torch.autocast(**amp):
            out, _ = model(x, frames=a.frames)
        parts, total = losses(out, tgt)
        optimiser.zero_grad(set_to_none=True)
        total.backward()
        del out, tgt
        if real is not None:
            crops = next(real).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            crops = (photometric(crops[:, None], 0.5)[:, 0] - C.MEAN) / C.STD
            m = (a.size - 384) // 2
            own = x[::a.frames, :, m:m + 384, m:m + 384]                          # the first frame of each window
            both = torch.cat([crops, own], 0).contiguous(memory_format=torch.channels_last)
            masked, hidden = hide_cells(both)
            with torch.autocast(**amp):
                pred, _ = model(masked, picture=True)
            parts["picture"] = picture_loss(pred, both, hidden)
            (a.picture_weight * parts["picture"]).backward()          # a second pass, so the two never share memory
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if torch.isfinite(norm):
            optimiser.step()
            average.update(model, step)
        step += 1
        for k, v in list(parts.items()) + [("total", total), ("grad", norm)]:
            sums[k] = sums.get(k, 0.0) + float(v.detach())
        count += 1
        if step % 100 == 0:
            log_line(a.out, {"step": step, **{k: v / count for k, v in sums.items()}, "lr": optimiser.param_groups[1]["lr"],
                             "s_per_step": (time.time() - t_start) / count,
                             "gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0})
            sums, count, t_start = {}, 0, time.time()
        if step % a.every == 0 or step == a.steps:
            if val:
                vs = {}
                with torch.no_grad():
                    for b in val:
                        b = to_device(b, dev)
                        with torch.autocast(**amp):
                            out, _ = average.model(frames_of(b, 0), frames=a.frames)
                        parts, total = losses(out, targets(b))
                        for k, v in list(parts.items()) + [("total", total)]:
                            vs[k] = vs.get(k, 0.0) + float(v) / len(val)
                log_line(a.out, {"step": step, **{"val_" + k: v for k, v in vs.items()}})
            save(last, model, average, optimiser, step, {"arch": arch})
    save(os.path.join(a.out, "model.pt"), model, average, optimiser, step, {"kind": "train", "held_out": held, "arch": arch})
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())

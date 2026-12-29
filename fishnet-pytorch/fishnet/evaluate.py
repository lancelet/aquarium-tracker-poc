#!/usr/bin/env python3
"""Score a trained network on labelled synthetic sequences, whole frames from first to last.

    python -m fishnet.evaluate --model RUN/model.pt --packed /data/fishnet/packed --seqs set3-0309,set3-0312 --out RUN/eval

Writes OUT/metrics.json: per sequence, finding fish, masks, key points, motion, length and sex (fishnet.metrics.Frames)
and following them (fishnet.metrics.tracking), the latter with and without joining broken tracks. --oracle scores the
labels themselves put through the same decoding and tracker, which is the ceiling, into OUT/oracle.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from . import config as C
from .data import Sequence
from .decode import decode
from .infer import Runner, drop_short, follow
from .tracker import Tracker
from .metrics import Frames, reach_of, tracking, truth_of


def as_outputs(tg):
    """Targets (fishnet.losses.targets) written as the network's outputs would be if it were exactly right."""
    big = 20.0
    sign = lambda m: (m.float() * 2 - 1) * big
    return {"fish": sign(tg["fish"]), "body": sign(tg["body"]), "amodal": sign(tg["amodal"]), "centre": torch.logit(tg["heat"].clamp(1e-4, 1 - 1e-4)),
            "offset": tg["offset"], "flow": tg["flow"], "kpt": tg["kpt"], "uv": torch.logit(tg["uv"].clamp(1e-4, 1 - 1e-4)),
            "attr": torch.cat([tg["attr"][:, :1], sign(tg["attr"][:, 1:2] > 0.5), tg["attr"][:, 2:]], 1),
            "emb": torch.nn.functional.one_hot(tg["ids_h"] % 16, 16).permute(0, 3, 1, 2).float()}


def label_outputs(seq, t, dev):
    """The labels of frame t as the network's outputs, to test everything downstream of the network."""
    from .data import cut_window
    from .losses import targets
    H, W = seq.height, seq.width
    S = max(H, W) + (-max(H, W)) % 64
    win = cut_window(seq, t, 1, ((S - 1) / 2, (S - 1) / 2), 1.0, 0.0, False, S)
    out = as_outputs(targets({k: torch.from_numpy(v)[None].to(dev) for k, v in win.items()}))
    return {k: v[..., :H, :W] if k in C.FULL else v[..., :(H + 1) // 2, :(W + 1) // 2] for k, v in out.items()}


def score_sequence(seq, outputs, dev, min_frames=5, centre_at=0.3, start_at=0.4, **how):
    K, T = seq.fish, seq.frames
    arr, tab = seq.arrays, seq.tab
    frames, per_frame, truths = Frames(), [], []
    for t, out in outputs:
        fish, label = decode(out, centre_at=centre_at, **how)
        truth = truth_of(tab, t, K)
        ids = torch.from_numpy(np.ascontiguousarray(arr["ids"][t])).to(dev)
        flags = torch.from_numpy(np.ascontiguousarray(arr["flags"][t])).to(dev)
        flow = torch.from_numpy(np.ascontiguousarray(arr["flow"][t]).astype(np.float32)).to(dev) if "flow" in arr else None
        frames.add(fish, label, out, truth, ids, flags, flow, tab["com"][t + 1, :K] if t + 1 < T else None, tab["com"][t - 1, :K] if t else None)
        per_frame.append(fish)
        truths.append([(k, float(truth["com"][k, 0]), float(truth["com"][k, 1]), float(reach_of(truth["size"][k])), bool(truth["wanted"][k]))
                       for k in range(K) if truth["present"][k] and tab["com_vis"][t, k] != C.COM_OUT])
    result = frames.summary()
    for name, join in (("tracking", True), ("tracking_without_joining", False)):
        ids = drop_short(follow(per_frame, Tracker(new_at=start_at), join=join), min_frames)
        pred = [[(int(i), float(f["xy"][j, 0]), float(f["xy"][j, 1])) for j, i in enumerate(frame) if i] for f, frame in zip(per_frame, ids)]
        result[name] = tracking(pred, truths)
    result["frames"], result["fish"] = T, K
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--packed", required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--centre-at", type=float, default=0.3)
    ap.add_argument("--start-at", type=float, default=0.4)
    ap.add_argument("--min-frames", type=int, default=5)
    ap.add_argument("--restart", type=int, default=0, help="forget the recurrent state every so many frames")
    ap.add_argument("--name", default="metrics")
    ap.add_argument("--merge", default="near", choices=("near", "vote"))
    ap.add_argument("--no-rescue", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runner = None if a.oracle else Runner(a.model, restart=a.restart)
    dev = runner.dev if runner else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for name in a.seqs.split(","):
        seq = Sequence(os.path.join(a.packed, name))
        if a.frames:
            seq.frames = min(seq.frames, a.frames)
        outputs = ((t, label_outputs(seq, t, dev)) for t in range(seq.frames)) if a.oracle else runner.outputs(seq.arrays["rgb"][:seq.frames])
        results[name] = score_sequence(seq, outputs, dev, a.min_frames, a.centre_at, a.start_at,
                                       **({} if a.oracle else {"merge": a.merge, "rescue": not a.no_rescue}))
        r = results[name]
        print(f"{name}: f1 {r['f1']:.3f} (p {r['precision']:.3f} r {r['recall']:.3f}) mask IoU {r['mask_iou_of_found_mean']:.3f} PQ {r['panoptic_quality']:.3f} "
              f"motion {r['motion_from_last_frame_error_px']:.2f} px, MOTA {r['tracking']['mota']:.3f} IDF1 {r['tracking']['idf1']:.3f} switches {r['tracking']['identity_switches']}", flush=True)
    with open(os.path.join(a.out, "oracle.json" if a.oracle else a.name + ".json"), "w") as fh:
        json.dump({"model": a.model, "commit": os.environ.get("GIT_COMMIT", "unknown"), "centre_at": a.centre_at, "start_at": a.start_at,
                   "min_frames": a.min_frames, "restart": a.restart, "merge": a.merge, "rescue": not a.no_rescue, "sequences": results}, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())

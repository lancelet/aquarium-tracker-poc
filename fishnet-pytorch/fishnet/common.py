"""Things both training scripts use."""
import copy
import json
import math
import os
import sys
import time

import torch


def cosine(step, steps, warmup):
    """Learning-rate factor: a linear rise over `warmup` steps, then half a cosine down to 2%."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


class Average:
    """A second copy of the weights that follows the trained ones slowly; it is the one evaluated and kept."""

    def __init__(self, model, decay=0.999):
        self.model, self.decay = copy.deepcopy(model).eval().requires_grad_(False), decay

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for a, p in zip(self.model.parameters(), model.parameters()):
            a.lerp_(p.detach(), 1 - d)


def start_run(out, args, model):
    os.makedirs(out, exist_ok=True)
    info = {"command": " ".join(sys.argv), "args": vars(args), "commit": os.environ.get("GIT_COMMIT", "unknown"),
            "parameters": sum(p.numel() for p in model.parameters()), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "run.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps(info), flush=True)


def save(path, model, average, optimiser, step, extra=None):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "ema": average.model.state_dict(), "optimiser": optimiser.state_dict(), "step": step,
                "commit": os.environ.get("GIT_COMMIT", "unknown"), **(extra or {})}, tmp)
    os.replace(tmp, path)


def cycle(loader):
    while True:
        yield from loader


def log_line(out, record):
    with open(os.path.join(out, "log.jsonl"), "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in record.items()), flush=True)

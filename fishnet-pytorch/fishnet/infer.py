"""Run a trained network over a sequence of frames, one at a time with its state carried along, and follow the fish."""
import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .decode import body_length, decode
from .model import FishNet, load_weights, normalise
from .tracker import Tracker, stitch


class Runner:
    def __init__(self, checkpoint, device=None, restart=0):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.restart = restart                               # forget the recurrent state every so many frames (0: never)
        arch = torch.load(checkpoint, map_location="cpu", weights_only=False).get("arch", {})
        self.model = FishNet(**arch).to(self.dev).to(memory_format=torch.channels_last).eval()
        missing = load_weights(self.model, checkpoint, "all")
        assert not missing, f"checkpoint lacks {missing[:3]}"

    @torch.no_grad()
    def outputs(self, frames):
        """Yields (t, the network's heads as float32, cut back to the frame's size) for each frame of `frames`
        ((T, H, W, 3) uint8, RGB)."""
        state = None
        for t in range(len(frames)):
            if self.restart and t % self.restart == 0:
                state = None
            x = torch.from_numpy(np.ascontiguousarray(frames[t])).to(self.dev).permute(2, 0, 1)[None]
            H, W = x.shape[2:]
            x = F.pad(normalise(x), (0, -W % 32, 0, -H % 32), mode="replicate").contiguous(memory_format=torch.channels_last)
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                out, state = self.model(x, state)
            yield t, {k: (v[..., :H, :W] if k in C.ALL_FULL else v[..., :(H + 1) // 2, :(W + 1) // 2]).float() for k, v in out.items()}


def follow(per_frame, tracker=None, join=True):
    """per_frame: the `fish` dicts of decode, in frame order. Returns, per frame, the track id of each fish (0 for a
    fish that started no track), after joining broken tracks if `join`."""
    tracker = tracker or Tracker()
    ids = []
    for t, fish in enumerate(per_frame):
        length = body_length(fish["kpt"]).clamp(min=30.0) if len(fish["xy"]) else torch.zeros(0)
        ids.append(tracker.step(t, fish["xy"].numpy(), fish["fwd"].numpy(), fish["bwd"].numpy(), fish["emb"].numpy(), length.numpy(), fish["score"].numpy()))
    if join and tracker.rows:
        sums = {}
        for t, fish in enumerate(per_frame):
            for j, tid in enumerate(ids[t]):
                if tid:
                    sums[int(tid)] = sums.get(int(tid), 0) + fish["emb"][j].numpy()
        embs = {tid: v / max(np.linalg.norm(v), 1e-9) for tid, v in sums.items()}
        rename = stitch(tracker.rows, embs)
        ids = [np.array([rename.get(int(i), 0) for i in frame], np.int64) for frame in ids]
    return ids


def drop_short(ids, min_frames=5):
    """Forget tracks seen in fewer than `min_frames` frames: their fish become 0."""
    count = {}
    for frame in ids:
        for i in frame:
            count[int(i)] = count.get(int(i), 0) + 1
    return [np.array([i if i and count[int(i)] >= min_frames else 0 for i in frame], np.int64) for frame in ids]

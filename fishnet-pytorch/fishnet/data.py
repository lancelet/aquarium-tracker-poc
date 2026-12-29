"""Loaders: windows of consecutive frames cut from packed synthetic sequences, and crops of real frames.

A synthetic item is a pair of windows from one sequence, some seconds apart, the second aimed at a fish that is in
the first. That gives the identity loss the same fish at two distant times. Each window has its own crop: a
rotation, scale and possibly a mirror image, the same for all its frames.

Points are in pixel-index coordinates here (the centre of the top-left pixel is 0, 0): the label files' minus a half.
"""
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import config as C
from .real import open_store

ARRAYS = ("rgb", "ids", "flags", "flow", "uv")


class Sequence:
    def __init__(self, path):
        self.path = path
        with open(os.path.join(path, "meta.json")) as fh:
            self.meta = json.load(fh)
        tab = np.load(os.path.join(path, "tables.npz"))
        self.tab = {k: tab[k] for k in tab.files}
        self.tab["com"] = self.tab["com"] - 0.5
        self.tab["kpt"] = self.tab["kpt"].copy()
        self.tab["kpt"][..., :2] -= 0.5
        self.frames, self.height, self.width, self.fish = (self.meta[k] for k in ("frames", "height", "width", "fish"))
        self._arrays = None

    @property
    def arrays(self):
        if self._arrays is None:                                  # opened in the worker that uses them
            self._arrays = {k: np.load(os.path.join(self.path, k + ".npy"), mmap_mode="r")
                            for k in ARRAYS if os.path.exists(os.path.join(self.path, k + ".npy"))}
        return self._arrays


def load_sequences(root, names=None):
    names = names if names is not None else sorted(n for n in os.listdir(root) if os.path.exists(os.path.join(root, n, "meta.json")))
    return [Sequence(os.path.join(root, n)) for n in names]


def crop_matrix(centre, scale, angle, mirror, size):
    """(A, b) with destination = A @ source + b: `centre` goes to the middle of a size x size crop."""
    c, s = np.cos(angle), np.sin(angle)
    A = scale * np.array([[c, -s], [s, c]]) @ np.diag([-1.0 if mirror else 1.0, 1.0])
    return A, (size - 1) / 2 - A @ np.asarray(centre, np.float64)


def warp(src, A, b, size, nearest):
    """Resample `src` (H, W[, up to 4 channels]) into the crop, reading only the part of it that the crop covers."""
    h, w = src.shape[:2]
    corners = np.array([[0, 0], [size - 1, 0], [0, size - 1], [size - 1, size - 1]], np.float64)
    back = (corners - b) @ np.linalg.inv(A).T
    x0, y0 = np.floor(back.min(0)).astype(int) - 2
    x1, y1 = np.ceil(back.max(0)).astype(int) + 3
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    channels = src.shape[2:]
    if x1 <= x0 or y1 <= y0:
        return np.zeros((size, size) + channels, np.float32 if src.dtype == np.float16 else src.dtype)
    roi = np.ascontiguousarray(src[y0:y1, x0:x1])
    if roi.dtype == np.float16:
        roi = roi.astype(np.float32)
    M = np.concatenate([A, (b + A @ np.array([x0, y0], np.float64))[:, None]], 1)
    return cv2.warpAffine(roi, M, (size, size), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def centre_sigma(size_px):
    return float(np.clip(0.045 * size_px, 2.5, 16.0))


def asked_for(tab, t, k):
    """A fish the network is asked to find: some of it is seen, and it is neither tiny nor nearly all hidden."""
    return bool(tab["present"][t, k]) and not tab["unscored"][t, k] and tab["occlusion"][t, k] <= 0.85 and tab["com_vis"][t, k] != C.COM_OUT


def cut_window(seq, t0, frames, centre, scale, angle, mirror, size):
    """One window as arrays: the crop of every frame, and the fish tables moved into the crop."""
    A, b = crop_matrix(centre, scale, angle, mirror, size)
    arr, tab, K = seq.arrays, seq.tab, seq.fish
    has_flow = "flow" in arr
    out = {"rgb": np.zeros((frames, size, size, 3), np.uint8), "ids": np.zeros((frames, size, size), np.uint8),
           "flags": np.zeros((frames, size, size), np.uint8), "heat": np.zeros((frames, size, size), np.uint8),
           "flow": np.zeros((frames, size, size, 4), np.float16), "uv": np.zeros((frames, size, size, 3), np.uint8),
           "com": np.zeros((frames, C.K_MAX, 2), np.float32), "kpt": np.zeros((frames, C.K_MAX, len(C.KEYPOINTS), 3), np.float32),
           "seen": np.zeros((frames, C.K_MAX), bool), "attr": np.zeros((frames, C.K_MAX, len(C.ATTRS)), np.float32)}
    for i in range(frames):
        t = t0 + i
        out["rgb"][i] = warp(arr["rgb"][t], A, b, size, False)
        ids = warp(arr["ids"][t], A, b, size, True)
        flags = warp(arr["flags"][t], A, b, size, True)
        if has_flow:
            f = warp(arr["flow"][t], A, b, size, True)
            f = np.concatenate([f[..., :2] @ A.T, f[..., 2:] @ A.T], -1)
            uv = warp(arr["uv"][t], A, b, size, True)
            if mirror:
                uv[..., 1] = np.where(flags & C.UV, 255 - uv[..., 1], 0)
            out["flow"][i], out["uv"][i] = f, uv
        com = tab["com"][t] @ A.T + b
        kpt = tab["kpt"][t].copy()
        kpt[..., :2] = kpt[..., :2] @ A.T + b
        if mirror:
            kpt = kpt[:, list(C.MIRROR)]
        heat = np.zeros((size, size), np.float32)
        for k in range(K):
            if not tab["present"][t, k] or tab["com_vis"][t, k] == C.COM_OUT:
                continue
            cx, cy = int(round(com[k, 0])), int(round(com[k, 1]))
            if not (0 <= cx < size and 0 <= cy < size):
                continue
            sigma = centre_sigma(tab["size"][t, k] * scale)
            r = int(np.ceil(3 * sigma))
            ys, xs = np.mgrid[max(cy - r, 0):min(cy + r + 1, size), max(cx - r, 0):min(cx + r + 1, size)]
            g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
            if asked_for(tab, t, k):
                np.maximum(heat[ys, xs], g, out=g)
                heat[ys, xs] = g
            else:
                flags[ys[g > 0.1], xs[g > 0.1]] |= C.NO_CENTRE
        out["heat"][i] = np.rint(heat * 255)
        out["ids"][i], out["flags"][i] = ids, flags
        out["com"][i, :K], out["kpt"][i, :K], out["seen"][i, :K] = com, kpt, tab["present"][t]
        out["attr"][i, :K] = np.stack([np.log(np.maximum(tab["length_mm"], 1.0) / C.LENGTH_REF_MM), tab["sex"].astype(np.float32),
                                       tab["girth"][:, 0] - 1, tab["girth"][:, 1] - 1, tab["depth"][t] * 10], -1)
    out["has_flow"], out["has_body"] = np.array(has_flow), np.array(bool(seq.meta["has_body"]))
    return out


class SyntheticPairs(Dataset):
    def __init__(self, sequences, frames=8, size=512, length=10000, fixed=False, scale=(0.6, 1.5), flow_weight=2.0, gap=24, hard=3.0, favour=None):
        self.seqs, self.frames, self.size, self.length, self.fixed, self.scale, self.gap = sequences, frames, size, length, fixed, scale, gap
        self.hard = hard                                     # how many times more often a crop is aimed at a hard fish
        w = np.array([max(s.frames - frames + 1, 0) * (flow_weight if s.meta["has_flow"] else 1.0) for s in sequences], np.float64)
        for prefix, times in (favour or {}).items():            # sequences whose names start so are drawn this many times as often
            w *= np.array([times if s.meta["name"].startswith(prefix) else 1.0 for s in sequences])
        self.weights = w / w.sum()

    def __len__(self):
        return self.length

    def _pose(self, rng):
        lo, hi = np.log(self.scale[0]), np.log(self.scale[1])
        return float(np.exp(rng.uniform(lo, hi))), float(rng.uniform(0, 2 * np.pi)), bool(rng.random() < 0.5)

    def _centre(self, seq, t, rng, scale, angle, track=None):
        tab = seq.tab
        if track is None and rng.random() < 0.85:
            ks = [k for k in range(seq.fish) if tab["present"][t, k] and tab["com_vis"][t, k] != C.COM_OUT]
            if ks:                                           # the hard ones more often: partly hidden fish, and very large ones
                occ, size = tab["occlusion"][t, ks], tab["size"][t, ks]
                w = 1.0 + self.hard * ((occ > 0.15) & (occ <= 0.85)) + 0.5 * self.hard * (size > 300)
                track = int(rng.choice(ks, p=w / w.sum()))
        if track is not None:
            c = tab["com"][t, track] + rng.uniform(-0.3, 0.3, 2) * self.size / scale
        else:
            c = rng.uniform([0, 0], [seq.width, seq.height])
        half = 0.5 * self.size / scale * (abs(np.cos(angle)) + abs(np.sin(angle)))     # keep the crop inside the picture if it fits
        for i, extent in enumerate((seq.width, seq.height)):
            c[i] = np.clip(c[i], half, extent - 1 - half) if 2 * half < extent else (extent - 1) / 2
        return c

    def __getitem__(self, i):
        rng = np.random.default_rng(1000 + i) if self.fixed else np.random.default_rng()
        seq = self.seqs[int(rng.choice(len(self.seqs), p=self.weights))]
        T, last = self.frames, seq.frames - self.frames
        t0 = int(rng.integers(0, last + 1))
        far = [t for t in range(last + 1) if abs(t - t0) >= min(self.gap, last)]
        t1 = int(rng.choice(far)) if far else t0
        mid = T // 2
        s0, a0, m0 = self._pose(rng)
        c0 = self._centre(seq, t0 + mid, rng, s0, a0)
        first = cut_window(seq, t0, T, c0, s0, a0, m0, self.size)
        shared = None
        if rng.random() < 0.7:
            inside = [k for k in range(seq.fish) if first["seen"][mid, k] and (first["com"][mid, k] >= 0).all() and (first["com"][mid, k] < self.size).all()
                      and seq.tab["present"][t1 + mid, k] and seq.tab["com_vis"][t1 + mid, k] != C.COM_OUT]
            shared = int(rng.choice(inside)) if inside else None
        s1, a1, m1 = self._pose(rng)
        c1 = self._centre(seq, t1 + mid, rng, s1, a1, shared)
        second = cut_window(seq, t1, T, c1, s1, a1, m1, self.size)
        return {k: torch.from_numpy(np.stack([first[k], second[k]])) for k in first}


def collate_pairs(items):
    """(pairs, 2, ...) -> (2 * pairs, ...): windows 2i and 2i + 1 are from the same sequence."""
    return {k: torch.cat([it[k] for it in items], 0) for k in items[0]}


class RealCrops(Dataset):
    """Crops of real frames, three in four aimed where something fish-like is (see fishnet.real `plates`)."""

    def __init__(self, store, size=384, length=10000, fixed=False, aim=0.75, scale=(0.8, 1.25)):
        self.store, self.size, self.length, self.fixed, self.aim, self.scale = store, size, length, fixed, aim, scale
        with open(os.path.join(store, "meta.json")) as fh:
            self.n = json.load(fh)["frames"]
        path = os.path.join(store, "interest.npy")
        self.interest = np.load(path, mmap_mode="r") if os.path.exists(path) else None
        self._frames = None

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if self._frames is None:
            self._frames = open_store(self.store)[0]
        rng = np.random.default_rng(1000 + i) if self.fixed else np.random.default_rng()
        t = int(rng.integers(0, self.n))
        h, w = self._frames.shape[1:3]
        scale = float(np.exp(rng.uniform(np.log(self.scale[0]), np.log(self.scale[1]))))
        side = int(round(self.size / scale))
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        if self.interest is not None and rng.random() < self.aim:
            p = self.interest[t].astype(np.float64).ravel()
            if p.sum() > 0:
                j = int(rng.choice(p.size, p=p / p.sum()))
                cy, cx = (np.array(divmod(j, self.interest.shape[2])) + rng.uniform(0, 1, 2)) * 8
                cx, cy = cx + rng.uniform(-0.3, 0.3) * side, cy + rng.uniform(-0.3, 0.3) * side
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        crop = np.ascontiguousarray(self._frames[t, y0:y0 + side, x0:x0 + side])
        crop = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA if side > self.size else cv2.INTER_LINEAR)
        crop = np.rot90(crop, int(rng.integers(0, 4)))
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(crop))


def hide_fish(batch, share=0.5, generator=None):
    """Cover part of a fish for a few frames in some windows, so that it can only be placed by remembering it.
    batch: on the device, as collate_pairs gives it; changed in place. In the covered frames a box that follows the
    fish is filled with another part of the same picture; there the fish is no longer visible (ids 0), but its centre
    and its whole outline (amodal) are still asked for. Never in a window's first three frames."""
    rgb, ids, flags = batch["rgb"], batch["ids"], batch["flags"]
    N, T, S = ids.shape[:3]
    r = lambda lo, hi: int(torch.randint(lo, hi + 1, (1,), generator=generator).item())
    if T < 6:
        return batch
    for n in range(N):
        if torch.rand(1, generator=generator).item() >= share:
            continue
        t0 = r(3, T - 3)
        t1 = min(T, t0 + r(2, 6))
        seen = batch["seen"][n, t0:t1].all(0) & (batch["com"][n, t0:t1] > 8).all(-1).all(0) & (batch["com"][n, t0:t1] < S - 8).all(-1).all(0)
        ks = seen.nonzero().flatten()
        if not len(ks):
            continue
        k = int(ks[r(0, len(ks) - 1)])
        w, h = r(48, 140), r(48, 140)
        dx, dy = r(-w // 3, w // 3), r(-h // 3, h // 3)
        sx, sy = r(0, S - w), r(0, S - h)
        for t in range(t0, t1):
            cx, cy = batch["com"][n, t, k].round().long().tolist()
            x0, y0 = min(max(cx + dx - w // 2, 0), S - w), min(max(cy + dy - h // 2, 0), S - h)
            rgb[n, t, y0:y0 + h, x0:x0 + w] = rgb[n, t, sy:sy + h, sx:sx + w].clone()
            box_ids, box_flags = ids[n, t, y0:y0 + h, x0:x0 + w], flags[n, t, y0:y0 + h, x0:x0 + w]
            was = box_ids > 0
            box_flags[was] = (box_flags[was] | C.AMODAL) & ~(C.BODY | C.FWD | C.BWD | C.UV)
            box_ids[was] = 0
    return batch


def photometric(x, strength=1.0, generator=None):
    """Random changes of exposure, colour balance, contrast, saturation, sharpness and noise.
    x: (windows, frames, 3, H, W) in 0..1. One draw per window, so a clip stays consistent; the noise is per frame."""
    n, dev = x.shape[0], x.device
    r = lambda *shape: torch.randn(*shape, device=dev, generator=generator) * strength
    x = x * torch.exp(0.18 * r(n, 1, 1, 1, 1) + 0.06 * r(n, 1, 3, 1, 1))
    mean = x.mean(dim=(1, 2, 3, 4), keepdim=True)
    x = (x - mean) * torch.exp(0.12 * r(n, 1, 1, 1, 1)) + mean
    grey = x.mean(dim=2, keepdim=True)
    x = grey + (x - grey) * torch.exp(0.15 * r(n, 1, 1, 1, 1))
    x = x.clamp(1e-4, 1) ** torch.exp(0.12 * r(n, 1, 1, 1, 1))
    blur = torch.rand(n, device=dev, generator=generator) < 0.4 * strength
    if blur.any():
        sigma = 0.4 + 1.8 * torch.rand(1, device=dev, generator=generator).item() ** 2
        k = torch.exp(-torch.arange(-6, 7, device=dev, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
        k = (k / k.sum())
        y = x[blur].flatten(0, 1)
        c = y.shape[1]
        y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (6, 6, 0, 0), mode="replicate"), k.view(1, 1, 1, 13).repeat(c, 1, 1, 1), groups=c)
        y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (0, 0, 6, 6), mode="replicate"), k.view(1, 1, 13, 1).repeat(c, 1, 1, 1), groups=c)
        x = x.clone()
        x[blur] = y.unflatten(0, (-1, x.shape[1]))
    noise = 0.02 * strength * torch.rand(n, 1, 1, 1, 1, device=dev, generator=generator)
    return (x + noise * torch.randn(x.shape, device=dev, generator=generator)).clamp(0, 1)

"""What the network is asked for, and how far off it is.

`targets` turns a batch from fishnet.data (crops plus per-fish tables) into one target per output channel;
`losses` compares the network's outputs with them. Windows come in pairs from one sequence (2i, 2i + 1), which the
identity loss relies on.
"""
import torch
import torch.nn.functional as F

from . import config as C


def targets(batch):
    """batch: tensors (N, T, ...) on the training device. Returns, per output, a target (N * T, channels, S, S) for the
    full-size heads or (N * T, channels, S / 2, S / 2) for the half-size ones, and the masks that say where each
    counts; those of the half-size heads end in _h. A half-size value stands for a 2x2 cell of pixels: the cell
    belongs to the fish in it (the higher-numbered if two meet there), its offsets are measured from its top-left
    pixel, and its motion and body coordinates are the means over the pixels where they are known."""
    ids = batch["ids"]
    flags = batch["flags"]
    N, T, S, _ = ids.shape
    dev = ids.device
    h = S // 2
    ids_h = F.max_pool2d(ids.view(N * T, 1, S, S).float(), 2).long()
    flat = ids_h.view(N, T, h * h, 1)

    def lookup(table):                                   # (N, T, K, D) per fish -> (N * T, D, h, h) per cell
        D = table.shape[-1]
        padded = torch.cat([table.new_zeros(N, T, 1, D), table], 2)
        return padded.gather(2, flat.expand(-1, -1, -1, D)).view(N * T, h, h, D).permute(0, 3, 1, 2)

    def cells(name, c, bits):                            # mean of a per-pixel quantity over each cell's known pixels
        v = batch[name].view(N * T, S, S, c).permute(0, 3, 1, 2).float()
        known = torch.cat([(flags & b).ne(0).view(N * T, 1, S, S).float().expand(-1, c // len(bits), -1, -1) for b in bits], 1)
        share = F.avg_pool2d(known, 2)
        return F.avg_pool2d(v * known, 2) / share.clamp(min=0.25), share[:, ::c // len(bits)] > 0

    ys, xs = torch.meshgrid(torch.arange(0, S, 2, device=dev, dtype=torch.float32), torch.arange(0, S, 2, device=dev, dtype=torch.float32), indexing="ij")
    grid = torch.stack([xs, ys])[None]
    kpt = batch["kpt"]
    bit = lambda b: (flags & b).ne(0).view(N * T, 1, S, S)
    fish = ids.gt(0).view(N * T, 1, S, S)
    has_body = batch["has_body"].view(N, 1, 1, 1, 1).expand(N, T, 1, 1, 1).reshape(N * T, 1, 1, 1)
    per_window = lambda name: batch[name].view(N, 1, 1, 1, 1).expand(N, T, 1, 1, 1).reshape(N * T, 1, 1, 1)
    flow, flow_ok = cells("flow", 4, (C.FWD, C.BWD))
    uv, uv_ok = cells("uv", 3, (C.UV,))
    return {
        "fish": fish, "ignore": bit(C.IGNORE), "body": bit(C.BODY), "amodal": bit(C.AMODAL) | fish,
        "fins": fish & ~bit(C.BODY) & has_body, "ids": ids.view(N * T, S, S).long(),
        "motion": batch["flow"].view(N * T, S, S, 4).permute(0, 3, 1, 2).float() / C.FLOW_SCALE, "fwd": bit(C.FWD), "bwd": bit(C.BWD),
        "heat": batch["heat"].view(N * T, 1, S, S).float() / 255.0, "no_centre": bit(C.NO_CENTRE),
        "fish_h": ids_h.gt(0),
        "offset": (lookup(batch["com"]) - grid) / C.OFFSET_SCALE,
        "kpt": (lookup(kpt[..., :2].flatten(-2)) - grid.repeat(1, kpt.shape[-2], 1, 1)) / C.OFFSET_SCALE,
        "kpt_ok_h": lookup((kpt[..., 2] > 0).float()).repeat_interleave(2, 1) > 0,
        "flow": flow / C.FLOW_SCALE, "fwd_h": flow_ok[:, :1], "bwd_h": flow_ok[:, 1:],
        "uv": uv / 255.0, "uv_ok_h": uv_ok,
        "attr": lookup(batch["attr"]),
        "has_flow": per_window("has_flow"), "has_body": per_window("has_body"),
        "ids_h": ids_h.view(N * T, h, h), "shape": (N, T, S),
    }


def masked_mean(value, mask):
    """Mean of `value` (N, C, H, W) over the pixels where `mask` (broadcastable) holds; 0 if none."""
    mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp(min=1)


def centre_loss(logit, heat, skip):
    """The penalty-reduced focal loss of CornerNet/CenterNet: exact centres are positives, their surroundings count less."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = heat.ge(0.999) & ~skip
    neg = ~heat.ge(0.999) & ~skip
    lp = -((1 - p) ** 2 * torch.log(p))[pos].sum()
    ln = -(((1 - heat) ** 4) * p ** 2 * torch.log(1 - p))[neg].sum()
    return (lp + ln) / pos.sum().clamp(min=1)


def dice_loss(logit, target, keep):
    p = torch.sigmoid(logit) * keep
    t = target.float() * keep
    inter = (p * t).sum(dim=(1, 2, 3))
    return (1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + 1)).mean()


def missed_per_fish(logit, ids, region, min_pixels=16):
    """How much of `region` (N, 1, S, S) the output leaves out, as a share of each fish's pixels there, averaged over
    the fish (each frame's separately) with at least `min_pixels` in it: a small fish counts as much as a large one."""
    p = torch.sigmoid(logit).flatten(1)
    i = (ids.flatten(1) * region.flatten(1)).clamp(max=C.K_MAX)
    got = p.new_zeros(len(p), C.K_MAX + 1).scatter_add_(1, i, p)[:, 1:]
    n = p.new_zeros(len(p), C.K_MAX + 1).scatter_add_(1, i, torch.ones_like(p))[:, 1:]
    ok = n >= min_pixels
    return (1 - got[ok] / n[ok]).mean() if ok.any() else p.sum() * 0


def pooled_embeddings(emb, ids, frames):
    """Mean embedding of each fish in the chosen frames. emb (N, T, E, S, S), ids (N, T, S, S).
    Returns unit vectors (N, len(frames), K + 1, E) and the pixel counts (N, len(frames), K + 1)."""
    e = emb[:, frames].flatten(3).transpose(2, 3)                    # (N, F, S*S, E)
    i = ids[:, frames].flatten(2)                                    # (N, F, S*S)
    N, Fr, P, E = e.shape
    sums = e.new_zeros(N, Fr, C.K_MAX + 1, E).scatter_add_(2, i.unsqueeze(-1).expand(-1, -1, -1, E), e)
    count = e.new_zeros(N, Fr, C.K_MAX + 1).scatter_add_(2, i, torch.ones_like(i, dtype=e.dtype))
    return F.normalize(sums / count.clamp(min=1).unsqueeze(-1), dim=-1), count


def identity_loss(emb, ids, min_pixels=50, temperature=0.1):
    """Pull together the embeddings of one fish at different times, push apart different fish of the same sequence."""
    N, T = ids.shape[:2]
    vec, count = pooled_embeddings(emb, ids, [0, T - 1])
    total, n = emb.new_zeros(()), 0
    for g in range(0, N - 1, 2):
        v = vec[g:g + 2, :, 1:].reshape(-1, vec.shape[-1])           # (2 windows * 2 frames * K, E)
        ok = count[g:g + 2, :, 1:].reshape(-1) >= min_pixels
        who = torch.arange(C.K_MAX, device=v.device).repeat(4)
        v, who = v[ok], who[ok]
        if len(who) < 3:
            continue
        sim = v @ v.t() / temperature
        eye = torch.eye(len(who), dtype=torch.bool, device=v.device)
        same = who[:, None].eq(who[None]) & ~eye
        logp = sim - torch.logsumexp(sim.masked_fill(eye, float("-inf")), dim=1, keepdim=True)
        has = same.any(1)
        if has.any():
            total = total + (-(logp * same).sum(1)[has] / same.sum(1)[has]).mean()
            n += 1
    return total / max(n, 1)


WEIGHTS = {"fish": 1.0, "dice": 1.0, "body": 0.5, "amodal": 0.5, "centre": 1.0, "offset": 4.0, "kpt": 4.0, "flow": 2.0,
           "uv": 2.0, "attr": 0.5, "emb": 0.3, "fin": 1.0, "fins": 1.0, "motion": 1.0}


FINS = 3.0


def losses(out, tgt):
    """out: the network's heads for N windows of T frames. Returns ({name: loss}, weighted total)."""
    out = {k: v.float() for k, v in out.items()}
    N, T, S = tgt["shape"]
    fish, keep, fish_h = tgt["fish"], ~tgt["ignore"], tgt["fish_h"]
    L = {}
    fins = tgt["fins"]                                        # thin and faint, and few pixels: counted FINS times over
    L["fish"] = masked_mean(F.binary_cross_entropy_with_logits(out["fish"], fish.float(), reduction="none"), keep * (1 + (FINS - 1) * fins))
    L["dice"] = dice_loss(out["fish"], fish, keep.float())
    L["body"] = masked_mean(F.binary_cross_entropy_with_logits(out["body"], tgt["body"].float(), reduction="none"), fish & tgt["has_body"])
    L["amodal"] = F.binary_cross_entropy_with_logits(out["amodal"], tgt["amodal"].float())
    L["centre"] = centre_loss(out["centre"], tgt["heat"], tgt["no_centre"])
    L["offset"] = masked_mean((out["offset"] - tgt["offset"]).abs(), fish_h)
    L["kpt"] = masked_mean((out["kpt"] - tgt["kpt"]).abs(), fish_h & tgt["kpt_ok_h"])
    err = (out["flow"] - tgt["flow"]).abs()
    later = (torch.arange(N * T, device=err.device) % T > 0).view(-1, 1, 1, 1)       # a window's first frame has no past to measure from
    L["flow"] = 0.5 * (masked_mean(err[:, :2], tgt["fwd_h"]) + masked_mean(err[:, 2:], tgt["bwd_h"] & later))
    L["uv"] = masked_mean((torch.sigmoid(out["uv"]) - tgt["uv"]).abs(), tgt["uv_ok_h"])
    a, ta = out["attr"], tgt["attr"]
    L["attr"] = (masked_mean((a[:, [0, 2, 3, 4]] - ta[:, [0, 2, 3, 4]]).abs(), fish_h)
                 + masked_mean(F.binary_cross_entropy_with_logits(a[:, 1:2], ta[:, 1:2], reduction="none"), fish_h))
    L["emb"] = identity_loss(out["emb"].unflatten(0, (N, T)), tgt["ids_h"].unflatten(0, (N, T)))
    if "fin" in out:
        # fins have an output and losses of their own, so that they are not a few percent of a loss the body decides:
        # fin or not at every pixel, and for each fish the share of its fins the fish output leaves out
        known = (keep & tgt["has_body"]).float()
        L["fin"] = masked_mean(F.binary_cross_entropy_with_logits(out["fin"], fins.float(), reduction="none"), known) + dice_loss(out["fin"], fins, known)
        L["fins"] = missed_per_fish(out["fish"], tgt["ids"], fins & keep)
        err = (out["motion"] - tgt["motion"]).abs()
        w = 1 + (FINS - 1) * fins
        L["motion"] = 0.5 * (masked_mean(err[:, :2], tgt["fwd"] * w) + masked_mean(err[:, 2:], (tgt["bwd"] & later) * w))
    return L, sum(WEIGHTS[k] * v for k, v in L.items())


def hide_cells(x, generator=None, share=0.5, cells=(16, 32, 64)):
    """Blank a random half of a grid of square cells, each crop with its own cell size, filling with the crop's mean.
    x: (N, 3, S, S). Returns (the masked crops, the mask (N, 1, S, S), true where hidden)."""
    N, _, S, _ = x.shape
    hidden = torch.zeros(N, 1, S, S, dtype=torch.bool, device=x.device)
    for i in range(N):
        cell = cells[int(torch.randint(len(cells), (1,), generator=generator, device=x.device))]
        g = torch.rand(1, 1, S // cell, S // cell, generator=generator, device=x.device) < share
        hidden[i] = F.interpolate(g.float(), scale_factor=float(cell), mode="nearest")[0].bool()
    return torch.where(hidden, x.mean(dim=(2, 3), keepdim=True), x), hidden


def picture_loss(pred, x, hidden):
    """Squared error on the hidden cells only."""
    return masked_mean((pred.float() - x) ** 2, hidden)

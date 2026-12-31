"""From the network's per-pixel outputs for one frame to a list of fish.

A fish is a peak of the centre map. A fish pixel is one the fish output marks, or the fin output if the network has
one. Every fish pixel votes for a centre (its offset output added to the position the
output is for) and joins the nearest peak within reach of its vote; a fish's other numbers are means over its
pixels. The half-size outputs are read at each pixel's 2x2 cell.

Distances scale with the fish. Each peak has a length, read from the key points at the peak. A weaker peak within
`apart` lengths of a stronger one is the same fish and is dropped if its own vote lands nearer the stronger peak
than itself (a large fish can raise several bumps; merge="near" drops it wherever its vote lands, which also loses
fish that lie across one another), and a
pixel joins a peak if its vote lands within `reach` lengths of it, at least `radius` pixels. Two peaks whose pixels
then place the fish's key points, on average, within `same` lengths of each other are one fish: two fish that lie
across one another can share a centre, but not a snout and a tail.

Fish pixels that joined no peak are not thrown away (`rescue`). They are taken a connected patch at a time. A patch
that is no larger than a fish and votes for a centre within `attach` lengths of that fish's is part of it (a tail, a
fin, a piece cut off by a plant); the fish tried is the one the patch touches, or else the one its votes land
nearest. Otherwise a patch of `new_pixels` or more is a fish of its own, one whose centre the centre map did not
mark; a smaller patch goes to the fish it touches, or is dropped if it touches none. A patch at the picture's edge
is a fish of its own from `edge_pixels`: most of that fish, its centre with it, is outside the picture.
"""
import cv2
import torch
import torch.nn.functional as F

from . import config as C

PLAIN = {"merge": "near", "rescue": False, "same": 0}       # decoding as first written, for comparison


@torch.no_grad()
def decode(out, centre_at=0.3, fish_at=0.5, window=9, radius=24.0, most=64, min_pixels=30, apart=0.3, reach=0.2, merge="vote", rescue=True,
           attach=0.35, new_pixels=1000, same=0.2, edge_pixels=100):
    """out: the network's heads for one frame. Returns (fish, label): `fish` a dict of CPU tensors with one row per fish
    (xy, score, area, box, fwd, bwd, kpt, attr, emb, peak, rescued), `label` (H, W) on the device: 1 + row, 0 for no fish."""
    heat = torch.sigmoid(out["centre"][0, 0].float())
    H, W = heat.shape
    dev = heat.device
    top = F.max_pool2d(heat[None, None], window, 1, window // 2)[0, 0]
    ys, xs = ((top == heat) & (heat > centre_at)).nonzero(as_tuple=True)
    order = heat[ys, xs].argsort(descending=True)[:4 * most]
    peak = torch.stack([xs[order], ys[order]], 1).float()
    score = heat[ys[order], xs[order]]
    if len(peak):
        k = out["kpt"][0][:, ys[order] // 2, xs[order] // 2].float().t().view(-1, len(C.KEYPOINTS), 2) * C.OFFSET_SCALE
        length = body_length(k)
        if apart:
            d = torch.cdist(peak, peak)
            own = peak + out["offset"][0][:, ys[order] // 2, xs[order] // 2].float().t() * C.OFFSET_SCALE
            to = torch.cdist(own, peak)                      # from where each peak's own vote lands to every peak
            kept = []
            for i in range(len(peak)):                       # strongest first
                close = [j for j in kept if d[i, j] <= apart * max(float(length[j]), float(length[i]))]
                if merge == "vote":
                    close = [j for j in close if to[i, j] < to[i, i]]
                if not close:
                    kept.append(i)
            kept = torch.tensor(kept[:most], device=dev)
            peak, score, length = peak[kept], score[kept], length[kept]
        else:
            peak, score, length = peak[:most], score[:most], length[:most]
        limit = (reach * length).clamp(min=radius)
    else:
        length = torch.zeros(0, device=dev)
    n = len(peak)
    label = torch.zeros(H, W, dtype=torch.long, device=dev)
    marked = torch.maximum(out["fish"][0, 0], out["fin"][0, 0]) if "fin" in out else out["fish"][0, 0]
    py, px = (marked > torch.logit(torch.tensor(fish_at)).item()).nonzero(as_tuple=True)
    empty = {"xy": torch.zeros(0, 2), "score": torch.zeros(0), "area": torch.zeros(0), "box": torch.zeros(0, 4), "fwd": torch.zeros(0, 2),
             "bwd": torch.zeros(0, 2), "kpt": torch.zeros(0, len(C.KEYPOINTS), 2), "attr": torch.zeros(0, len(C.ATTRS)),
             "emb": torch.zeros(0, C.HALF["emb"]), "peak": torch.zeros(0, 2), "rescued": torch.zeros(0, dtype=torch.bool)}
    if len(px) == 0 or (n == 0 and not rescue):
        return empty, label
    pos = torch.stack([px, py], 1).float()
    hy, hx = py // 2, px // 2
    cell = torch.stack([hx * 2, hy * 2], 1).float()            # the pixel each half-size value is for
    vote = cell + out["offset"][0][:, hy, hx].float().t() * C.OFFSET_SCALE
    if n:
        dist, near = (torch.cdist(vote, peak) / limit[None]).min(1)
        whose = torch.where(dist <= 1.0, near, -1)             # per fish pixel: the row of its fish, -1 for none yet
    else:
        whose = torch.full((len(px),), -1, dtype=torch.long, device=dev)
    if same and n > 1:
        got = whose >= 0
        count = torch.bincount(whose[got], minlength=n).float()
        k = cell[got].repeat(1, len(C.KEYPOINTS)) + out["kpt"][0][:, hy[got], hx[got]].float().t() * C.OFFSET_SCALE
        k = (torch.zeros(n, k.shape[1], device=dev).index_add_(0, whose[got], k) / count.clamp(min=1)[:, None]).view(n, -1, 2)
        d = (k[:, None] - k[None]).norm(dim=3).mean(2) / torch.maximum(length[:, None], length[None]).clamp(min=1)
        d[count == 0], d[:, count == 0] = float("inf"), float("inf")
        into = list(range(n))
        for i in range(1, n):                                  # strongest first
            for j in (d[i, :i] <= same).nonzero().flatten().tolist():
                if into[j] == j:
                    into[i] = j
                    break
        whose = torch.where(got, torch.tensor(into, device=dev)[whose.clamp(min=0)], whose)
    sure = whose >= 0                                          # pixels whose own vote put them in their fish
    rescued = torch.zeros(n, dtype=torch.bool, device=dev)
    if rescue and not sure.all():
        whose, extra, extra_score = _unjoined(whose, px, py, vote, peak, length, heat, attach, new_pixels, edge_pixels)
        sure = sure | (whose >= n)
        peak, score = torch.cat([peak, extra]), torch.cat([score, extra_score.clamp(min=centre_at)])
        rescued = torch.cat([rescued, torch.ones(len(extra), dtype=torch.bool, device=dev)])
        n = len(peak)
    if n == 0:
        return empty, label
    joined = whose >= 0
    idx = whose[joined]
    count = torch.bincount(idx, minlength=n).float()
    core = sure[joined].float()

    def mean(values, weight=None):                         # (pixels of fish, D) -> (n, D), over the pixels sure of their fish
        w = core if weight is None else weight * core
        total = torch.zeros(n, values.shape[1], device=dev).index_add_(0, idx, values * w[:, None])
        return total / torch.zeros(n, device=dev).index_add_(0, idx, w).clamp(min=1e-6)[:, None]

    at = lambda name: out[name][0][:, hy, hx].float().t()[joined]
    body = (out["body"][0, 0][py, px][joined] > 0).float()
    enough_body = torch.zeros(n, device=dev).index_add_(0, idx, body * core) >= 20
    flow_all, flow_body = mean(at("flow")), mean(at("flow"), body + 1e-6)
    flow = torch.where(enough_body[:, None], flow_body, flow_all) * C.FLOW_SCALE
    xy = torch.where(torch.zeros(n, device=dev).index_add_(0, idx, core)[:, None] > 0, mean(vote[joined]), peak)
    kpt = mean(cell[joined].repeat(1, len(C.KEYPOINTS)) + at("kpt") * C.OFFSET_SCALE).view(n, -1, 2)
    p = pos[joined]
    lo = torch.full((n, 2), float("inf"), device=dev).scatter_reduce_(0, idx[:, None].expand(-1, 2), p, "amin")
    hi = torch.full((n, 2), float("-inf"), device=dev).scatter_reduce_(0, idx[:, None].expand(-1, 2), p, "amax")
    keep = count >= min_pixels
    renumber = torch.zeros(n + 1, dtype=torch.long, device=dev)
    renumber[1:][keep] = torch.arange(1, int(keep.sum()) + 1, device=dev)
    label[py[joined], px[joined]] = renumber[idx + 1]
    fish = {"xy": xy, "score": score, "area": count, "box": torch.cat([lo, hi], 1), "fwd": flow[:, :2], "bwd": flow[:, 2:], "kpt": kpt,
            "attr": mean(at("attr")), "emb": F.normalize(mean(at("emb")), dim=1), "peak": peak, "rescued": rescued}
    return {k: v[keep].cpu() for k, v in fish.items()}, label


def _unjoined(whose, px, py, vote, peak, length, heat, attach, new_pixels, edge_pixels):
    """Give the fish pixels that joined no peak to a fish, a connected patch at a time (see the top of the file).
    Returns (whose, centres of the new fish, their centre-map values); new fish are rows len(peak) and up."""
    H, W = heat.shape
    dev, n = heat.device, len(peak)
    free = whose < 0
    fy, fx = py[free], px[free]
    left = torch.zeros(H, W, dtype=torch.uint8, device=dev)
    left[fy, fx] = 1
    m, patches = cv2.connectedComponents(left.cpu().numpy(), connectivity=8)
    m -= 1
    patch = torch.from_numpy(patches).to(dev)[fy, fx].long() - 1
    area = torch.bincount(patch, minlength=m).float()
    centre = torch.zeros(m, 2, device=dev).index_add_(0, patch, vote[free]) / area[:, None]
    give = torch.zeros(m, dtype=torch.bool, device=dev)
    to = torch.zeros(m, dtype=torch.long, device=dev)
    if n:
        label = torch.zeros(H, W, device=dev)
        label[py, px] = (whose + 1).float()
        touch = F.max_pool2d(label[None, None], 5, 1, 2)[0, 0][fy, fx].long()          # a fish within two pixels, 0 for none
        border = torch.zeros(m * (n + 1), device=dev).index_add_(0, patch * (n + 1) + touch, torch.ones(len(patch), device=dev)).view(m, n + 1)[:, 1:]
        touches = border.sum(1) > 0
        count = torch.bincount(whose[~free], minlength=n).float()
        xy = torch.zeros(n, 2, device=dev).index_add_(0, whose[~free], vote[~free]) / count.clamp(min=1)[:, None]
        far = torch.cdist(centre, xy) / length[None].clamp(min=1)
        far[:, count == 0] = float("inf")
        to = torch.where(touches, border.argmax(1), far.argmin(1))
        agrees = far.gather(1, to[:, None])[:, 0] <= attach
        give = (agrees & (area <= count[to])) | (touches & (area < new_pixels))
    at_edge = torch.zeros(m, device=dev).index_add_(0, patch, ((fx < 2) | (fy < 2) | (fx >= W - 2) | (fy >= H - 2)).float()) > 0
    new = ~give & ((area >= new_pixels) | (at_edge & (area >= edge_pixels)))
    target = torch.full((m,), -1, dtype=torch.long, device=dev)
    target[give] = to[give]
    target[new] = n + torch.arange(int(new.sum()), device=dev)
    whose = whose.clone()
    whose[free] = target[patch]
    best = torch.zeros(m, device=dev).scatter_reduce_(0, patch, heat[fy, fx], "amax")
    return whose, centre[new], best[new]


def body_length(kpt):
    """Snout to middle to tail base, in pixels: (n, 6, 2) -> (n,)."""
    return (kpt[:, 0] - kpt[:, 3]).norm(dim=1) + (kpt[:, 3] - kpt[:, 4]).norm(dim=1)

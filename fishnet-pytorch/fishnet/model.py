"""The network: a U-Net over each frame with convolutional recurrent layers that carry state from frame to frame.

Built only from convolution, group normalisation, SiLU, nearest-neighbour upsampling, pixel shuffle and a
convolutional GRU, so that it can be written again in TorchLean, which has no bilinear upsampling.

    encoder      five stages, at 1/2 .. 1/32 of the picture; sees one frame at a time
    attention    optionally, blocks at 1/32 in which every cell looks at every other cell of the frame
    memory       a GRU on the 1/32 features
    decoder      four steps back up to 1/2, each joined with the encoder's features of that size; the steps at
                 1/16, 1/8 and 1/4 pass half their channels through a GRU
    heads        from the 1/2 features: the mask-like outputs at full size by pixel shuffle, the rest at half size
                 (fishnet.config.FULL and HALF; with fins=True also FULL_FINS)
    pair         optionally, a second stem at 1/2 that sees the frame and how it differs from the one before, joined in
                 at the last step up: a thin, clear fin shows best as a change. A clip's first frame is its own
                 "before"; frame by frame, the frame before is carried in the state
    picture      three more channels used only for the fill-in-the-hidden-cells task on unlabelled frames
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


def groups(c):
    return 8 if c < 64 else 16 if c < 256 else 32


class Conv(nn.Sequential):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.GroupNorm(groups(c_out), c_out), nn.SiLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = Conv(c, c)
        self.b = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.norm = nn.GroupNorm(groups(c), c)
        nn.init.zeros_(self.norm.weight)

    def forward(self, x):
        return F.silu(x + self.norm(self.b(self.a(x))))


class ConvGRU(nn.Module):
    """A GRU whose state is a feature map. `forward` takes the frames of a clip stacked along the batch axis."""

    def __init__(self, c):
        super().__init__()
        self.gates = nn.Conv2d(2 * c, 2 * c, 3, 1, 1)
        self.cand = nn.Conv2d(2 * c, c, 3, 1, 1)

    def step(self, x, h):
        if h is None:
            h = torch.zeros_like(x)
        r, z = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * c

    def forward(self, x, h, frames):
        x = x.unflatten(0, (-1, frames))
        out = []
        for t in range(frames):
            h = self.step(x[:, t], h)
            out.append(h)
        return torch.stack(out, 1).flatten(0, 1), h


class Encoder(nn.Module):
    def __init__(self, widths, depths):
        super().__init__()
        self.stages = nn.ModuleList()
        c_in = 3
        for c, d in zip(widths, depths):
            self.stages.append(nn.Sequential(Conv(c_in, c, 2), *[Res(c) for _ in range(d)]))
            c_in = c

    def forward(self, x):
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats


class Attention(nn.Module):
    """Every cell of the map attends to every other. Where two cells are relative to each other enters as a bias on
    their attention, a small network of their offset on a log scale, so it holds at any picture size. Starts as the
    identity (its last layers are zero), so weights trained without it still work with it added."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.GroupNorm(groups(c), c), nn.GroupNorm(groups(c), c)
        self.qkv, self.proj = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        self.where = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, heads))
        self.mlp = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.SiLU(), nn.Conv2d(2 * c, c, 1))
        for last in (self.proj, self.mlp[2]):
            nn.init.zeros_(last.weight), nn.init.zeros_(last.bias)

    def forward(self, x):
        B, c, H, W = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, 3, self.heads, c // self.heads, H * W).transpose(3, 4).unbind(1)
        ys, xs = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
        pos = torch.stack([xs, ys], -1).view(-1, 2).float()
        rel = pos[:, None] - pos[None]
        bias = self.where(torch.sign(rel) * torch.log1p(rel.abs())).permute(2, 0, 1)
        a = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=bias[None].float())
        x = x + self.proj(a.transpose(2, 3).reshape(B, c, H, W).to(x.dtype))
        return x + self.mlp(self.norm2(x))


class Up(nn.Module):
    def __init__(self, c_in, c_skip, c_out, recurrent):
        super().__init__()
        self.join = Conv(c_in + c_skip, c_out)
        self.res = Res(c_out)
        self.gru = ConvGRU(c_out // 2) if recurrent else None

    def forward(self, x, skip, h, frames):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        x = self.res(self.join(torch.cat([x, skip], 1)))
        if self.gru is not None:
            a, b = x.chunk(2, 1)
            b, h = self.gru(b, h, frames)
            x = torch.cat([a, b], 1)
        return x, h


class FishNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 384), depths=(1, 2, 3, 4, 3), top=64, attention=0, pair=False, fins=False):
        super().__init__()
        w = widths
        self.encoder = Encoder(w, depths)
        self.attention = nn.Sequential(*[Attention(w[4]) for _ in range(attention)])
        self.memory = ConvGRU(w[4])
        self.up4 = Up(w[4], w[3], w[3], True)
        self.up3 = Up(w[3], w[2], w[2], True)
        self.up2 = Up(w[2], w[1], w[1], True)
        self.pair = nn.Sequential(Conv(6, w[0], 2), Res(w[0])) if pair else None
        self.up1 = Up(w[1], w[0] * (2 if pair else 1), top, False)
        self.full = {**C.FULL, **(C.FULL_FINS if fins else {})}
        self.n_full = sum(self.full.values())
        self.heads = nn.Sequential(Conv(top, 2 * top), nn.Conv2d(2 * top, 4 * self.n_full + sum(C.HALF.values()), 1))
        self.picture = nn.Sequential(Conv(top, top), nn.Conv2d(top, 12, 1), nn.PixelShuffle(2))
        bias = self.heads[1].bias.data
        bias.zero_()
        i = 0
        for name, c in self.full.items():
            if name in ("fish", "centre", "amodal", "fin"):
                bias[4 * i:4 * i + 4] = -4.0 if name == "centre" else -2.0   # rare classes start rare
            i += c

    def features(self, x, state, frames):
        state = state or [None] * 5
        f = self.encoder(x)
        last = None
        if self.pair is not None:
            clips = x.unflatten(0, (-1, frames))
            first = clips[:, :1] if state[4] is None else state[4][:, None]
            before = torch.cat([first, clips[:, :-1]], 1).flatten(0, 1)
            f[0] = torch.cat([f[0], self.pair(torch.cat([x, x - before], 1))], 1)
            last = clips[:, -1]
        m, s0 = self.memory(self.attention(f[4]), state[0], frames)
        x, s1 = self.up4(m, f[3], state[1], frames)
        x, s2 = self.up3(x, f[2], state[2], frames)
        x, s3 = self.up2(x, f[1], state[3], frames)
        x, _ = self.up1(x, f[0], None, frames)
        return x, [s0, s1, s2, s3, last]

    def forward(self, x, state=None, frames=1, picture=False):
        """x: (clips * frames, 3, H, W), normalised, H and W multiples of 32, the frames of each clip in order.
        Returns ({head: (clips * frames, channels, H, W) or (..., H / 2, W / 2)}, state); with picture=True the
        filled-in picture instead of the heads."""
        x, state = self.features(x, state, frames)
        if picture:
            return self.picture(x), state
        y = self.heads(x)
        full, half = F.pixel_shuffle(y[:, :4 * self.n_full], 2), y[:, 4 * self.n_full:]
        out, i = {}, 0
        for name, c in self.full.items():
            out[name] = full[:, i:i + c]
            i += c
        i = 0
        for name, c in C.HALF.items():
            out[name] = half[:, i:i + c]
            i += c
        return out, state


def normalise(rgb):
    """uint8 or 0..1 float (..., 3, H, W) -> network input."""
    x = rgb.float() / 255.0 if rgb.dtype == torch.uint8 else rgb
    return (x - C.MEAN) / C.STD


def load_weights(model, path, which="all"):
    """Start `model` from a checkpoint. which: "all", "trunk" (all but the heads) or "encoder". Returns what was not loaded."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("ema") or sd["model"]
    own = model.state_dict()
    wanted = {"all": lambda k: True, "trunk": lambda k: not k.startswith("heads."), "encoder": lambda k: k.startswith("encoder.")}[which]
    keep = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape and wanted(k)}
    model.load_state_dict(keep, strict=False)
    return sorted(set(own) - set(keep))

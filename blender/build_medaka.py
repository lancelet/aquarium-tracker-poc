"""Build the medaka model in Blender (second attempt).

Run inside data/assets/medaka.blend, which holds "female_aligned" (the scan:
nose at the origin pointing +X, back +Z, metres):

    import runpy; m = runpy.run_path(".../blender/build_medaka.py"); m["build"]("F")

How it differs from build_medaka_v1.py:
- the body is described by a few smooth curves fitted to the scan, not by the
  scan's own rings, so it tapers smoothly and the curves are the parameters;
- the rings are bent where the head needs them: round the mouth and along the
  rear edge of the gill cover;
- fins are grown out of the body's own faces, so they join it;
- the tail fin is the body tube carried on and flattened.

Millimetres throughout, metres at the mesh. s = fraction of standard length
behind the snout; theta = angle round the body, -90 deg belly line, +90 deg back
line, 0 deg the fish's left side. Proportions follow asai2011 (docs/references.bib).
"""
import math
import os
import runpy

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from numpy.polynomial import Chebyshev

MM = 0.001
N = 64                                                  # points round the body (a multiple of 8)
TH = -math.pi / 2 + 2 * math.pi * np.arange(N) / N
K_BELLY, K_LEFT, K_BACK, K_RIGHT = 0, N // 4, N // 2, 3 * N // 4


def _stations():
    """Where the body's rings sit, as fractions of standard length. The head is fine, for the eye, mouth
    and gill cover; behind the gill opening the spacing eases out to one even step that runs to the tail
    base. No finer bands at the fins: their rays are raised by the 'Surface detail' modifier, not the cage."""
    head = list(np.arange(0.008, 0.2321, 0.008))
    steps, step, s = [], 0.008, head[-1]
    while s + step < 1.0:
        step = min(0.012, step * 1.08)
        steps.append(step)
        s += step
    steps = np.array(steps) * (1.0 - head[-1]) / sum(steps)          # land exactly on the tail base
    return np.array(head + list(head[-1] + np.cumsum(steps)))


S = _stations()
V1 = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_medaka_v1.py"))

# Things that vary between fish. Factors are relative to the fitted female scan.
# belly_mm: extra depth of belly. With 0.3 mm the body is 25.3% of SL deep at its deepest: the middle of the
# published range for females (22.6-27.1%, asai2011) and the depth of the live male the back line was read
# from. Wild females in the photos that are not carrying eggs measure 20-24%; a gravid one 29% (about 1.6 mm).
# fin_ragged: 0 gives ruler-neat fins; 1 gives ray tips of uneven length standing past the membrane, as in life.
DEFAULTS = dict(depth=1.0, width=1.0, belly_mm=0.3, tail_stalk_depth=1.0, eye=1.0,
                dorsal=1.0, anal=1.0, pectoral=1.0, pelvic=1.0, caudal=1.0, fin_ragged=1.0, scales=1.0, trunk_length=1.0, seed=0,
                anal_start=0.610)                       # where the anal fin begins (asai2011: about 61% of SL)


def ray_len(fin, col, ray, p):
    """Length of one fin ray, or of the membrane between two rays, as a share of the neat length.
    The same fin, column and seed always give the same answer."""
    import random
    rnd = random.Random(f"{p['seed']}/{fin}/{col}")
    a = p["fin_ragged"]
    if ray:
        return 1.0 + a * rnd.uniform(-0.06, 0.03)
    notch = 0.02 + a * rnd.uniform(0.02, 0.09)
    if fin != "caudal" and rnd.random() < 0.10 * a:           # a split in the membrane
        notch += a * rnd.uniform(0.12, 0.30)
    return 1.0 - notch


def at_angle(deg):
    """Index of the ring point nearest an angle round the body (-90 belly line, 0 left side, 90 back line)."""
    return int(round((deg + 90.0) / 360.0 * N)) % N


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ profile

class Profile:
    """The body as smooth curves of s: back line, belly line, half-width, widest height, roundness."""

    def __init__(self, sec, params):
        self.SL, self.p = sec["SL"], params
        s1, n1 = V1["S_BODY"], V1["N"]
        th1 = V1["THETA"]
        r = sec["r"]
        r = (r + r[:, (-np.arange(n1)) % n1]) / 2
        y = r * np.cos(th1)
        z = sec["zc"][:, None] + r * np.sin(th1)
        top, bot = z[:, n1 // 2], z[:, 0]
        w = y.max(1)
        order = np.argsort(-y, axis=1)[:, :3]
        zw = np.take_along_axis(z, order, 1).mean(1)

        def roundness(i, upper):
            sel = (np.sin(th1) > 0.05) if upper else (np.sin(th1) < -0.05)
            hh = (top[i] - zw[i]) if upper else (zw[i] - bot[i])
            a, b = np.abs(y[i, sel]) / w[i], np.abs(z[i, sel] - zw[i]) / max(hh, 1e-6)
            grid = np.arange(1.6, 4.01, 0.1)
            return grid[int(np.argmin([np.sum((a ** g + b ** g - 1) ** 2) for g in grid]))]

        nu = np.array([roundness(i, True) for i in range(len(s1))])
        nl = np.array([roundness(i, False) for i in range(len(s1))])
        u = np.sqrt(s1)

        def fit(v, deg, anchor=None):
            uu, vv, ww = u, v, np.ones_like(v)
            if anchor is not None:                        # a value at the very tip of the snout
                uu, vv, ww = np.append(u, 0.0), np.append(v, anchor), np.append(ww, 3.0)
            return Chebyshev.fit(uu, vv, deg, w=ww, domain=[0, 1])

        height = top - bot
        self._h = fit(height, 8, 1.45)
        self._w = fit(w, 8, 1.35)
        self._top = fit(top, 6, 0.70)
        self._zwf = fit((zw - bot) / height, 3)
        self._nu, self._nl = fit(nu, 3), fit(nl, 3)
        trunk = (s1 > 0.30) & (s1 < 0.60)
        self._line = np.polyfit(s1[trunk], top[trunk], 1)
        # height of the back above the axis, mm at SL 35.64, read off the live photo
        # (refs/photos.tsv: inat_wild_male_live_fins_spread_lateral.jpg) every few mm along the body
        live = np.array([(0.0, 1.0), (0.05, 1.4), (0.08, 1.7), (0.17, 2.7), (0.25, 3.2), (0.40, 3.8), (0.50, 3.9),
                         (0.60, 3.8), (0.75, 3.5), (0.87, 2.2), (1.0, 1.5)])
        # half-width seen from above, mm at SL 35.64. The level is the published mean for fresh fish (asai2011:
        # body width 16.7% of SL in females, head width 19% across the eyes), which slices through the scan
        # (kano2022: 16.8% across the gill covers) and the micro-CT atlas (weinhardt2018 fig. 4b: about 17%)
        # agree with. The taper is read off a top-down photo of a live wild fish (refs/photos.tsv:
        # inat_wild_topdown_on_white.jpg): widest across the head, narrowing all the way back. That fish was a
        # slim one (12.8%: the bottom of the published range), and the scanned one is fat behind the head.
        wide = np.array([(0.0, 1.50), (0.05, 2.14), (0.10, 2.55), (0.15, 2.82), (0.20, 2.93), (0.25, 2.97),
                         (0.30, 2.90), (0.40, 2.52), (0.50, 2.10), (0.60, 1.75), (0.75, 1.20), (0.90, 0.72),
                         (1.0, 0.52)])
        # The head's cross-section: how high its widest point sits (fraction of the height), and how square it
        # is above and below that (2 = an ellipse, more = boxier). From slices through the scan every 0.7 mm
        # and the CT section through the eyes: a broad flat roof between the eyes, upright sides, and a throat
        # that narrows below; rounder again over the gill covers.
        head = np.array([(0.00, 0.53, 2.7, 1.9), (0.02, 0.53, 2.7, 1.9), (0.04, 0.52, 3.0, 2.1), (0.06, 0.53, 3.8, 2.1),
                         (0.08, 0.57, 4.2, 2.0), (0.10, 0.60, 4.2, 2.0), (0.12, 0.62, 3.7, 2.1), (0.14, 0.60, 3.1, 2.4),
                         (0.16, 0.57, 2.9, 2.7), (0.18, 0.53, 3.0, 2.7), (0.20, 0.49, 3.1, 2.4), (0.22, 0.47, 3.0, 2.2),
                         (0.26, 0.48, 2.7, 2.2), (0.30, 0.50, 2.5, 2.2), (0.36, 0.51, 2.4, 2.2)])
        grid = np.arange(0.0, 0.3601, 0.002)
        hann = np.hanning(13); hann /= hann.sum()
        smooth = lambda col: np.convolve(np.pad(np.interp(grid, head[:, 0], head[:, col]), 6, mode="edge"), hann, "valid")
        self._head = (grid, smooth(1), smooth(2), smooth(3))
        self._arcs = {}
        self._wide = Chebyshev.fit(np.sqrt(wide[:, 0]), wide[:, 1], 6, domain=[0, 1])
        self._back = Chebyshev.fit(np.sqrt(live[:, 0]), live[:, 1], 5, domain=[0, 1])
        self.fit_error = {"height_mm": float(np.abs(self._h(u) - height).max()),
                          "width_mm": float(np.abs(2 * self._w(u) - 2 * w).max())}

    def _height(self, s):
        """Height of the body. The snout is a wedge seen from the side: about 0.6 mm tall at the lips and
        deepening evenly to the front of the eye (measured on close-up photos of two live and two fresh fish:
        about 1.3 mm at 0.6 mm behind the tip, 1.9 at 1 mm, 2.9 at 2 mm). Behind that, the fit to the scan."""
        wedge = (0.62 + 44.0 * s) * self.SL / 35.64
        return wedge + (self._h(np.sqrt(s)) - wedge) * smoothstep((s - 0.035) / 0.03)

    @staticmethod
    def _round_front(s):
        """Seen from above the snout ends in a broad arc, not a point or a square: this share of the fitted
        half-width, from 0 at the very tip to 1 at 6% of SL (read off a top-down photo of a level fish:
        0.44 of it at 0.1 mm behind the tip, 0.74 at 0.3 mm, 0.87 at 0.6 mm, 0.95 at 1 mm)."""
        t = np.clip(s / 0.06, 0.0, 1.0)
        return (1 - (1 - t) ** 3) ** (1 / 3)

    def _stretch(self):
        """Body fraction -> distance behind the snout as a fraction of SL, with the trunk (not the head or the
        tail base) shortened or lengthened by trunk_length: short-bodied varieties have a short trunk."""
        s = np.linspace(0, 1, 1001)
        k = 1 + (self.p["trunk_length"] - 1) * smoothstep((s - 0.28) / 0.06) * (1 - smoothstep((s - 0.90) / 0.08))
        return s, np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) / 2 * np.diff(s))])

    def warp_x(self, x):
        """Where a point built at x (mm, on the unshortened body) ends up."""
        s, g = self._stretch()
        u = -x / self.SL
        return -self.SL * (float(np.interp(u, s, g)) if u <= 1 else g[-1] + (u - 1))

    def unwarp_s(self, x):
        """Body fraction of a point at x (mm) on the finished body."""
        s, g = self._stretch()
        return float(np.interp(-x / self.SL, g, s))

    def curves(self, s):
        """top, bottom, half-width, height of the widest point, roundness above and below, at s (0..1)."""
        s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
        u, p = np.sqrt(s), self.p
        deep = 1 + (p["depth"] - 1) * smoothstep((s - 0.10) / 0.25)     # the trunk deepens; the head keeps its size
        h = self._height(s) * deep * (1 + (p["tail_stalk_depth"] - 1) * smoothstep((s - 0.80) / 0.20))
        # the body is laid out about a straight axis at z = 0 (the backbone: the dark mid-side line of a live
        # fish is straight). The back's height above that axis is measured from a levelled photo of a live
        # fish; the scan and the drawings are of dead fish, which sag at the head and tail.
        top = self._back(u) * self.SL / 35.64
        top = top + (deep - 1) * 0.35 * h
        bot = top - h - p["belly_mm"] * np.exp(-((s - 0.40) / 0.16) ** 2)
        w = np.maximum(self._wide(u) * self.SL / 35.64 * p["width"] * self._round_front(s), 0.2)
        grid, h_zw, h_nu, h_nl = self._head
        k = 1 - smoothstep((s - 0.28) / 0.08)                            # the head's own shape, fading into the trunk's
        zwf = np.clip(self._zwf(u), 0.35, 0.75)
        nu, nl = np.clip(self._nu(u), 1.8, 3.2), np.clip(self._nl(u), 1.8, 3.2)
        zwf = zwf + (np.interp(s, grid, h_zw) - zwf) * k
        nu = nu + (np.interp(s, grid, h_nu) - nu) * k
        nl = nl + (np.interp(s, grid, h_nl) - nl) * k
        return top, bot, w, bot + zwf * (top - bot), nu, nl

    def _arc(self, a, b, n):
        """A quarter of a rounded section (half-axes a, b; squareness n): the angle, and the share of the
        quarter's length covered by then."""
        key = (round(a, 4), round(b, 4), round(n, 3))
        if key not in self._arcs:
            q = np.linspace(0, 1, 241)
            ang = (np.pi / 2) * (q - np.sin(2 * np.pi * q) / (2 * np.pi))      # fine steps at both ends
            y, z = a * np.cos(ang) ** (2 / n), b * np.sin(ang) ** (2 / n)
            d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(y), np.diff(z)))])
            self._arcs[key] = (ang, d / d[-1])
        return self._arcs[key]

    def point(self, s, th):
        top, bot, w, zw, nu, nl = (float(v) for v in self.curves(s))
        c, sn = math.cos(th), math.sin(th)
        n = nu if sn >= 0 else nl
        b = (top - zw) if sn >= 0 else (zw - bot)
        # Points are spread along the outline as they would be on a plainly rounded section, however square
        # this one is: a flat-roofed head would otherwise crowd them into its corners.
        ang = math.atan2(abs(sn), abs(c))
        a0, f0 = self._arc(w, b, 2.4)
        a1, f1 = self._arc(w, b, n)
        ang = float(np.interp(np.interp(ang, a0, f0), f1, a1))
        y = w * math.copysign(math.cos(ang) ** (2 / n), c)
        z = zw + b * math.copysign(math.sin(ang) ** (2 / n), sn)
        return Vector((-s * self.SL, y, z))

    def mid(self, s):
        top, bot = self.curves(s)[:2]
        return float((top + bot) / 2)


# -------------------------------------------------------------- head layout

# The mouth, in mm at SL 35.64, read off close-up photos (refs/photos.tsv group 1). It is upturned: the lips
# meet just under the top of the snout tip and the line between them runs back and down to the corners.
MOUTH = dict(half_width=1.45,       # corner to centre plane: the mouth is about two thirds as wide as the head
             depth=0.70,            # how far behind the front of the lips the corners sit
             front=-0.05,           # where the lips meet at the front, behind the tip of the lower lip
             below_top=0.23,        # ... and how far under the top of the snout tip
             drop=0.65,             # the corners sit this far below the front
             upper=0.22, lower=0.36,    # height of the upper and of the lower lip at the front
             jut=0.15)              # the lower lip stands this far ahead of the upper (parenti2008)
GAPE = (MOUTH["depth"] - MOUTH["front"]) / 35.64     # how far back the corners of the mouth sit, as a fraction of SL
S_GILL = 0.226      # rear edge of the gill cover at mid-side


def ring_shift(s, th):
    """How far a ring is slid along the body at angle th, so rings follow the head's features."""
    c = abs(math.cos(th))
    # rings near the snout wrap round the mouth: corners back, front centre forward
    mouth = 0.018 * c ** 3 * max(0.0, 1 - s / 0.16) ** 2
    # the ring at the gill cover's rear edge sweeps forward toward the throat and, less, toward the back
    # one broad curve: furthest back just below mid-side, forward to under the eye's rear edge at the throat
    deg = math.degrees(math.asin(max(-1.0, min(1.0, math.sin(th)))))
    sweep = 0.070 * smoothstep((-deg - 12) / 66) + 0.020 * smoothstep((deg - 2) / 30)
    gill = -sweep * math.exp(-((s - S_GILL) / 0.095) ** 2)
    return mouth + gill


def mouth_curve(prof, t):
    """A point (mm, left side) on the line where the lips meet: t = 0 at the front, 1 at the corner. From
    above the line is a broad arc; from the side it runs back and down, because the mouth is upturned."""
    k, M = prof.SL / 35.64, MOUTH
    z0 = float(prof.curves(0.006)[0]) - M["below_top"] * k
    return Vector(((M["front"] - M["depth"] * t ** 2.4) * k,
                   M["half_width"] * k * math.sqrt(prof.p["width"]) * t,
                   z0 - M["drop"] * k * t ** 1.6))


def mouth_line(prof, s):
    """Height of the line where the lips meet, at s (fraction of SL) behind the snout tip. Behind the corners
    it carries on down to the jaw joint, as the line between the lower jaw and the cheek."""
    k, M = prof.SL / 35.64, MOUTH
    u = (s * prof.SL + M["front"] * k) / (M["depth"] * k)
    if u <= 1.0:
        return mouth_curve(prof, max(0.0, u) ** (1 / 2.4)).z
    top, bot = (float(v) for v in prof.curves(JAW_JOINT_S)[:2])
    zc, zj = mouth_curve(prof, 1.0).z, bot + 0.25 * (top - bot)
    return zc + (zj - zc) * float(smoothstep((s - GAPE) / (JAW_JOINT_S - GAPE)))


# --------------------------------------------------------------------- body

def new_layers(bm):
    L = {"s": bm.verts.layers.float.new("s"), "theta": bm.verts.layers.float.new("theta"),
         "part": bm.verts.layers.int.new("part"),          # 0 skin, 1 lip, 2 inside the mouth, 4 tail fin
         "fin": bm.verts.layers.int.new("fin"),            # which fin a point belongs to (0 none)
         "level": bm.verts.layers.float.new("fin_level"),  # 0 at the fin base, 1 at its edge
         "u": bm.verts.layers.float.new("ray_u"),          # across a fin, counted in rays: whole numbers lie on rays
         "amp": bm.verts.layers.float.new("ray_amp"),      # how far the rays stand out of the membrane (m)
         "scale": bm.verts.layers.float.new("scale_amp"),  # how far the scales' rear edges stand up (m); 0 off the skin
         "rows": bm.verts.layers.float.new("scale_v"),     # round the body, counted in scale rows from the belly line
         "grow": bm.verts.layers.float_vector.new("fin_grow"),   # paired fins: a ray's whole reach (m), base to tip
         "seed": bm.verts.layers.int.new("fish_seed"),     # the fish's seed, for the modifiers
         "ring": bm.verts.layers.float.new("ring"), "col": bm.verts.layers.int.new("col"), "side": bm.verts.layers.int.new("side"),
         "uv": bm.loops.layers.uv.new("UVMap")}
    return L


def coons_cap(bm, ring):
    """Close a ring with a square grid of quads."""
    n = len(ring)
    q, c0 = n // 4, n // 8
    g = [[None] * (q + 1) for _ in range(q + 1)]
    for t in range(q + 1):
        g[0][t] = ring[(c0 + t) % n]
        g[t][q] = ring[(c0 + q + t) % n]
        g[q][t] = ring[(c0 + 3 * q - t) % n]
        g[t][0] = ring[(c0 + n - t) % n]
    new = []
    for b_ in range(1, q):
        for a_ in range(1, q):
            a, b = a_ / q, b_ / q
            p = ((1 - b) * g[0][a_].co + b * g[q][a_].co + (1 - a) * g[b_][0].co + a * g[b_][q].co
                 - ((1 - a) * (1 - b) * g[0][0].co + a * (1 - b) * g[0][q].co
                    + (1 - a) * b * g[q][0].co + a * b * g[q][q].co))
            g[b_][a_] = bm.verts.new(p)
            new.append(g[b_][a_])
    for b_ in range(q):
        for a_ in range(q):
            bm.faces.new((g[b_][a_], g[b_][a_ + 1], g[b_ + 1][a_ + 1], g[b_ + 1][a_]))
    return new


def build_body(prof):
    """Skin tube with bent rings, the mouth and its cavity, and the tail fin as the tube carried on."""
    SL, p = prof.SL, prof.p
    bm = bmesh.new()
    L = new_layers(bm)
    rings = []

    def ring(points, s, part=0, **tags):
        vs = []
        for k, pt in enumerate(points):
            v = bm.verts.new(Vector(pt) * MM)
            v[L["s"]], v[L["theta"]], v[L["part"]] = (s[k] if hasattr(s, "__len__") else s), TH[k], part
            for name, val in tags.items():
                v[L[name]] = val
            vs.append(v)
        return vs

    def skin(a, b):
        return [bm.faces.new((a[k], a[(k + 1) % N], b[(k + 1) % N], b[k])) for k in range(N)]

    # The lips and the inside of the mouth: rings round the mouth. Every point starts on the line where
    # the lips meet and is moved up (upper lip) or down (lower lip) and forward or back from there.
    k_, M = SL / 35.64, MOUTH

    def lip_ring(part, fwd_up, fwd_lo, rise, sy=1.0, back=0.0, centre=None, wide=0.0):
        """fwd_*: how far forward of the line the ring sits, as (at the corner, at the front), mm.
        rise(h): how far above or below the line, given the lip's own height h there. back: mm into the
        mouth. centre: the height the ring is centred on, from the line's height (inside the mouth)."""
        pts, ss = [], []
        for th in TH:
            c, sn = math.cos(th), math.sin(th)
            t = abs(c) ** 0.8
            q = 1 - t * t
            m_ = mouth_curve(prof, t)
            up = sn >= 0
            lip_h = ((M["upper"] - 0.10 * t) if up else (M["lower"] - 0.12 * t)) * k_
            a_, b_ = fwd_up if up else fwd_lo
            x = m_.x + (a_ + (b_ - a_) * q - back) * k_
            y = math.copysign(m_.y * sy + wide * k_ * t, c) if abs(c) > 1e-9 else 0.0
            zc = m_.z if centre is None else centre(m_.z)
            pts.append((x, y, zc + (1 if up else -1) * rise(lip_h) * abs(sn) ** 0.6))
            ss.append(max(0.0005, -x / SL))
        return ring(pts, ss, part, ring=float(S[0]))

    # skin rings; the first is the outer edge of the lips
    for i, s in enumerate(S):
        if i == 0:
            rings.append(lip_ring(0, (-0.12, -0.14), (-0.10, 0.10), lambda h: 1.12 * h, wide=0.10))
            continue
        sw = [min(1.0, max(0.004, s + ring_shift(s, th))) for th in TH]
        rings.append(ring([prof.point(sw[k], TH[k]) for k in range(N)], sw, ring=s))
    for a, b in zip(rings[:-1], rings[1:]):
        skin(a, b)

    first = rings[0]
    gap = lambda h: 0.012 * k_
    lip0 = lip_ring(1, (-0.04, 0.0), (-0.04, M["jut"] + 0.07), lambda h: 0.5 * h, wide=0.05)   # the swell of each lip
    lip = lip_ring(1, (0.0, 0.0), (0.0, M["jut"] - 0.07), gap)                                   # where they close
    lip_in = lip_ring(2, (0.0, 0.0), (0.0, 0.0), gap, sy=0.93, back=0.25)
    # the mouth's cavity runs back and down, under the eyes
    cav1 = lip_ring(2, (0, 0), (0, 0), lambda h: 0.24 * k_, sy=0.85, back=1.00, centre=lambda z: 0.55 * z + 0.02 * k_)
    cav2 = lip_ring(2, (0, 0), (0, 0), lambda h: 0.34 * k_, sy=0.45, back=2.00, centre=lambda z: 0.30 * z - 0.45 * k_)
    cav3 = lip_ring(2, (0, 0), (0, 0), lambda h: 0.28 * k_, sy=0.35, back=2.90, centre=lambda z: 0.20 * z - 0.85 * k_)
    for a, b in ((lip0, first), (lip, lip0), (lip_in, lip), (cav1, lip_in), (cav2, cav1), (cav3, cav2)):
        skin(a, b)
    for v in coons_cap(bm, cav3):
        v[L["part"]], v[L["s"]] = 2, 0.09
    prof.mouth = [(k, v.co / MM, math.sin(TH[k]) > 0) for k, v in enumerate(lip_in)]
    for rg, lift in ((cav1, 0.12), (cav2, 0.20)):          # tongue: a low ridge on the floor of the mouth
        for k in [N - 4 + i for i in range(4)] + list(range(5)):
            rg[k].co.z += lift * math.cos(math.radians(360.0 / N * min(k, N - k)) * 3.5) * MM

    # tail fin: carry the tube on past the tail base, flatten it and fan it out
    top1, bot1, w1, zw1, _, _ = (float(v) for v in prof.curves(1.0))
    zmid, hh = (top1 + bot1) / 2, (top1 - bot1) / 2
    length = 0.21 * SL * p["caudal"]
    prof.caudal = {"zmid": zmid, "hh": hh, "H": 0.115 * SL * p["caudal"], "length": length}
    tri = np.array([math.asin(max(-1, min(1, math.sin(t)))) / (math.pi / 2) for t in TH])   # -1 belly edge .. +1 back edge
    last = rings[-1]
    for i_, v in enumerate(last):                            # where the scales end: a slightly raised, convex edge
        v.co.x -= 0.30 * (1 - tri[i_] ** 2) * MM
        v.co.y *= 1.07
    base = [v.co / MM for v in last]
    for i_, v in enumerate(last):
        v[L["u"]] = min(i_, N - i_) / 2
    nseg = 12
    prev = last
    for j in range(1, nseg + 1):
        f = j / nseg
        half_h = hh + (0.115 * SL * p["caudal"] - hh) * f ** 0.85          # the fin spreads to about 23% SL tall
        swell = (w1 - 0.05) * (1 - smoothstep(f / 0.30))
        k = smoothstep(f / 0.25)                                           # blend from the round stalk to the flat fin
        pts = []
        for i_ in range(N):
            zf = zmid + tri[i_] * half_h * (1 - 0.06 * smoothstep((f - 0.8) / 0.2) * tri[i_] ** 2)
            ray = i_ % 2 == 0                                # alternate points round the fin are rays
            # even thickness on the very last ring: the end cap folds through itself otherwise
            thick = 0.035 + swell + 0.05 * abs(tri[i_]) ** 8 * (j != nseg)
            yf = math.copysign(thick * (1 - abs(tri[i_]) ** 6), math.cos(TH[i_])) if abs(math.cos(TH[i_])) > 1e-9 else 0.0
            x = -SL - length * f * (1 - 0.10 * abs(tri[i_]) ** 4 * smoothstep((f - 0.6) / 0.4))   # squared off, corners rounded
            x += 0.5 * (1 - ray_len("caudal", min(i_, N - i_), ray, p)) * length * smoothstep((f - 0.6) / 0.4)
            pts.append((x, (1 - k) * base[i_].y + k * yf, (1 - k) * (base[i_].z + (zf - base[i_].z) * f) + k * zf))
        cur = ring(pts, 1.0 + 0.21 * f, 4, fin=1, level=f)
        for i_, v in enumerate(cur):
            v[L["u"]], v[L["amp"]] = min(i_, N - i_) / 2, 0.04 * MM
        skin(prev, cur)
        prev = cur
    for v in coons_cap(bm, prev):
        v[L["part"]], v[L["s"]], v[L["fin"]], v[L["level"]] = 4, 1.21, 1, 1.0

    # surface mapping: u along the body, v round it, seam on the belly line
    for f in bm.faces:
        ks = [round((lp.vert[L["theta"]] + math.pi / 2) / (2 * math.pi) * N) % N for lp in f.loops]
        wrap = max(ks) - min(ks) > N // 2
        for lp, k in zip(f.loops, ks):
            lp[L["uv"]].uv = (lp.vert[L["s"]] / 1.25, ((k + N) if (wrap and k < N // 2) else k) / N)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm, L, rings


# ----------------------------------------------------------- head features

def surface_normal(prof, s, th):
    a = prof.point(s, th + 0.02) - prof.point(s, th - 0.02)
    b = prof.point(min(1.0, s + 0.004), th) - prof.point(max(0.0, s - 0.004), th)
    n = a.cross(b).normalized()
    return n if n.dot(Vector((0, math.cos(th), math.sin(th)))) > 0 else -n


def is_skin(f, L):
    return all(v[L["part"]] == 0 and v[L["fin"]] == 0 for v in f.verts)


def add_head_features(bm, L, rings, prof):
    """Eye sockets with round rims, nostril pits, and the gill opening under a raised gill-cover edge."""
    SL = prof.SL
    R = 0.046 * SL * prof.p["eye"]                       # eye diameter about 9% of SL (asai2011, and its fig. 1)
    crease = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    eyes, rims = {}, {}
    for side, sign in (("L", 1), ("R", -1)):
        want_z = float(prof.curves(0.098)[0]) - 0.35 - 0.95 * R
        deg = min(range(-40, 41), key=lambda a: abs(prof.point(0.098, math.radians(a)).z - want_z))
        th = math.radians(deg if sign > 0 else 180 - deg)
        pe, d = prof.point(0.098, th), surface_normal(prof, 0.098, th)
        eyes[side] = (pe - d * 0.70 * R, d)
        # The eye's patch of skin is cut out and rebuilt as rings about the eye's axis, so that the socket's
        # rim and the edge of the clear cornea are whole loops of edges (true circles), not steps of the grid.
        def pick(frac):
            fs = []
            for f in bm.faces:
                if is_skin(f, L):
                    q = f.calc_center_median() / MM - pe
                    if abs(q.dot(d)) < R and (q - d * q.dot(d)).length < frac * R:
                        fs.append(f)
            return fs

        def rim_loop(fs):
            inside, nb = set(fs), {}
            for f in fs:
                for e in f.edges:
                    if any(g not in inside for g in e.link_faces):
                        for v in e.verts:
                            nb.setdefault(v, []).append(e.other_vert(v))
            if not nb or any(len(x) != 2 for x in nb.values()):
                return None
            start = next(iter(nb))
            loop, prev_v = [start], None
            while True:
                nxt = [o for o in nb[loop[-1]] if o is not prev_v] or nb[loop[-1]]
                if nxt[0] is start and prev_v is not None:
                    break
                prev_v = loop[-1]
                loop.append(nxt[0])
                if len(loop) > len(nb):
                    return None
            return loop if len(loop) == len(nb) else None

        sel = loop = None
        for frac in (0.86, 0.88, 0.84, 0.90, 0.82, 0.92, 0.80, 0.94, 0.78):
            fs = pick(frac)
            lp = rim_loop(fs)
            if lp and len(lp) % 4 == 0:
                sel, loop = fs, lp
                break
        if loop is None:
            raise RuntimeError("no clean rim found for the eye socket")
        rel = lambda v: v.co / MM - pe
        if sum(rel(a_).cross(rel(b_)).dot(d) for a_, b_ in zip(loop, loop[1:] + loop[:1])) < 0:
            loop.reverse()                                   # counter-clockwise seen from outside
        nr = len(loop)
        e1 = d.cross(Vector((1, 0, 0))).normalized()
        e2 = d.cross(e1)
        ang_u = np.unwrap([math.atan2(rel(v).dot(e2), rel(v).dot(e1)) for v in loop])
        a0 = float(np.mean([ang_u[i] - 2 * math.pi * i / nr for i in range(nr)]))
        rr = float(np.mean([(rel(v) - d * rel(v).dot(d)).length for v in loop]))
        axs = np.array([rel(v).dot(d) for v in loop])
        for _ in range(3):                                   # the rim's height above the eye's plane, evened out
            axs = (np.roll(axs, 1) + axs + np.roll(axs, -1)) / 3
        # the rim stands clear of the eyeball (radius 1.06 R about a centre 0.70 R behind the skin)
        axs = np.maximum(axs, math.sqrt(max(0.0, (1.11 * R) ** 2 - rr ** 2)) - 0.70 * R)
        dirs = [e1 * math.cos(a0 + 2 * math.pi * i / nr) + e2 * math.sin(a0 + 2 * math.pi * i / nr) for i in range(nr)]
        held = set(loop) | {v for f in sel for v in f.verts}
        bmesh.ops.delete(bm, geom=sel, context="FACES")
        for i, v in enumerate(loop):
            v.co = (pe + d * float(axs[i]) + dirs[i] * rr) * MM
        ce = pe - d * 0.70 * R
        Rd = float(np.mean([(v.co / MM - ce).length for v in loop])) * 1.04

        def dome(i, frac):
            base = pe + d * float(axs[i]) + dirs[i] * rr * frac
            k = float(smoothstep((1 - frac) / 0.45))
            return base.lerp(ce + (base - ce).normalized() * Rd, k) * MM

        def tag(v, src):
            v[L["s"]] = min(1.0, max(0.0, -v.co.x / MM / SL))
            v[L["theta"]], v[L["ring"]], v[L["part"]] = src[L["theta"]], src[L["ring"]], 0

        prev_ring = loop
        for frac, mat in ((0.90, 0), (0.74, 1), (0.50, 1)):  # a rim of skin, then the clear cornea
            cur = []
            for i in range(nr):
                nv = bm.verts.new(dome(i, frac))
                tag(nv, loop[i])
                cur.append(nv)
            for i in range(nr):
                f = bm.faces.new((prev_ring[i], prev_ring[(i + 1) % nr], cur[(i + 1) % nr], cur[i]))
                f.material_index = mat
            prev_ring = cur
        before = set(bm.faces)
        for nv in coons_cap(bm, prev_ring):
            nv.co = (ce + (nv.co / MM - ce).normalized() * Rd) * MM
            tag(nv, min(prev_ring, key=lambda o: (o.co - nv.co).length))
        for f in set(bm.faces) - before:
            f.material_index = 1
            if f.normal.dot(d) < 0:
                f.normal_flip()
        # even out the skin just outside the new rim
        near1 = {o for v in loop for e in v.link_edges for o in (e.other_vert(v),)} - held
        near2 = {o for v in near1 for e in v.link_edges for o in (e.other_vert(v),)} - held - set(loop)
        loose = [v for v in near1 | near2 if v.is_valid and abs(v.co.y) > 1e-9 and v[L["part"]] == 0 and v[L["fin"]] == 0]
        for _ in range(EYE_SMOOTH):
            bmesh.ops.smooth_vert(bm, verts=loose, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)

        # the orbit: skin round the socket swells out over the eyeball, so the eye stands proud of the head
        # (seen from above in life) and the ball never shows through the skin beside the socket
        cb, Rb, wb = pe - d * 0.70 * R, 1.15 * R, 0.15 * R
        swollen = []
        for v in bm.verts:
            if v[L["part"]] != 0 or v[L["fin"]] != 0:
                continue
            q = v.co / MM - cb
            r = q.length
            if r > Rb + wb or r < 1e-6:
                continue
            q0 = v.co / MM - pe
            if (q0 - d * q0.dot(d)).length <= rr * 1.001 and abs(q0.dot(d)) < R:
                continue                                     # the socket's own rings
            h = max(0.0, min(1.0, 0.5 + 0.5 * (r - Rb) / wb))
            new = cb + q * ((Rb + (r - Rb) * h + wb * h * (1 - h)) / r)
            if abs(v.co.y) < 1e-9:
                new.y = 0.0
            v.co = new * MM
            swollen.append(v)
        # even the swelling out, then make sure it still clears the eyeball everywhere
        centre = [v for v in swollen if abs(v.co.y) < 1e-9]
        for _ in range(4):
            bmesh.ops.smooth_vert(bm, verts=swollen, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for v in centre:
            v.co.y = 0.0
        for v in swollen:
            q = v.co / MM - cb
            if q.length < 1.11 * R and v not in centre:
                v.co = (cb + q.normalized() * 1.11 * R) * MM

        rims[side] = [v.co / MM for v in loop]

        # nostril: a small rimmed pit on the snout
        for s_n, deg in ((0.018, 50), (0.037, 58)):          # front and rear nostril
            pn = prof.point(s_n, math.radians(deg if sign > 0 else 180 - deg))
            near = min((f for f in bm.faces if is_skin(f, L) and f.material_index == 0),
                       key=lambda f: (f.calc_center_median() / MM - pn).length)
            bmesh.ops.inset_region(bm, faces=[near], thickness=0.02 * MM, depth=0.0)
            cen, nrm_ = near.calc_center_median(), near.normal.copy()
            for v_ in near.verts:                            # a pore about 0.15 mm across, whatever the face's size
                v_.co = cen + (v_.co - cen).normalized() * 0.075 * MM + nrm_ * 0.02 * MM
            bmesh.ops.inset_region(bm, faces=[near], thickness=0.02 * MM, depth=-0.10 * MM)

    # gill opening: one band of faces behind the gill cover's edge, from high on one side,
    # under the throat, to high on the other
    ig = int(np.argmin(np.abs(S - S_GILL)))
    kt = at_angle(17)                                    # the opening reaches up to about the top of the pupil
    ks = list(range(N - kt, N)) + list(range(0, kt))
    front, back = rings[ig], rings[ig + 1]
    band = []
    for k in ks:
        f = bm.faces.get((front[k], front[(k + 1) % N], back[(k + 1) % N], back[k]))
        if f:
            band.append(f)
    flap = [front[k] for k in ks] + [front[kt]]
    # The gill cover is a domed plate (the gill chamber swells the head here: it is the head's widest part),
    # rising from the cheek crease behind the eye to its free rear edge, which stands proud of the body.
    DOME, REACH = 0.18, 10                                 # mm out of the head's surface; rings forward of the edge
    plate = lambda u: float(smoothstep(u / 0.7)) * (1 - 0.15 * float(smoothstep((u - 0.75) / 0.25)))
    for i, v in enumerate(flap):
        w = min(1.0, min(i, len(flap) - 1 - i) / 3)        # fades out at both ends of the opening
        k_ = front.index(v)
        deg = math.degrees(math.asin(max(-1.0, min(1.0, math.sin(TH[k_])))))
        soft = 0.45 + 0.55 * float(smoothstep((deg + 85) / 45))   # the membrane under the throat is thinner
        for back_i in range(REACH + 1):
            u_ = rings[ig - back_i][k_]
            if u_.is_valid and u_[L["part"]] == 0:
                zc = prof.mid(u_[L["s"]])
                out = Vector((0, u_.co.y / MM, u_.co.z / MM - zc)).normalized()
                u_.co += out * DOME * plate(1 - back_i / REACH) * w * soft * MM
        v.co += Vector((-0.22, 0, 0)) * w * MM              # the edge overhangs the opening
    for a, b in zip(flap[:-1], flap[1:]):
        e = bm.edges.get((a, b))
        if e:
            e[crease] = 0.85
    bmesh.ops.inset_region(bm, faces=band, thickness=0.06 * MM, depth=-1.15 * MM, use_even_offset=False)
    lift_w = {}
    for i, f in enumerate(band):
        w = min(1.0, min(i, len(band) - 1 - i) / 3)
        if w >= 1.0:
            f.material_index = 2                           # floor of the slit: the gills, seen when the cover lifts
        for v in f.verts:
            lift_w[v] = min(lift_w.get(v, 1.0), w)
    for v, w in lift_w.items():                            # the slit shallows out toward each end
        zc = prof.mid(v[L["s"]])
        out = Vector((0, v.co.y / MM, v.co.z / MM - zc)).normalized()
        v.co += out * (1 - w) * 1.05 * MM

    def groove(s_at, ks, depth, thick):
        """A shallow crease: one band of faces behind the ring at s_at, pressed in."""
        i = int(np.argmin(np.abs(S - s_at)))
        fs = [bm.faces.get((rings[i][k], rings[i][(k + 1) % N], rings[i + 1][(k + 1) % N], rings[i + 1][k]))
              for k in ks if all(v.is_valid for v in (rings[i][k], rings[i][(k + 1) % N], rings[i + 1][(k + 1) % N], rings[i + 1][k]))]
        fs = [f for f in fs if f is not None]
        if fs:
            bmesh.ops.inset_region(bm, faces=fs, thickness=thick * MM, depth=-depth * MM, use_even_offset=False)

    # cheek crease (the front edge of the gill cover's plate): a crescent behind and below the eye,
    # following the same sweep as the gill opening
    left = list(range(at_angle(-75), at_angle(8)))
    groove(float(S[ig - 7]), left, 0.03, 0.04)
    groove(float(S[ig - 7]), [N - 1 - k for k in left], 0.03, 0.04)

    def groove_along(k, i0, i1, depth, thick):
        """A shallow crease running along the body: the faces between points k and k+1, rings i0..i1."""
        fs = []
        for i in range(i0, i1):
            quad = (rings[i][k % N], rings[i][(k + 1) % N], rings[i + 1][(k + 1) % N], rings[i + 1][k % N])
            if all(v.is_valid for v in quad):
                f = bm.faces.get(quad)
                if f is not None and f.material_index == 0:
                    fs.append(f)
        if fs:
            bmesh.ops.inset_region(bm, faces=fs, thickness=thick * MM, depth=-depth * MM, use_even_offset=False)

    at = lambda s_: int(np.argmin(np.abs(S - s_)))
    n8 = N // 8
    for back in (0.018, 0.034, 0.050):            # rays of the soft membrane under the throat (five a side in life):
        groove(S_GILL - back, list(range(2, 7)), 0.018, 0.03)                 # each side's own, not across the
        groove(S_GILL - back, list(range(N - 7, N - 2)), 0.018, 0.03)         # centre line, so the profile stays smooth
    groove_along(N - 1, at(0.016), at(0.050), 0.06, 0.05)      # groove under the chin, between the two halves
    groove_along(0, at(0.016), at(0.050), 0.06, 0.05)          # of the lower jaw
    return {"eye_radius_mm": R, "eyes": eyes, "eye_rims": rims, "gill_ring": ig}


def cube_sphere(radius, n=8):
    """A sphere of quads (a cube blown up), as (bmesh, list of unit directions)."""
    bm = bmesh.new()
    seen = {}

    def vert(c):
        key = tuple(round(x, 6) for x in c)
        if key not in seen:
            seen[key] = bm.verts.new(Vector(c).normalized() * radius)
        return seen[key]

    for axis in range(3):
        for sgn in (-1, 1):
            def pt(a, b):
                c = [0.0, 0.0, 0.0]
                c[axis], c[(axis + 1) % 3], c[(axis + 2) % 3] = sgn, a, b
                return c
            for i in range(n):
                for j in range(n):
                    a0, a1, b0, b1 = -1 + 2 * i / n, -1 + 2 * (i + 1) / n, -1 + 2 * j / n, -1 + 2 * (j + 1) / n
                    quad = [vert(pt(a0, b0)), vert(pt(a1, b0)), vert(pt(a1, b1)), vert(pt(a0, b1))]
                    bm.faces.new(quad if sgn > 0 else quad[::-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def flat_material(name, colour, **inputs):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = colour
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = colour
    for k, v in inputs.items():
        bsdf.inputs[k].default_value = v
    return mat


def ring_eyeball(Re, R, phi_i, n=8, n_iris=5, n_ball=16):
    """An eyeball of quads laid out in rings about the eye's axis (local +Z, mm): a flat pupil disc
    (material 2), a shallow cone of iris (1), then the white ball (0). The pupil's and the iris's edges are
    whole rings of edges, so they are true circles and stay so under subdivision."""
    bm = bmesh.new()
    disc = lambda a, b: (a * math.sqrt(1 - b * b / 2), b * math.sqrt(1 - a * a / 2))
    g = lambda i: -1 + 2 * i / n
    per = [(i, 0) for i in range(n)] + [(n, j) for j in range(n)] + [(n - i, n) for i in range(n)] + [(0, n - j) for j in range(n)]
    ri = Re * math.sin(phi_i)
    rp, zi = ri * PUPIL_FRACTION, Re * math.cos(phi_i)
    back = 0.45                                              # the rear cap's half-angle, radians

    def cap(point, mat):
        grid = {}
        for i in range(n + 1):
            for j in range(n + 1):
                x, y = disc(g(i), g(j))
                grid[i, j] = bm.verts.new(Vector(point(x, y)) * MM)
        for i in range(n):
            for j in range(n):
                f = bm.faces.new((grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]))
                f.material_index = mat
        return [grid[ij] for ij in per]

    def ring(rho, z):
        vs = []
        for i, j in per:
            x, y = disc(g(i), g(j))
            k = rho / math.hypot(x, y)
            vs.append(bm.verts.new(Vector((x * k, y * k, z)) * MM))
        return vs

    def band(a_, b_, mat):
        m_ = len(a_)
        for k in range(m_):
            f = bm.faces.new((a_[k], a_[(k + 1) % m_], b_[(k + 1) % m_], b_[k]))
            f.material_index = mat

    z_p = zi + 0.04 * R * (1 - PUPIL_FRACTION)
    prev = cap(lambda x, y: (x * rp, y * rp, z_p), 2)
    for k in range(1, n_iris + 1):                           # iris: a shallow cone out to the ball
        tt = PUPIL_FRACTION + (1 - PUPIL_FRACTION) * k / n_iris
        cur = ring(ri * tt, zi + 0.04 * R * (1 - tt))
        band(prev, cur, 1)
        prev = cur
    for k in range(1, n_ball + 1):                           # the ball, round to the rear cap
        ph = phi_i + (math.pi - back - phi_i) * k / n_ball
        cur = ring(Re * math.sin(ph), Re * math.cos(ph))
        band(prev, cur, 0)
        prev = cur

    def rear(x, y):
        r = math.hypot(x, y)
        ph = math.pi - back * r
        k = Re * math.sin(ph) / r if r > 1e-9 else 0.0
        return (x * k, y * k, Re * math.cos(ph))
    last = cap(rear, 0)
    bmesh.ops.remove_doubles(bm, verts=prev + last, dist=1e-9)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


EYE_SMOOTH = 3
# Scale rows between the belly line and the back line, each side. Rows are 0.020 of SL apart on three
# photos (two males, one live), which is 13-14 rows round a fish of ordinary depth; 11-12 of them show from the side.
SCALE_ROWS = 14
IRIS_DEG, PUPIL_FRACTION = 50.0, 0.50      # iris edge as an angle from the eye's axis; pupil as a share of the iris


def add_eyes(feat, coll, prefix):
    """A fish eye: a turning eyeball with a flat iris and an open pupil, and a ball lens bulging through
    the pupil. The clear cover over it is part of the body's skin (see add_head_features). Returns [(object, bone it follows), ...]."""
    R = feat["eye_radius_mm"]
    mats = [flat_material("medaka_eye_white", (0.80, 0.82, 0.80, 1), Roughness=0.25, Metallic=0.6),
            flat_material("medaka_eye_iris", (0.75, 0.68, 0.45, 1), Roughness=0.3, Metallic=0.8),
            flat_material("medaka_eye_pupil", (0.005, 0.005, 0.005, 1), Roughness=0.6)]
    lens_mat = flat_material("medaka_eye_lens", (0.9, 0.95, 1.0, 0.25), Roughness=0.0, IOR=1.65, **{"Transmission Weight": 1.0})
    lens_mat.diffuse_color = (0.01, 0.012, 0.015, 0.9)       # clear glass renders black over the pupil; show it so
    phi_i = math.radians(IRIS_DEG)
    out = []
    for side, (c, d) in feat["eyes"].items():
        if side != "L":
            continue                                         # the right eye is the left one mirrored
        place = Matrix.Translation(c * MM) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()

        def finish(bm, name, materials, bone, pick=None, local=True):
            me = bpy.data.meshes.new(name)
            bm.to_mesh(me)
            bm.free()
            if local:
                me.transform(place)
            for v in me.vertices:                            # the eyeballs are big enough to meet inside the head:
                v.co.y = max(v.co.y, 0.72 * MM)              # flatten the hidden inner side, clear of the mouth's cavity
            for m_ in materials:
                me.materials.append(m_)
            for poly in me.polygons:
                poly.use_smooth = True
                if pick:
                    poly.material_index = pick[poly.index]
            ob = bpy.data.objects.new(name, me)
            coll.objects.link(ob)
            out.append((ob, bone))

        Re = 1.06 * R                                        # fills the socket, clear of the skin
        z_iris = Re * math.cos(phi_i)
        bm = ring_eyeball(Re, R, phi_i)
        finish(bm, f"{prefix}_eye_{side}", mats, f"eye_{side}")

        bm = cube_sphere(0.38 * R * MM, 6)                   # the ball lens stands a little way through the pupil
        bmesh.ops.translate(bm, verts=bm.verts[:], vec=Vector((0, 0, z_iris - 0.24 * R)) * MM)
        finish(bm, f"{prefix}_lens_{side}", [lens_mat], f"eye_{side}")

        # the socket's lining: a dark collar fixed to the head, running from just under the socket's rim in
        # to the eyeball. It closes the slit between the rim and the turning eyeball, so the hollow head
        # never shows there.
        bm = bmesh.new()
        rows = []
        for P in feat["eye_rims"][side]:
            out_ = (P - c).normalized()
            A, B = c + (P - c) * 0.985, c + out_ * 0.95 * R
            rows.append([bm.verts.new(q * MM) for q in (A, B, B - d * 0.30 * R, A - d * 0.30 * R)])
        nr = len(rows)
        for i in range(nr):
            for j in range(4):
                bm.faces.new((rows[i][j], rows[(i + 1) % nr][j], rows[(i + 1) % nr][(j + 1) % 4], rows[i][(j + 1) % 4]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        finish(bm, f"{prefix}_orbit_{side}", [flat_material("medaka_orbit", (0.03, 0.025, 0.025, 1), Roughness=0.6)], "head", local=False)
    return out


def add_teeth(prof, coll, prefix, sex):
    """Small pointed teeth along the inner edge of both lips (two irregular rows in life; one row each here),
    with two enlarged, outward-leaning rear teeth each side in males (parenti2008, yabumoto1984)."""
    bm = bmesh.new()
    roots = []
    for k, q, upper in prof.mouth:
        c = math.cos(TH[k])
        if abs(c) > 0.93 or c < 0.03:
            continue                                         # none at the corners; left side only (mirrored)
        big = sex == "M" and 0.72 < abs(c) <= 0.93
        length, rad = (0.34, 0.075) if big else (0.13, 0.04)
        tooth = cube_sphere(1.0, 2)
        direction = Vector((-0.5, (0.9 if big else 0.0) * math.copysign(1, c), -1.0 if upper else 1.0)).normalized()
        m4 = (Matrix.Translation((q + Vector((-0.05 if big else -0.14, 0, 0.07 if upper else -0.07)) + direction * length * 0.25) * MM)
              @ direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
              @ Matrix.Diagonal((rad * MM, rad * MM, length * 0.6 * MM, 1.0)))
        me = bpy.data.meshes.new("tmp_tooth")
        tooth.to_mesh(me)
        tooth.free()
        me.transform(m4)
        n0 = len(bm.verts)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        bm.verts.ensure_lookup_table()
        roots += [(q.copy(), upper)] * (len(bm.verts) - n0)
    me = bpy.data.meshes.new(prefix + "_teeth")
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    me.materials.append(flat_material("medaka_teeth", (0.9, 0.88, 0.8, 1), Roughness=0.3))
    ob = bpy.data.objects.new(prefix + "_teeth", me)
    coll.objects.link(ob)
    return ob, roots


# -------------------------------------------------------------------- fins

FIN_ID = {"caudal": 1, "dorsal": 2, "anal": 3, "pectoral_L": 4, "pectoral_R": 5, "pelvic_L": 6, "pelvic_R": 7}


def grow_fin(bm, L, faces, fin_id, nseg, place, rays=(6, 0.04), paired=False):
    """Grow a fin out of body faces, level by level. place(col, side, f) gives each point in mm.
    rays: how many fin rays, and how far (mm) they stand out of the membrane. The rays themselves are
    not in this mesh: the 'Surface detail' modifier raises them after subdivision, from ray_u and ray_amp."""
    cur = list(faces)
    cmax = max(v[L["col"]] for f in cur for v in f.verts)
    ray_u = lambda v: v[L["col"]] / cmax * (rays[0] - 1)
    for v in {v for f in cur for v in f.verts}:
        v[L["u"]] = ray_u(v)

    def tag(v, j):
        v[L["fin"]], v[L["level"]] = fin_id, j / nseg
        v[L["u"]], v[L["amp"]] = ray_u(v), rays[1] * MM
        if paired:                                       # for the 'Paired fin wear' modifier
            v[L["grow"]] = (Vector(place(v[L["col"]], 0, 1.0)) - Vector(place(v[L["col"]], 0, 0.0))) * MM

    first = 1
    if paired:
        # The base's points carry every third column number. The first level has all the columns; each
        # base face of the fin's wall meets three of them through four quads (two extra points on the wall).
        rows = {sd: sorted({v for f in cur for v in f.verts if v[L["side"]] == sd}, key=lambda v: v[L["col"]]) for sd in (1, -1)}
        inner = [e for f in cur for e in f.edges if all(g in cur for g in e.link_faces) and len(e.link_faces) == 2]
        bmesh.ops.delete(bm, geom=cur, context="FACES_ONLY")
        bmesh.ops.delete(bm, geom=list(set(inner)), context="EDGES")
        fine = {}
        for sd in (1, -1):
            fine[sd] = []
            for m_ in range(cmax + 1):
                near = rows[sd][min(len(rows[sd]) - 1, (m_ + 1) // 3)]
                v = bm.verts.new(Vector(place(m_, sd, 1 / nseg)) * MM, near)
                v[L["col"]], v[L["side"]] = m_, sd
                tag(v, 1)
                fine[sd].append(v)
            for c in range(len(rows[sd]) - 1):
                a, b = rows[sd][c], rows[sd][c + 1]
                f0, f1, f2, f3 = fine[sd][3 * c:3 * c + 4]
                pq = []
                for k_, fk in ((1, f1), (2, f2)):
                    w = bm.verts.new((a.co.lerp(b.co, k_ / 3) + fk.co) / 2, a)
                    w[L["u"]] = fk[L["u"]]
                    pq.append(w)
                for quad in ((f0, f1, pq[0], a), (f1, f2, pq[1], pq[0]), (f2, f3, b, pq[1]), (pq[0], pq[1], b, a)):
                    bm.faces.new(quad)
        for e in (0, -1):
            bm.faces.new((rows[1][e], rows[-1][e], fine[-1][e], fine[1][e]))
        cur = [bm.faces.new((fine[1][m_], fine[1][m_ + 1], fine[-1][m_ + 1], fine[-1][m_])) for m_ in range(cmax)]
        first = 2
    for j in range(first, nseg + 1):
        r = bmesh.ops.extrude_face_region(bm, geom=cur)
        left = [f for f in cur if f.is_valid]
        if left:
            bmesh.ops.delete(bm, geom=left, context="FACES")
        cur = [g for g in r["geom"] if isinstance(g, bmesh.types.BMFace)]
        for v in (g for g in r["geom"] if isinstance(g, bmesh.types.BMVert)):
            v.co = Vector(place(v[L["col"]], v[L["side"]], j / nseg)) * MM
            tag(v, j)


def fine_base(base, n0):
    """A paired fin's base points, filled in for all the fin's columns (three to each column of the body)."""
    out = {}
    for sd in (1, -1):
        for m_ in range(3 * (n0 - 1) + 1):
            i = min(m_ // 3, n0 - 2)
            out[(m_, sd)] = base[(i, sd)].lerp(base[(i + 1, sd)], m_ / 3 - i)
    return out


def thin(f, start, end=0.05):
    """Half-thickness of a fin at level f: the base width narrowing quickly to a thin sheet."""
    return end + (start - end) * (1 - float(smoothstep(f / 0.35)))


def add_fins(bm, L, rings, prof, sex):
    """Fins from the published proportions (asai2011 means, % of SL), grown from the body's own faces."""
    SL, p, M = prof.SL, prof.p, sex == "M"
    lerp = lambda a, b, t: a + (b - a) * t
    interp = lambda vals, t: float(np.interp(t, np.linspace(0, 1, len(vals)), vals))
    idx = lambda s: int(np.argmin(np.abs(S - s)))

    def median_fin(name, s0, s1, k_mid, up, rel, lean, height, n_rays, notch=False, nseg=8):
        i0, i1 = idx(s0), idx(s1)
        ncol = i1 - i0 + 1
        faces, base = [], {}
        for i in range(i0, i1 + 1):
            for dk, sd in ((-1, 1 if up else -1), (0, 0), (1, -1 if up else 1)):
                v = rings[i][(k_mid + dk) % N]
                ends = math.sin(math.pi * (i - i0 + 0.5) / ncol) ** 0.5      # the ridge fades out at both ends
                v.co.z += (0.16 if dk == 0 else 0.07) * ends * (1 if up else -1) * MM
                v[L["col"]], v[L["side"]] = i - i0, sd
                base[(i - i0, sd)] = v.co / MM
            if i < i1:
                for dk in (-1, 0):
                    a, b = (k_mid + dk) % N, (k_mid + dk + 1) % N
                    f = bm.faces.get((rings[i][a], rings[i][b], rings[i + 1][b], rings[i + 1][a]))
                    faces.append(f)

        def place(col, sd, f):
            t = col / (ncol - 1)
            c = base[(col, 0)]
            ang = math.radians(lerp(lean[0], lean[1], t))
            d = Vector((-math.sin(ang), 0, math.cos(ang) * (1 if up else -1)))
            ln = interp(rel, t) * height * SL
            if notch:                                     # male dorsal: a deep notch before the last ray
                ln *= 1 - 0.55 * math.exp(-((t - 0.80) / 0.07) ** 2)
            ray = col % 2 == 0
            ln *= ray_len(name, col, ray, prof.p)
            hw = thin(f, abs(base[(col, 1)].y), 0.03)
            return c + d * ln * f + Vector((0, sd * hw, 0))

        grow_fin(bm, L, faces, FIN_ID[name], nseg, place, rays=(n_rays, 0.045))

    if M:
        median_fin("dorsal", 0.775, 0.861, K_BACK, True, [0.70, 0.95, 1.0, 1.0, 0.98, 0.80], (58, 76), 0.189 * p["dorsal"], 6, notch=True)
        median_fin("anal", p["anal_start"], 0.905, K_BELLY, False, [0.55, 0.9, 1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88], (40, 58), 0.178 * p["anal"], 19)
    else:
        median_fin("dorsal", 0.775, 0.850, K_BACK, True, [0.75, 1.0, 1.0, 0.92, 0.80, 0.62], (58, 76), 0.139 * p["dorsal"], 6)
        median_fin("anal", p["anal_start"], 0.895, K_BELLY, False, [0.6, 0.95, 1.0, 0.92, 0.84, 0.76, 0.66, 0.55, 0.42], (42, 60), 0.138 * p["anal"], 19)

    for side, sign in (("L", 1), ("R", -1)):
        mk = (lambda k: k) if sign > 0 else (lambda k: (N - k) % N)   # mirror an index to the right side
        # pectoral: the base runs up the side behind the gill opening, from about a third of an eye's radius
        # above the eye's centre to most of a radius below it (photos; yabumoto1984 fig. 1), on a scaled lobe
        ip = idx(0.284)
        cols = list(range(at_angle(-9), at_angle(13) + 1))
        base, faces = {}, []
        for c, k in enumerate(cols):
            for ring_i, lobe in ((ip - 2, 0.07), (ip - 1, 0.15), (ip, 0.22), (ip + 1, 0.22)):
                v = rings[ring_i][mk(k)]
                out_dir = Vector((0, v.co.y, v.co.z - prof.mid(float(S[ip])) * MM)).normalized()
                v.co += out_dir * lobe * MM                  # the muscular lobe the fin stands on
            for ring_i, sd in ((ip, 1), (ip + 1, -1)):
                v = rings[ring_i][mk(k)]
                v[L["col"]], v[L["side"]] = 3 * c, sd
        ends = set()
        for kk in (cols[0] - 2, cols[0] - 1, cols[-1] + 1, cols[-1] + 2):
            for ri in range(ip - 2, ip + 4):
                ends.add(rings[ri][mk(kk)])
        for ri in (ip - 2, ip - 1, ip + 2, ip + 3):
            for kk in (cols[0], cols[0] + 1, cols[-1] - 1, cols[-1]):
                ends.add(rings[ri][mk(kk)])
        ends = [v for v in ends if v.is_valid and v[L["part"]] == 0 and v[L["fin"]] == 0]
        for _ in range(3):
            bmesh.ops.smooth_vert(bm, verts=ends, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for c, k in enumerate(cols):                         # read the base after the smoothing round it
            base[(c, 1)], base[(c, -1)] = rings[ip][mk(k)].co / MM, rings[ip + 1][mk(k)].co / MM
        base = fine_base(base, len(cols))
        for k0, k1 in zip(cols[:-1], cols[1:]):
            q = [rings[ip][mk(k0)], rings[ip][mk(k1)], rings[ip + 1][mk(k1)], rings[ip + 1][mk(k0)]]
            faces.append(bm.faces.get(q))

        def place_pec(col, sd, f, base=base, sign=sign, n=3 * (len(cols) - 1) + 1):
            t = col / (n - 1)
            mid = (base[(col, 1)] + base[(col, -1)]) / 2
            # at rest the fin lies swept back along the side, its upper edge rising a little (photos: 11-19
            # degrees) and its rays fanned through about 40 degrees
            el, out = math.radians(lerp(-22, 16, t)), math.radians(16)
            d = Vector((-math.cos(out) * math.cos(el), sign * math.sin(out) * math.cos(el), math.sin(el)))
            tan = (base[(min(col + 1, n - 1), 1)] - base[(max(col - 1, 0), 1)]).normalized()
            nrm = d.cross(tan).normalized()
            if nrm.x < 0:
                nrm = -nrm
            # the upper rays are the longest, so the fin ends in a point at its upper rear corner and its
            # rear edge slants forward toward the belly
            ln = interp([0.50, 0.58, 0.66, 0.74, 0.82, 0.89, 0.95, 0.99, 1.0, 0.93], t) * 0.192 * SL * p["pectoral"]
            half = (base[(col, 1)] - base[(col, -1)]).length / 2
            k = float(smoothstep(f / 0.3))
            start = mid + ((base[(col, sd)] - mid) * (1 - k) if sd else Vector())   # the base's own width fades into the sheet
            u = t * 9                                        # across the fin, counted in rays
            j = min(int(u), 8)
            tip = lerp(ray_len("pectoral", j, True, prof.p), ray_len("pectoral", j + 1, True, prof.p), u - j)
            notch = 1 - ray_len("pectoral", 100 + j, False, prof.p)
            reach = tip - 0.4 * notch * math.sin(math.pi * (u - j)) ** 2       # the membrane dips between rays
            return start + d * ln * f * reach + nrm * sd * thin(f, half, 0.03) * k

        grow_fin(bm, L, faces, FIN_ID[f"pectoral_{side}"], 8, place_pec, rays=(10, 0.07), paired=True)

        # pelvic: base runs along the belly, off the centre line; longer in females
        i0, i1 = idx(0.492), idx(0.522)
        ka, kb = mk(at_angle(-75)), mk(at_angle(-75) + 1)
        base, faces = {}, []
        for i in range(i0, i1 + 1):
            for k, sd in ((kb, 1), (ka, -1)):
                v = rings[i][k]
                v.co.z -= 0.12 * MM
                v[L["col"]], v[L["side"]] = 3 * (i - i0), sd
                base[(i - i0, sd)] = v.co / MM
            if i < i1:
                faces.append(bm.faces.get((rings[i][ka], rings[i][kb], rings[i + 1][kb], rings[i + 1][ka])))
        base = fine_base(base, i1 - i0 + 1)

        def place_pel(col, sd, f, base=base, sign=sign, n=3 * (i1 - i0) + 1):
            t = col / (n - 1)
            mid = (base[(col, 1)] + base[(col, -1)]) / 2
            a = math.radians(lerp(40, 14, t))
            d = Vector((-math.cos(a), sign * 0.20, -math.sin(a))).normalized()
            nrm = d.cross(Vector((-1, 0, 0))).normalized()
            if nrm.y * sign < 0:
                nrm = -nrm
            ln = interp([0.8, 1.0, 1.0, 0.9, 0.78, 0.6], t) * (0.107 if M else 0.124) * SL * p["pelvic"]
            half = (base[(col, 1)] - base[(col, -1)]).length / 2
            k = float(smoothstep(f / 0.3))
            start = mid + ((base[(col, sd)] - mid) * (1 - k) if sd else Vector())
            ray = col % 3 == 0
            return start + d * ln * f * (1 - 0.4 * (1 - ray_len("pelvic", col, ray, prof.p))) + nrm * sd * thin(f, half, 0.03) * k

        grow_fin(bm, L, faces, FIN_ID[f"pelvic_{side}"], 6, place_pel, rays=(6, 0.045), paired=True)


def add_vent(bm, L, rings, prof, sex):
    """The vent and the papilla behind it: a low swelling on the belly line ahead of the anal fin
    (larger and two-lobed in females; here just larger)."""
    size = 0.30 if sex == "F" else 0.18
    for i, s in enumerate(S):
        if 0.565 <= s <= 0.605:
            bump = size * math.sin(math.pi * (s - 0.565) / 0.040) ** 2
            for dk, share in ((0, 1.0), (1, 0.55), (-1, 0.55)):
                v = rings[i][dk % N]
                if v.is_valid and v[L["fin"]] == 0:
                    v.co.z -= bump * share * MM


def make_fish(sec, sex="F", params=None, coll_name="medaka", prefix="medaka"):
    """Body mesh with head features and fins, plus the eyes. Returns the pieces the skeleton needs."""
    p = dict(DEFAULTS)
    p.update(params or {})
    prof = Profile(sec, p)
    bm, L, rings = build_body(prof)
    add_vent(bm, L, rings, prof, sex)
    add_fins(bm, L, rings, prof, sex)
    feat = add_head_features(bm, L, rings, prof)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    # scale rows are counted by distance round the body (belly line to back line), not by angle, so the
    # scales keep their proportions where the section is tall and narrow
    half = N // 2
    table = []
    for s_i in S:
        pts = [prof.point(float(s_i), float(TH[k])) for k in range(half + 1)]
        arc = np.concatenate([[0.0], np.cumsum([(b_ - a_).length for a_, b_ in zip(pts[:-1], pts[1:])])])
        table.append(arc / arc[-1])
    if p["trunk_length"] != 1.0:
        for v in bm.verts:
            v.co.x = prof.warp_x(v.co.x / MM) * MM
    eye_c = [c_ for c_, _ in feat["eyes"].values()]
    gill_floor = {v for f in bm.faces if f.material_index == 2 for v in f.verts}
    for v in bm.verts:
        skin_ = v[L["part"]] == 0 and v[L["fin"]] == 0
        v[L["seed"]] = int(p["seed"])
        s_v = v[L["s"]]
        q_mm = v.co / MM
        on = float(smoothstep((s_v - 0.12) / 0.05))
        on *= min(float(smoothstep(((q_mm - c_).length - 1.2 * feat["eye_radius_mm"]) / (0.5 * feat["eye_radius_mm"]))) for c_ in eye_c)
        throat = float(smoothstep((math.sin(v[L["theta"]]) + 0.75) / 0.3))
        on *= throat + (1 - throat) * float(smoothstep((s_v - 0.21) / 0.04))
        v[L["scale"]] = 0.022 * MM * p["scales"] * on if (skin_ and v not in gill_floor) else 0.0
        kf = ((v[L["theta"]] + math.pi / 2) / (2 * math.pi) * N) % N
        kf = min(kf, N - kf)
        row = table[int(np.argmin(np.abs(S - v[L["s"]])))]
        v[L["rows"]] = SCALE_ROWS / 2 * float(np.interp(kf, np.arange(half + 1), row))
    report = {"verts": len(bm.verts), "faces": len(bm.faces),
              "non_quads": sum(1 for f in bm.faces if len(f.verts) != 4),
              "open_or_bad_edges": sum(1 for e in bm.edges if not e.is_manifold),
              "volume_mm3": round(bm.calc_volume() / MM ** 3, 1),
              "stray_points": sum(1 for v in bm.verts if v[L["fin"]] == 0 and abs(v.co.y) / MM > 0.12 * prof.SL)}
    coll = bpy.data.collections.get(coll_name)
    if not coll:
        coll = bpy.data.collections.new(coll_name)
        bpy.context.scene.collection.children.link(coll)
    for ob in list(coll.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    me = bpy.data.meshes.new(prefix + "_body")
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    me.materials.append(V1["material"]("medaka_body", Roughness=0.35))
    me.materials.append(flat_material("medaka_eye_cover", (1, 1, 1, 0.12), Roughness=0.0, IOR=1.34,
                                      **{"Transmission Weight": 1.0}))
    me.materials.append(flat_material("medaka_gills", (0.55, 0.08, 0.08, 1), Roughness=0.4))
    body = bpy.data.objects.new(prefix + "_body", me)
    coll.objects.link(body)
    body["SL_mm"], body["sex"] = prof.SL, sex
    for k, v in p.items():
        body["param_" + k] = v
    eyes = add_eyes(feat, coll, prefix)
    teeth, tooth_roots = add_teeth(prof, coll, prefix, sex)
    return {"body": body, "eyes": eyes, "prof": prof, "feat": feat, "report": report, "coll": coll, "prefix": prefix, "sex": sex, "teeth": teeth, "tooth_roots": tooth_roots}


# ---------------------------------------------------------------- skeleton

RAYS = {"dorsal": 6, "anal": 9, "pectoral_L": 5, "pectoral_R": 5, "pelvic_L": 3, "pelvic_R": 3}
N_CAUDAL = 9
CAUDAL_U = np.linspace(-0.86, 0.86, N_CAUDAL)
CHAIN_BOUNDS = [0.0] + list(np.linspace(0.26, 1.0, 31))
CHAIN_NAMES = ["head"] + [f"spine_{i:02d}" for i in range(1, 31)]

# Controls on the skeleton: name -> (default, min, max, what it does)
CONTROLS = {
    "swim_bend_deg": (0.0, 0, 12, "body wave: bend per spine joint at the tail"),
    "swim_freq_hz": (3.0, 0, 20, "body wave: tail beats per second"),
    "swim_wavelength": (1.0, 0.4, 3, "body wave: wavelength in body lengths"),
    "turn_deg": (0.0, -70, 70, "steady bend of the whole spine to one side: total angle, head to tail"),
    "dorsal_fold": (0.0, -0.6, 1, "dorsal fin: 0 rest, 1 laid flat along the back, negative fully erect"),
    "anal_fold": (0.0, -0.6, 1, "anal fin: as dorsal_fold"),
    "fin_wave_deg": (0.0, 0, 30, "dorsal and anal rays lean side to side in a travelling wave"),
    "caudal_spread": (0.0, -1, 1, "tail fin: 1 fanned wide, -1 closed"),
    "pec_sweep_L_deg": (0.0, -14, 75, "left pectoral: swing away from the body (negative: against it)"),
    "pec_sweep_R_deg": (0.0, -14, 75, "right pectoral: as left"),
    "pec_lift_L_deg": (0.0, -40, 40, "left pectoral: raise or lower the whole fin"),
    "pec_lift_R_deg": (0.0, -40, 40, "right pectoral: as left"),
    "pec_twist_L_deg": (0.0, -60, 60, "left pectoral: turn about the fin's own long axis"),
    "pec_twist_R_deg": (0.0, -60, 60, "right pectoral: as left"),
    "pec_spread": (0.0, -1, 1, "pectorals: fan the rays apart (1) or close them (-1)"),
    "pec_curl_deg": (0.0, -40, 40, "pectorals: bend the outer half of each ray"),
    "pec_beat_deg": (0.0, 0, 40, "pectorals: automatic sculling, swing each way"),
    "pec_beat_hz": (4.0, 0, 20, "pectorals: sculling beats per second"),
    "pelvic_spread_deg": (0.0, -25, 50, "pelvic fins: swing down and out (negative: tucked against the belly)"),
    "eat": (0.0, 0, 1, "a bite: jaw drops, throat floor drops, gill covers flare, head lifts a little"),
    "jaw_open": (0.0, 0, 1, "lower jaw alone: 0 closed, 1 fully dropped"),
    "throat_drop": (0.0, 0, 1, "floor of the mouth and throat alone"),
    "gill_flare_L": (0.0, 0, 1, "left gill cover swung out"),
    "gill_flare_R": (0.0, 0, 1, "right gill cover swung out"),
    "head_lift_deg": (0.0, -8, 12, "head pitched up at the neck"),
    "breath_hz": (2.5, 0, 8, "breathing: beats per second (my estimate for a small fish; not from a paper)"),
    "breath_depth": (0.0, 0, 1, "breathing: mouth then gill covers pump in turn"),
    "eye_yaw_L_deg": (0.0, -25, 25, "left eye: turn forward (+) or back"),
    "eye_pitch_L_deg": (0.0, -20, 20, "left eye: turn up (+) or down"),
    "eye_yaw_R_deg": (0.0, -25, 25, "right eye: turn forward (+) or back"),
    "eye_pitch_R_deg": (0.0, -20, 20, "right eye: turn up (+) or down"),
}
VAR = {"A": "swim_bend_deg", "F": "swim_freq_hz", "W": "swim_wavelength", "T": "turn_deg", "DF": "dorsal_fold",
       "AF": "anal_fold", "FW": "fin_wave_deg", "CS": "caudal_spread", "SWL": "pec_sweep_L_deg",
       "SWR": "pec_sweep_R_deg", "LFL": "pec_lift_L_deg", "LFR": "pec_lift_R_deg", "TWL": "pec_twist_L_deg",
       "TWR": "pec_twist_R_deg", "PS": "pec_spread", "PC": "pec_curl_deg", "PB": "pec_beat_deg",
       "PH": "pec_beat_hz", "PV": "pelvic_spread_deg", "E": "eat", "JO": "jaw_open", "TD": "throat_drop",
       "GL": "gill_flare_L", "GR": "gill_flare_R", "HL": "head_lift_deg", "BH": "breath_hz", "BD": "breath_depth",
       "EYL": "eye_yaw_L_deg", "EPL": "eye_pitch_L_deg", "EYR": "eye_yaw_R_deg", "EPR": "eye_pitch_R_deg"}


def chain_weights(s):
    """Share a point at s between the two nearest bones of the head-spine chain."""
    mids = [(a + b) / 2 for a, b in zip(CHAIN_BOUNDS[:-1], CHAIN_BOUNDS[1:])]
    if s <= mids[0]:
        return {CHAIN_NAMES[0]: 1.0}
    if s >= mids[-1]:
        return {CHAIN_NAMES[-1]: 1.0}
    j = int(np.searchsorted(mids, s)) - 1
    t = (s - mids[j]) / (mids[j + 1] - mids[j])
    return {CHAIN_NAMES[j]: 1 - t, CHAIN_NAMES[j + 1]: t}


def chain_bone_at(s):
    j = int(np.clip(np.searchsorted(CHAIN_BOUNDS, s) - 1, 0, len(CHAIN_NAMES) - 1))
    return CHAIN_NAMES[j]


def base_name(fin):
    """Name of a paired fin's base bone: 'pectoral_L' -> 'pectoral_base_L'."""
    return f"{fin[:-2]}_base{fin[-2:]}"


def between(xs, x):
    """Weights of x between its two neighbours in the sorted list xs: [(index, weight), ...]."""
    if x <= xs[0]:
        return [(0, 1.0)]
    if x >= xs[-1]:
        return [(len(xs) - 1, 1.0)]
    j = int(np.searchsorted(xs, x)) - 1
    t = (x - xs[j]) / (xs[j + 1] - xs[j])
    return [(j, 1 - t), (j + 1, t)]


def caudal_half_height(prof, f):
    c = prof.caudal
    return c["hh"] + (c["H"] - c["hh"]) * f ** 0.85


def build_rig(fish):
    body, prof, feat, coll, prefix = fish["body"], fish["prof"], fish["feat"], fish["coll"], fish["prefix"]
    SL = prof.SL
    bm = bmesh.new()
    bm.from_mesh(body.data)
    lay = {k: (bm.verts.layers.int if k in ("part", "fin", "col", "side") else bm.verts.layers.float).get(n)
           for k, n in (("s", "s"), ("theta", "theta"), ("part", "part"), ("fin", "fin"), ("level", "fin_level"),
                        ("ring", "ring"), ("col", "col"), ("side", "side"))}
    mean = lambda vs: sum((v.co for v in vs), Vector()) / max(1, len(vs))

    # fin rays: start, joint and end of each, from the fin's own points
    rays = {}
    for name, n in RAYS.items():
        vs = [v for v in bm.verts if v[lay["fin"]] == FIN_ID[name]]
        ncol = max(v[lay["col"]] for v in vs)
        levels = sorted({round(v[lay["level"]], 4) for v in vs})
        l1, lmid = levels[0], min(levels, key=lambda x: abs(x - 0.5))
        at = lambda near, lv: mean([v for v in near if abs(v[lay["level"]] - lv) < 1e-3])
        out = []
        for r in range(n):
            c = (r + 0.5) / n * ncol
            near = [v for v in vs if abs(v[lay["col"]] - c) <= 0.75]
            p1, pm, p2 = at(near, l1), at(near, lmid), at(near, levels[-1])
            head = p1 - (pm - p1) * (l1 / (lmid - l1))
            nrm = (mean([v for v in near if v[lay["side"]] > 0]) - mean([v for v in near if v[lay["side"]] < 0]))
            nrm = nrm.normalized() if nrm.length > 1e-9 else Vector((0, 1, 0))
            if name in ("dorsal", "anal"):
                nrm = Vector((0, 1, 0))
            stem, sfx = (name[:-2], name[-2:]) if name[-2:] in ("_L", "_R") else (name, "")
            out.append({"a": f"{stem}_ray{r + 1}_a{sfx}", "b": f"{stem}_ray{r + 1}_b{sfx}", "col": c, "head": head, "mid": pm, "tail": p2, "normal": nrm,
                        "s": float(np.mean([v[lay["s"]] for v in near]))})
        rays[name] = {"rays": out, "lmid": lmid}

    arm = bpy.data.armatures.new(prefix + "_rig")
    rig = bpy.data.objects.new(prefix + "_rig", arm)
    coll.objects.link(rig)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(name, head, tail, parent=None, connect=False, normal=None):
        eb = arm.edit_bones.new(name)
        eb.head, eb.tail = Vector(head), Vector(tail)
        d = (eb.tail - eb.head).normalized()
        if normal is None:
            normal = Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((0, 1, 0))
        eb.align_roll(Vector(normal))                       # the bone's own Z points along `normal`
        if parent:
            eb.parent, eb.use_connect = arm.edit_bones[parent], connect
        return eb

    axis = lambda s: Vector((prof.warp_x(-s * SL), 0, 0.0)) * MM
    neck = axis(CHAIN_BOUNDS[1])
    bone("root", neck, neck + Vector((0, 0, 2.0)) * MM, normal=(0, 1, 0))
    bone("head", neck, axis(0.0), "root")
    for i, name in enumerate(CHAIN_NAMES[1:], start=1):
        bone(name, axis(CHAIN_BOUNDS[i]), axis(CHAIN_BOUNDS[i + 1]), CHAIN_NAMES[i - 1] if i > 1 else "root", i > 1)
    jaw_bones(bone, prof, feat)
    for name, info in rays.items():
        rs = info["rays"]
        parent_of = lambda r: chain_bone_at(r["s"])
        if name.startswith(("pectoral", "pelvic")):
            h = sum((r["head"] for r in rs), Vector()) / len(rs)
            d = sum(((r["tail"] - r["head"]).normalized() for r in rs), Vector()).normalized()
            nrm = sum((r["normal"] for r in rs), Vector()).normalized()
            bone(base_name(name), h, h + d * 1.2 * MM, chain_bone_at(rs[0]["s"]), normal=nrm)
            parent_of = lambda r, name=name: base_name(name)
        for r in rs:
            bone(r["a"], r["head"], r["mid"], parent_of(r), normal=r["normal"])
            bone(r["b"], r["mid"], r["tail"], r["a"], True, normal=r["normal"])
    c = prof.caudal
    for r, u in enumerate(CAUDAL_U):
        pt = lambda f: Vector((prof.warp_x(-SL - c["length"] * f), 0, c["zmid"] + u * caudal_half_height(prof, f))) * MM
        bone(f"caudal_ray{r + 1}_a", pt(0.04), pt(0.5), CHAIN_NAMES[-1], normal=(0, 1, 0))
        bone(f"caudal_ray{r + 1}_b", pt(0.5), pt(1.0), f"caudal_ray{r + 1}_a", True, normal=(0, 1, 0))
    bpy.ops.object.mode_set(mode="OBJECT")

    # weights
    W = {}
    fin_name = {v: k for k, v in FIN_ID.items()}
    for v in bm.verts:
        p = v.co / MM
        fin, lv = v[lay["fin"]], v[lay["level"]]
        if fin >= 2:
            info = rays[fin_name[fin]]
            rs = info["rays"]
            wb = float(smoothstep((lv - (info["lmid"] - 0.15)) / 0.3))
            w = {}
            for j, x in between([r["col"] for r in rs], v[lay["col"]]):
                w[rs[j]["a"]], w[rs[j]["b"]] = x * (1 - wb), x * wb
        elif fin == 1:
            u = (p.z - c["zmid"]) / caudal_half_height(prof, max(lv, 1e-3))
            stalk = 1 - float(smoothstep(lv / 0.22))
            wb = float(smoothstep((lv - 0.35) / 0.3))
            w = {CHAIN_NAMES[-1]: stalk}
            for j, x in between(list(CAUDAL_U), u):
                w[f"caudal_ray{j + 1}_a"], w[f"caudal_ray{j + 1}_b"] = x * (1 - stalk) * (1 - wb), x * (1 - stalk) * wb
        else:
            w = head_weights(chain_weights(prof.unwarp_s(p.x)), p, v[lay["part"]], v[lay["theta"]], v[lay["ring"]], prof, feat)
        W[v.index] = w
    bm.free()
    groups = {}
    for i, w in W.items():
        for name, x in w.items():
            if x > 1e-4:
                if name not in groups:
                    groups[name] = body.vertex_groups.new(name=name)
                groups[name].add([i], x, "REPLACE")
    for ob, follows in fish["eyes"]:
        ob.vertex_groups.new(name=follows).add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
    teeth, tg = fish["teeth"], {}
    for i, (q, upper) in enumerate(fish["tooth_roots"]):
        for name, x in head_weights({"head": 1.0}, q, 2, math.pi / 2 if upper else -math.pi / 2, 0.0, prof, feat).items():
            if x > 1e-4:
                if name not in tg:
                    tg[name] = teeth.vertex_groups.new(name=name)
                tg[name].add([i], x, "REPLACE")

    for k, (val, lo, hi, tip) in CONTROLS.items():
        rig[k] = float(val)
        rig.id_properties_ui(k).update(min=lo, max=hi, soft_min=lo, soft_max=hi, description=tip)

    def sense(name, i, want, lever=None):
        """'' or '-': the sign that makes a positive turn about the bone's own axis i move its tip toward `want`."""
        m3 = arm.bones[name].matrix_local.to_3x3()
        lever = Vector(lever) if lever is not None else Vector(m3.col[1])
        return "" if Vector(m3.col[i]).cross(lever).dot(Vector(want)) >= 0 else "-"

    def drive(name, i, expr, names):
        """Turn the bone about its own axis i (0 X, 1 Y along the bone, 2 Z) by expr radians."""
        pb = rig.pose.bones[name]
        pb.rotation_mode = "XYZ"
        d = pb.driver_add("rotation_euler", i).driver
        d.type = "SCRIPTED"
        for var in names:
            dv = d.variables.new()
            dv.name, dv.type = var, "SINGLE_PROP"
            dv.targets[0].id, dv.targets[0].data_path = rig, f'["{VAR[var]}"]'
        d.expression = expr

    wave = lambda s: f"sin(2*pi*(F*frame/24-{s:.3f}/W))"
    mids = [(CHAIN_BOUNDS[i] + CHAIN_BOUNDS[i + 1]) / 2 for i in range(1, len(CHAIN_NAMES))]
    gains = [0.25 + 0.75 * float(smoothstep((sm - 0.3) / 0.7)) for sm in mids]
    for name, sm, gain in zip(CHAIN_NAMES[1:], mids, gains):
        sg = sense(name, 2, (0, -1, 0))
        share = gain / sum(gains)
        drive(name, 2, f"{sg}(radians(A)*{gain:.3f}*{wave(sm)}-radians(T)*{share:.4f})", ("A", "F", "W", "T"))
    for name, var, fold_to, deg in (("dorsal", "DF", (-1, 0, -0.6), 40), ("anal", "AF", (-1, 0, 0.6), 35)):
        for r in rays[name]["rays"]:
            a, b = r["a"], r["b"]
            drive(a, 2, f"{sense(a, 2, fold_to)}radians({deg})*{var}", (var,))
            for bn, ds in ((a, 0.0), (b, 0.04)):
                drive(bn, 0, f"{sense(bn, 0, (0, 1, 0))}radians(FW)*{wave(r['s'] + ds)}", ("FW", "F", "W"))
    for r, u in enumerate(CAUDAL_U):
        a, b = f"caudal_ray{r + 1}_a", f"caudal_ray{r + 1}_b"
        drive(a, 2, f"{sense(a, 2, (0, 0, 1))}radians(16)*{u:.3f}*CS", ("CS",))
        for bn, s_at in ((a, 1.06), (b, 1.16)):
            drive(bn, 0, f"{sense(bn, 0, (0, -1, 0))}radians(A)*1.3*{wave(s_at)}", ("A", "F", "W"))
    for side, sign, ph in (("L", 1, 0.0), ("R", -1, math.pi)):
        base = f"pectoral_base_{side}"
        beat = f"radians(PB)*sin(2*pi*PH*frame/24+{ph:.3f})"
        feather = f"radians(PB)*0.8*cos(2*pi*PH*frame/24+{ph:.3f})"
        drive(base, 0, f"{sense(base, 0, (0, sign, 0))}(radians(SW{side})+{beat})", (f"SW{side}", "PB", "PH"))
        drive(base, 2, f"{sense(base, 2, (0, 0, 1))}radians(LF{side})", (f"LF{side}",))
        drive(base, 1, f"{sense(base, 1, (0, sign, 0), lever=(0, 0, 1))}(radians(TW{side})+{feather})", (f"TW{side}", "PB", "PH"))
        rs = rays[f"pectoral_{side}"]["rays"]
        for j, r in enumerate(rs):
            u = (j - (len(rs) - 1) / 2) / ((len(rs) - 1) / 2)
            a, b = r["a"], r["b"]
            drive(a, 2, f"{sense(a, 2, (0, 0, 1))}radians(20)*{u:.3f}*PS", ("PS",))
            drive(b, 0, f"{sense(b, 0, (0, sign, 0))}radians(PC)", ("PC",))
        base = f"pelvic_base_{side}"
        drive(base, 0, f"{sense(base, 0, (0, sign * 0.6, -1))}radians(PV)", ("PV",))
    jaw_drivers(drive, sense)

    for ob in [body, fish["teeth"]] + [e for e, _ in fish["eyes"]]:
        ob.parent = rig                                     # so the parts travel with the skeleton
        keep_left_half(ob, [b.name for b in arm.bones])
        mm = ob.modifiers.new("Mirror", "MIRROR")
        mm.use_axis = (False, True, False)
        mm.use_clip, mm.use_mirror_merge, mm.merge_threshold = True, True, 1e-7
        mm.use_mirror_vertex_groups = True
        if ob is body:
            wear = ob.modifiers.new("Paired fin wear", "NODES")
            wear.node_group = fin_wear_nodes()
        am = ob.modifiers.new("Skeleton", "ARMATURE")
        am.object = rig
        sm_ = ob.modifiers.new("Subdivision", "SUBSURF")
        sm_.levels, sm_.render_levels = (3, 3) if ob is body else (1, 2)
    gm = body.modifiers.new("Surface detail", "NODES")
    gm.node_group = surface_detail_nodes()
    arm.display_type = "STICK"
    rig.show_in_front = True
    return rig


def fin_wear_nodes():
    """Geometry nodes, run on the mirrored cage before the skeleton: the right pectoral and pelvic fins get
    their own ray lengths and membrane notches, so the two sides of a fish do not wear identically.
    Each column of a right fin is lengthened or shortened along its ray by a random share, by the fish's seed."""
    g = bpy.data.node_groups.get("medaka_fin_wear")
    if g:
        g.nodes.clear()
    else:
        g = bpy.data.node_groups.new("medaka_fin_wear", "GeometryNodeTree")
        g.is_modifier = True
        g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N_, lk = g.nodes, g.links.new

    def attr(name, kind):
        n = N_.new("GeometryNodeInputNamedAttribute")
        n.data_type = kind
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    gi, go = N_.new("NodeGroupInput"), N_.new("NodeGroupOutput")
    rnd = N_.new("FunctionNodeRandomValue")
    rnd.data_type = "FLOAT"
    for s_ in rnd.inputs:
        if s_.type == "VALUE" and s_.name in ("Min", "Max"):
            s_.default_value = -0.05 if s_.name == "Min" else 0.03
    lk(attr("col", "INT"), rnd.inputs["ID"])
    lk(attr("fish_seed", "INT"), rnd.inputs["Seed"])
    value = next(o for o in rnd.outputs if o.type == "VALUE")
    pos, sep = N_.new("GeometryNodeInputPosition"), N_.new("ShaderNodeSeparateXYZ")
    lk(pos.outputs[0], sep.inputs[0])
    right = N_.new("ShaderNodeMath")
    right.operation = "LESS_THAN"
    lk(sep.outputs["Y"], right.inputs[0])
    right.inputs[1].default_value = 0.0
    m1, m2 = N_.new("ShaderNodeMath"), N_.new("ShaderNodeMath")
    m1.operation = m2.operation = "MULTIPLY"
    lk(value, m1.inputs[0]); lk(attr("fin_level", "FLOAT"), m1.inputs[1])
    lk(m1.outputs[0], m2.inputs[0]); lk(right.outputs[0], m2.inputs[1])
    flip = N_.new("ShaderNodeVectorMath")
    flip.operation = "MULTIPLY"
    lk(attr("fin_grow", "FLOAT_VECTOR"), flip.inputs[0])
    flip.inputs[1].default_value = (1.0, -1.0, 1.0)
    sc = N_.new("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    lk(flip.outputs[0], sc.inputs[0]); lk(m2.outputs[0], sc.inputs["Scale"])
    sp = N_.new("GeometryNodeSetPosition")
    lk(gi.outputs["Geometry"], sp.inputs["Geometry"]); lk(sc.outputs[0], sp.inputs["Offset"])
    lk(sp.outputs[0], go.inputs[0])
    return g


def surface_detail_nodes():
    """Geometry nodes for the relief too fine for the cage: fin rays and scales, raised after subdivision.
    Each ray is a ridge where
    ray_u is a whole number; past the middle of the fin it forks in two, as soft rays do, and it is
    jointed along its outer part. ray_amp sets the height and fin_level runs from the base to the edge."""
    g = bpy.data.node_groups.get("medaka_surface_detail")    # shared by every fish: rebuilt in place
    if g:
        g.nodes.clear()
    else:
        g = bpy.data.node_groups.new("medaka_surface_detail", "GeometryNodeTree")
        g.is_modifier = True
        g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N_ = g.nodes

    def put(a, sock):
        if isinstance(a, (int, float)):
            sock.default_value = a
        else:
            g.links.new(a, sock)

    def math_(op, a, b=None, c=None):
        n = N_.new("ShaderNodeMath")
        n.operation = op
        for x, s in zip((a, b, c), n.inputs):
            if x is not None:
                put(x, s)
        return n.outputs[0]

    def step(x, lo, hi):
        n = N_.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        put(x, n.inputs["Value"])
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = lo, hi
        return n.outputs["Result"]

    def attr(name):
        n = N_.new("GeometryNodeInputNamedAttribute")
        n.data_type = "FLOAT"
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    u, lv, amp = attr("ray_u"), attr("fin_level"), attr("ray_amp")
    d = math_("ABSOLUTE", math_("SUBTRACT", math_("FRACT", math_("ADD", u, 0.5)), 0.5))   # 0 on a ray, 0.5 between
    fork = math_("MULTIPLY", step(lv, 0.45, 0.72), 0.21)
    d2 = math_("ABSOLUTE", math_("SUBTRACT", d, fork))
    width = math_("SUBTRACT", 0.20, math_("MULTIPLY", step(lv, 0.45, 0.72), 0.05))
    ridge = math_("SUBTRACT", 1.0, step(math_("DIVIDE", d2, width), 0.0, 1.0))
    joint = math_("POWER", math_("ABSOLUTE", math_("SINE", math_("MULTIPLY", lv, math.pi * 11))), 6.0)
    jointed = math_("SUBTRACT", 1.0, math_("MULTIPLY", math_("MULTIPLY", joint, step(lv, 0.30, 0.45)), 0.30))
    fade = math_("MULTIPLY", step(lv, 0.02, 0.20), math_("SUBTRACT", 1.0, math_("MULTIPLY", lv, 0.45)))
    h = math_("MULTIPLY", math_("MULTIPLY", math_("MULTIPLY", ridge, jointed), fade), amp)

    # Scales: two interleaved lattices of rounded, overlapping plates, each highest at its free rear edge.
    # About 30 along the side from the gill opening to the tail base (asai2011 counts 29-33 in the lateral
    # series) and SCALE_ROWS rows from belly line to back line. scale_amp says where they are (not the snout, round the eye or under the throat); they stop where
    # the tail fin's rays begin.
    s_, samp = attr("s"), attr("scale_amp")
    a_ = math_("MULTIPLY", s_, 1 / 0.026)
    b_ = attr("scale_v")

    def plates(da, db):
        x = math_("SUBTRACT", math_("FRACT", math_("ADD", a_, da)), 0.5)
        y = math_("SUBTRACT", math_("FRACT", math_("ADD", b_, db)), 0.5)
        rx = math_("DIVIDE", math_("SUBTRACT", x, 0.05), 0.72)
        ry = math_("DIVIDE", y, 0.60)
        r2 = math_("ADD", math_("MULTIPLY", rx, rx), math_("MULTIPLY", ry, ry))
        dome = math_("MAXIMUM", math_("SUBTRACT", 1.0, r2), 0.0)
        tilt = math_("ADD", 0.30, math_("MULTIPLY", step(x, -0.5, 0.5), 0.70))
        return math_("MULTIPLY", dome, tilt)

    plate = math_("MAXIMUM", plates(0.0, 0.0), plates(0.5, 0.5))
    where = math_("SUBTRACT", 1.0, step(s_, 0.985, 1.0))
    h = math_("ADD", h, math_("MULTIPLY", math_("MULTIPLY", math_("SUBTRACT", plate, 0.35), where), samp))
    nrm = N_.new("GeometryNodeInputNormal")
    sc = N_.new("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    g.links.new(nrm.outputs[0], sc.inputs[0])
    g.links.new(h, sc.inputs["Scale"])
    sp = N_.new("GeometryNodeSetPosition")
    gi, go = N_.new("NodeGroupInput"), N_.new("NodeGroupOutput")
    g.links.new(gi.outputs[0], sp.inputs["Geometry"])
    g.links.new(sc.outputs[0], sp.inputs["Offset"])
    g.links.new(sp.outputs[0], go.inputs[0])
    return g


def keep_left_half(ob, bone_names):
    """Make the mesh the fish's left half (y >= 0), ready for a Mirror modifier. Points on the centre
    plane are put exactly on it and share any one-sided weight equally between left and right; every
    left bone's group gets a right twin, which the mirror needs in order to swap them."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    tol = 1e-9
    centre = [v for v in bm.verts if abs(v.co.y) <= 1e-7]
    for v in centre:
        v.co.y = 0.0
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y < -tol], context="VERTS")
    bm.verts.ensure_lookup_table()
    on_centre = [v.index for v in bm.verts if v.co.y == 0.0]
    bm.to_mesh(me)
    bm.free()
    for name in bone_names:
        if name.endswith(("_L", "_R")) and name not in ob.vertex_groups:
            twin = name[:-1] + ("R" if name.endswith("L") else "L")
            if twin in ob.vertex_groups:
                ob.vertex_groups.new(name=name)
    for i in on_centre:
        for g in list(me.vertices[i].groups):
            name = ob.vertex_groups[g.group].name
            if name.endswith(("_L", "_R")):
                twin = ob.vertex_groups[name[:-1] + ("R" if name.endswith("L") else "L")]
                try:
                    other = twin.weight(i)
                except RuntimeError:
                    other = 0.0
                both = (g.weight + other) / 2
                ob.vertex_groups[name].add([i], both, "REPLACE")
                twin.add([i], both, "REPLACE")


# ---------------------------------------------------------------- the head

JAW_JOINT_S = 0.055      # the lower jaw's hinge lies below the front edge of the eye (yabumoto1984 fig. 1)


def jaw_bones(bone, prof, feat):
    SL = prof.SL
    top, bot = (float(v) for v in prof.curves(JAW_JOINT_S)[:2])
    joint = Vector((-JAW_JOINT_S * SL, 0, bot + 0.25 * (top - bot)))
    m0, k_ = mouth_curve(prof, 0.0), SL / 35.64
    bone("jaw", joint * MM, Vector((m0.x + MOUTH["jut"] * k_, 0, m0.z - 0.1 * k_)) * MM, "head", normal=(0, 0, 1))
    t45 = float(prof.curves(0.045)[0])
    bone("upper_jaw", Vector((-0.045 * SL, 0, t45 - 0.2)) * MM, Vector((m0.x, 0, m0.z + 0.1 * k_)) * MM, "head")
    b23, b07 = float(prof.curves(0.23)[1]), float(prof.curves(0.07)[1])
    bone("hyoid", Vector((-0.23 * SL, 0, b23 + 0.6)) * MM, Vector((-0.07 * SL, 0, b07 + 0.4)) * MM, "head")
    for side, th in (("L", 0.0), ("R", math.pi)):
        bone(f"gill_{side}", prof.point(0.165, th) * MM, prof.point(S_GILL - 0.01, th) * MM, "head")
        c, d = feat["eyes"][side]
        bone(f"eye_{side}", c * MM, (c + d * feat["eye_radius_mm"]) * MM, "head")


def head_weights(w, p, part, theta, ring, prof, feat):
    """Share a head point (p in mm) between the head and its moving parts: lower jaw, upper jaw,
    floor of the mouth and throat, gill covers. w holds its head-spine weights on the way in."""
    SL = prof.SL
    s_eff = -p.x / SL
    if s_eff > 0.30:
        return w
    sc = max(0.004, min(s_eff, 1.0))
    top, bot = (float(v) for v in prof.curves(sc)[:2])
    zm = mouth_line(prof, max(0.0, s_eff))
    special, rest = {}, 1.0
    elev = math.degrees(math.atan2(p.z - (top + bot) / 2, abs(p.y) + 1e-6))
    if part:
        # lips and the inside of the mouth go with the lip they were built on; further in, the floor of the
        # mouth moves exactly as the skin of the throat under it does (so the two never cross) and the roof
        # stays with the head
        lower = float(smoothstep(0.5 - 4.0 * math.sin(theta)))
        hfrac = lower * float(smoothstep((s_eff - 0.015) / 0.02))
        elev = -90.0 * lower + 90.0 * (1 - lower)
    else:
        lower = float(smoothstep((zm - p.z) / 0.4 + 0.5))
        hfrac = min(1.0, max(0.0, (zm - p.z) / max(zm - bot, 1e-6)))
    if s_eff < 0.12:
        # the lower jaw turns about its hinge (JAW_JOINT_S); nothing behind the hinge turns with it, or it
        # would swing up into the head. Its rear edge slopes: further back low down than at the mouth's corner.
        s0 = 0.010 + 0.015 * hfrac
        special["jaw"] = lower * (1 - float(smoothstep((s_eff - s0) / 0.030)))
        special["upper_jaw"] = (1 - lower) * (1 - float(smoothstep(s_eff / 0.03))) * 0.7
        rest -= special["jaw"] + special["upper_jaw"]
    wh = (float(smoothstep((-elev - 35) / 35)) * float(smoothstep((s_eff - 0.030) / 0.05))
          * (1 - float(smoothstep((s_eff - 0.15) / 0.09))) * 0.85) * rest
    special["hyoid"] = wh
    rest -= wh
    ig_ring = float(S[feat["gill_ring"]])
    if 0.165 < ring <= ig_ring + 1e-6 and part == 0:
        e2 = math.degrees(math.asin(max(-1.0, min(1.0, math.sin(theta)))))
        # the cover swings out about its upper edge: no swing above the top of the opening, less under the throat
        reach = (1 - float(smoothstep((e2 - 2) / 16))) if e2 > 0 else (1 - float(smoothstep((-e2 - 40) / 40)))
        wg = float(smoothstep((ring - 0.165) / (ig_ring - 0.165))) * reach * rest
        special["gill_L" if math.cos(theta) > 0 else "gill_R"] = wg
        rest -= wg
    out = {k: x * rest for k, x in w.items()}
    out.update(special)
    return out


def jaw_drivers(drive, sense):
    """The mouth, throat and gill covers; breathing pumps the mouth first and the gill covers a quarter beat later."""
    mouth = "BD*max(0,sin(2*pi*BH*frame/24))"
    gills = "BD*max(0,sin(2*pi*BH*frame/24-1.6))"
    drive("jaw", 0, f"{sense('jaw', 0, (0, 0, -1))}radians(32)*min(1,JO+E+0.10*{mouth})", ("JO", "E", "BD", "BH"))
    drive("upper_jaw", 0, f"{sense('upper_jaw', 0, (0, 0, 1))}radians(2.5)*min(1,E+0.5*JO)", ("JO", "E"))
    drive("hyoid", 0, f"{sense('hyoid', 0, (0, 0, -1))}radians(12)*min(1,TD+0.8*E+0.5*{mouth})", ("TD", "E", "BD", "BH"))
    drive("gill_L", 2, f"{sense('gill_L', 2, (0, 1, 0))}radians(14)*min(1,GL+0.7*E+0.5*{gills})", ("GL", "E", "BD", "BH"))
    drive("gill_R", 2, f"{sense('gill_R', 2, (0, -1, 0))}radians(14)*min(1,GR+0.7*E+0.5*{gills})", ("GR", "E", "BD", "BH"))
    drive("head", 0, f"{sense('head', 0, (0, 0, 1))}(radians(HL)+radians(5)*E)", ("HL", "E"))
    for side in "LR":
        drive(f"eye_{side}", 2, f"{sense(f'eye_{side}', 2, (1, 0, 0))}radians(EY{side})", (f"EY{side}",))
        drive(f"eye_{side}", 0, f"{sense(f'eye_{side}', 0, (0, 0, 1))}radians(EP{side})", (f"EP{side}",))


# ------------------------------------------------------------------- build

def refresh(coll, frame=None):
    for ob in coll.objects:
        ob.update_tag()
    sc = bpy.context.scene
    sc.frame_set(sc.frame_current if frame is None else frame)
    bpy.context.view_layer.update()


def frozen_report(coll):
    """Count bad edges and volume of every part as rendered (posed and smoothed)."""
    dg = bpy.context.evaluated_depsgraph_get()
    out, total = {}, 0.0
    for ob in coll.objects:
        if ob.type != "MESH":
            continue
        bm = bmesh.new()
        bm.from_mesh(ob.evaluated_get(dg).to_mesh())
        out[ob.name] = {"faces": len(bm.faces), "non_quads": sum(1 for f in bm.faces if len(f.verts) != 4),
                        "bad_edges": sum(1 for e in bm.edges if not e.is_manifold)}
        if "cornea" not in ob.name and "eye" not in ob.name:
            total += bm.calc_volume() / MM ** 3
        bm.free()
    out["body_volume_mm3"] = round(total, 1)
    return out


def build(sex="F", coll_name="medaka", prefix="medaka", sec=None, **params):
    """Build one fish. params override DEFAULTS (depth, width, belly_mm, eye, fin sizes ...)."""
    ns = bpy.app.driver_namespace
    sec = sec or ns.get("sec_raw") or V1["measure_sections"]()
    ns["sec_raw"] = sec
    fish = make_fish(sec, sex, params, coll_name, prefix)
    fish["rig"] = build_rig(fish)
    refresh(fish["coll"])
    fish["report"]["frozen"] = frozen_report(fish["coll"])
    return fish


# --------------------------------------------------------------- animation

FPS = 24


def animate(fish):
    """Twelve seconds of ordinary behaviour, as keys on the skeleton's controls and its position:
    hover and breathe, notice food and turn to it, cruise over, brake under it, two quick bites, settle.
    Rhythm rates stay fixed (their phase would jump otherwise); only the strengths are keyed."""
    rig = fish["rig"]
    sc = bpy.context.scene
    sc.render.fps, sc.frame_start, sc.frame_end = FPS, 1, 12 * FPS
    rig.animation_data.action = None
    for k, (val, *_ ) in CONTROLS.items():
        rig[k] = float(val)
    rig["swim_freq_hz"], rig["pec_beat_hz"], rig["breath_hz"] = 6.0, 5.0, 3.0
    fr = lambda sec: int(round(1 + sec * FPS))

    def keys(prop, *pairs, snap=False):
        for sec, val in pairs:
            rig[prop] = float(val)
            rig.keyframe_insert(f'["{prop}"]', frame=fr(sec))
        if snap:                                            # held, then a quick jump: eye movements
            for fc in rig.animation_data.action.fcurves if hasattr(rig.animation_data.action, "fcurves") else []:
                if fc.data_path == f'["{prop}"]':
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"

    # breathing all the time, deeper after the effort
    keys("breath_depth", (0, 0.45), (5.5, 0.45), (6.5, 0.25), (9.0, 0.3), (10.0, 0.8), (12, 0.5))
    # body wave: a faint idle ripple, a turn, the cruise, a glide, then idle again
    keys("swim_bend_deg", (0, 0.5), (3.0, 0.5), (3.6, 2.5), (5.3, 2.0), (5.8, 4.5), (7.6, 4.5), (8.3, 0.8), (9.6, 0.4), (10.2, 1.5), (11, 0.5), (12, 0.5))
    keys("turn_deg", (0, 0), (3.1, 0), (3.7, 38), (4.6, 24), (5.3, 0), (12, 0))
    # pectorals: sculling while hovering, pressed back in the cruise, flared to brake
    keys("pec_beat_deg", (0, 16), (3.2, 16), (3.8, 8), (5.6, 0), (7.8, 0), (8.6, 10), (9.6, 18), (12, 16))
    for side, turn_out in (("L", 48), ("R", 8)):             # the fin on the inside of the turn swings out
        keys(f"pec_sweep_{side}_deg", (0, 26), (3.1, 26), (3.7, turn_out), (4.8, 24), (5.7, -10), (7.6, -10), (8.2, 62), (9.0, 44), (10.0, 26), (12, 26))
        keys(f"pec_twist_{side}_deg", (0, 0), (7.6, 0), (8.2, 35), (9.2, 10), (10, 0), (12, 0))
    keys("pec_spread", (0, 0.5), (5.6, -0.4), (7.6, -0.4), (8.2, 1.0), (9.5, 0.6), (12, 0.5))
    keys("pec_curl_deg", (0, 0), (7.8, 0), (8.3, 18), (9.3, 0), (12, 0))
    # median fins: relaxed, tucked for the cruise, raised for braking and the bite
    keys("dorsal_fold", (0, 0.1), (5.4, 0.1), (6.0, 0.55), (7.6, 0.55), (8.3, -0.45), (10.0, -0.2), (12, 0.1))
    keys("anal_fold", (0, 0.0), (5.4, 0.0), (6.0, 0.45), (7.6, 0.45), (8.3, -0.4), (10.0, -0.1), (12, 0.0))
    keys("fin_wave_deg", (0, 7), (5.4, 7), (6.0, 14), (7.6, 14), (8.4, 6), (12, 7))
    keys("caudal_spread", (0, 0.1), (5.5, 0.1), (6.0, -0.3), (7.6, -0.3), (8.2, 0.9), (9.6, 0.4), (12, 0.1))
    keys("pelvic_spread_deg", (0, 5), (5.6, 5), (6.0, -15), (7.6, -15), (8.2, 35), (9.6, 10), (12, 5))
    # two quick bites at the surface: open in a frame or two, close a little slower
    keys("eat", (0, 0), (8.95, 0), (9.0, 1.0), (9.08, 0.9), (9.2, 0), (9.45, 0), (9.5, 0.85), (9.58, 0.75), (9.7, 0), (12, 0))
    keys("head_lift_deg", (0, 0), (8.2, 0), (8.9, 6), (9.7, 5), (10.4, 0), (12, 0))
    # eyes: small jumps while idle, both swing forward onto the food, then relax
    keys("eye_yaw_L_deg", (0, 0), (0.9, 0), (1.0, 10), (1.9, 10), (2.0, -6), (2.9, -6), (3.0, 20), (5.2, 20), (5.4, 14), (8.8, 18), (9.9, 18), (10.0, 0), (11.0, 0), (11.1, -8), (12, -8), snap=True)
    keys("eye_yaw_R_deg", (0, 0), (0.9, 0), (1.0, -8), (1.9, -8), (2.0, 5), (2.9, 5), (3.0, 4), (4.5, 12), (5.4, 14), (8.8, 18), (9.9, 18), (10.0, 0), (11.0, 0), (11.1, 6), (12, 6), snap=True)
    keys("eye_pitch_L_deg", (0, 0), (2.9, 0), (3.0, 12), (9.9, 14), (10.0, 0), (12, 0), snap=True)
    keys("eye_pitch_R_deg", (0, 0), (2.9, 0), (3.0, 12), (9.9, 14), (10.0, 0), (12, 0), snap=True)

    # where the fish is: a slow drift, a 40 degree turn to its left, a cruise of about two body lengths,
    # a rising glide to the food, then holding station
    rig.rotation_mode = "XYZ"
    yaw = math.radians(40)
    hx, hy = math.cos(yaw), math.sin(yaw)
    path = [(0, (0, 0, 0), 0, 0), (3.0, (3, 0, 0), 0, 0), (4.2, (6, 1.5, 0), yaw * 0.6, 0), (5.4, (10, 5, 0), yaw, 0),
            (7.6, (10 + 62 * hx, 5 + 62 * hy, 0), yaw, 0), (8.9, (10 + 80 * hx, 5 + 80 * hy, 5), yaw, -8),
            (9.7, (10 + 82 * hx, 5 + 82 * hy, 5.5), yaw, -7), (10.6, (10 + 83 * hx, 5 + 83 * hy, 4.5), yaw * 0.95, 0),
            (12, (10 + 85 * hx, 5 + 85 * hy, 4), yaw * 0.9, 0)]
    for sec, loc, yaw_, pitch in path:
        rig.location = Vector(loc) * MM
        rig.rotation_euler = (0, math.radians(pitch), yaw_)
        rig.keyframe_insert("location", frame=fr(sec))
        rig.keyframe_insert("rotation_euler", frame=fr(sec))
    sc.frame_set(1)
    refresh(fish["coll"])
    return sc.frame_end

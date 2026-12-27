"""The water surface of the synthetic tub: one height field, used three ways.

Pure numpy (no bpy), so the same numbers serve
  - the renderer, which sets the surface mesh's heights from `height` each frame,
  - the label writer, which finds where a point under water appears in the picture (`project`), bending the
    line of sight at this same surface, and
  - tests outside Blender.

The surface lies at z = 0 (metres, z up) with the camera above it looking down. Heights are a sum of a few long
plane waves (the tub never quite rests) and rings spreading from points where a fish has touched the surface.
"""
import math

import numpy as np

N_WATER = 1.333
G = 9.81
SIGMA_RHO = 7.3e-5          # surface tension / density, m^3 s^-2


def omega(k):
    """Angular frequency of a surface wave of wavenumber k (deep water, with surface tension)."""
    return np.sqrt(G * k + SIGMA_RHO * k ** 3)


def make_waves(rng, n=6, amp_mm=(0.003, 0.012), wavelength_mm=(18, 70)):
    """Plane waves: list of dicts. Amplitudes are set from the footage (real/wobble.py): fixed things on the
    floor wobble by 0.7-0.8 px RMS at 1920 px width, of which about 0.45 px is shared between neighbours (the rest is
    tracking and coding noise), alike over 40-80 px, half the power below 3 Hz. The first amplitudes here (0.02-0.10 mm)
    gave 5 px RMS by the same measure: ten times too much."""
    waves = []
    for _ in range(n):
        lam = rng.uniform(*wavelength_mm) * 1e-3
        k = 2 * math.pi / lam
        th = rng.uniform(0, 2 * math.pi)
        waves.append({"kx": k * math.cos(th), "ky": k * math.sin(th), "w": float(omega(k)),
                      "a": rng.uniform(*amp_mm) * 1e-3 * (lam / 0.05), "ph": rng.uniform(0, 2 * math.pi)})
    return waves


def make_ring(x, y, t0, amp_mm=0.25, wavelength_mm=14.0, life_s=1.6):
    """A ring spreading from (x, y) from time t0: a fish touching the surface."""
    k = 2 * math.pi / (wavelength_mm * 1e-3)
    w = float(omega(k))
    return {"x": x, "y": y, "t0": t0, "a": amp_mm * 1e-3, "k": k, "w": w,
            "c": 0.5 * w / k * (1 + 2 * SIGMA_RHO * k * k / (G + SIGMA_RHO * k * k)),     # group speed
            "life": life_s}


def height(spec, x, y, t, grad=False):
    """Surface height (m) at x, y (arrays, m) and time t (s). With grad, also dh/dx and dh/dy."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    h = np.zeros(np.broadcast(x, y).shape)
    hx, hy = np.zeros_like(h), np.zeros_like(h)
    for wv in spec.get("waves", ()):
        ph = wv["kx"] * x + wv["ky"] * y - wv["w"] * t + wv["ph"]
        h += wv["a"] * np.sin(ph)
        if grad:
            c = wv["a"] * np.cos(ph)
            hx += c * wv["kx"]
            hy += c * wv["ky"]
    for rg in spec.get("rings", ()):
        dt = t - rg["t0"]
        if dt <= 0 or dt > rg["life"]:
            continue
        dx, dy = x - rg["x"], y - rg["y"]
        r = np.sqrt(dx * dx + dy * dy) + 1e-6
        front = rg["c"] * dt + 0.004
        width = 0.006 + 0.5 * front
        env = rg["a"] * math.exp(-2.5 * dt / rg["life"]) * np.sqrt(0.004 / (r + 0.004)) * np.exp(-((r - front) / width) ** 2)
        ph = rg["k"] * r - rg["w"] * dt
        h += env * np.cos(ph)
        if grad:
            dr = env * (-rg["k"] * np.sin(ph) + np.cos(ph) * (-2 * (r - front) / width ** 2 - 0.5 / (r + 0.004)))
            hx += dr * dx / r
            hy += dr * dy / r
    return (h, hx, hy) if grad else h


def refract(d, n, eta):
    """Bend unit directions d (.., 3) at a surface with unit normals n facing the incoming side. eta = n1 / n2."""
    cosi = -np.sum(d * n, axis=-1, keepdims=True)
    k = 1 - eta ** 2 * (1 - cosi ** 2)
    return eta * d + (eta * cosi - np.sqrt(np.maximum(k, 0))) * n


def project(spec, cam, pts, t, iters=12):
    """Where points under water appear in the picture, seen through the surface.

    cam: dict with pos (3,), R (3x3: columns are the camera's right, up and backward axes in the world),
    f_px (focal length in pixels), cx, cy (principal point, pixels), all for the picture size in use.
    pts: (n, 3) world positions with z < surface. Returns (n, 2) pixel positions (x right, y down).

    For each point, the spot S on the surface is found where the sight line from the camera, bent by the
    surface's slope there, passes through the point: a fixed-point iteration that starts from the flat-surface
    answer. The picture position is that of S.
    """
    pts = np.atleast_2d(np.asarray(pts, float))
    c = np.asarray(cam["pos"], float)
    # flat-surface start: S on the line camera->point, moved toward the camera's foot as refraction requires
    s = c[:2] + (pts[:, :2] - c[:2]) * (c[2] / (c[2] - pts[:, 2] / N_WATER))[:, None]
    for _ in range(iters):
        h, hx, hy = height(spec, s[:, 0], s[:, 1], t, grad=True)
        S = np.concatenate([s, h[:, None]], axis=1)
        d = S - c
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        n = np.stack([-hx, -hy, np.ones_like(h)], axis=1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        r = refract(d, n, 1 / N_WATER)
        lam = (pts[:, 2] - S[:, 2]) / r[:, 2]
        miss = S[:, :2] + lam[:, None] * r[:, :2] - pts[:, :2]
        # moving S by ds moves the hit by about ds * (1 + depth/(n * height)): divide the miss by that
        gain = 1 + (S[:, 2] - pts[:, 2]) / (N_WATER * (c[2] - S[:, 2]))
        s = s - miss / gain[:, None]
    h = height(spec, s[:, 0], s[:, 1], t)
    S = np.concatenate([s, h[:, None]], axis=1)
    return project_air(cam, S)


def project_air(cam, pts):
    """Pinhole projection of world points with nothing in the way. (n, 3) -> (n, 2) pixels."""
    R = np.asarray(cam["R"], float)
    v = (np.atleast_2d(pts) - np.asarray(cam["pos"], float)) @ R          # camera axes: right, up, backward
    return np.stack([cam["cx"] + cam["f_px"] * v[:, 0] / -v[:, 2], cam["cy"] - cam["f_px"] * v[:, 1] / -v[:, 2]], axis=1)

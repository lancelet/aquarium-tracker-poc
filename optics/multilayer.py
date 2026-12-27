"""Reflection of light by a stack of guanine crystals and cytoplasm gaps: the mirror in a fish's silver.

The model is that of Jordan, Partridge & Roberts, "Disordered animal multilayer reflectors and the localization of
light", J. R. Soc. Interface 11:20140948 (2014) [jordan2014], with the two kinds of crystal of their 2012 paper:

    a stack is crystal, gap, crystal, ..., crystal (N crystals, N-1 gaps), lying in cytoplasm on both sides;
    every layer is clear, non-magnetic and without dispersion; cytoplasm has index 1.33;
    a crystal is one of
        "isotropic"  index 1.83 every way
        "type1"      1.83 across the plate, 1.46 through it (optic axis along the stack)          [eq. 3.1]
        "type2"      optic axis lying in the plate, at angle phi about the stack's axis           [eq. 3.2]
    thicknesses vary from layer to layer; many stacks are computed and their reflectivities averaged, which is
        what a measurement over many crystals sees.

Light is followed by transfer matrices (Berreman's 4x4 form; for crystals that do not mix the two polarisations
it falls into two 2x2 halves, which are used when they can be). Lengths are in nanometres, angles in degrees and
measured in the cytoplasm outside the stack.

Plain numpy; nothing here knows about Blender.
"""

import math

import numpy as np

N_O = 1.83      # guanine, ordinary index (and the index of the isotropic model)
N_E = 1.46      # guanine, extraordinary index
N_C = 1.33      # cytoplasm, and the medium outside the stack

ISOTROPIC, TYPE1, TYPE2 = 0, 1, 2
_KIND = {"isotropic": ISOTROPIC, "type1": TYPE1, "type2": TYPE2}


# ---- thicknesses ---------------------------------------------------------------------------------------------

def quarter_wave(peak=550.0, n_hi=N_O, n_lo=N_C):
    """Mean crystal and gap thickness of a stack tuned to reflect `peak` (nm) [eq. 4.1]."""
    return peak / (4 * n_hi), peak / (4 * n_lo)


def scattered(rng, mean, rsd, shape, law="uniform"):
    """Thicknesses about `mean` with relative standard deviation `rsd`: spread evenly [eq. 4.2], or by the
    normal law (as most of table 1 is reported), drawn again where a thickness would be under a nanometre."""
    if law == "normal":
        t = rng.normal(mean, mean * rsd, shape)
        while (bad := t < 1.0).any():
            t[bad] = rng.normal(mean, mean * rsd, int(bad.sum()))
        return t
    half = math.sqrt(3.0) * rsd
    assert half < 1.0, "a spread this wide would give layers of negative thickness"
    return mean * (1.0 + rng.uniform(-half, half, shape))


def stacks(rng, count, crystals, crystal_mean, gap_mean, crystal_rsd, gap_rsd=None):
    """`count` random stacks of `crystals` crystals: (crystal thicknesses [count, N], gap thicknesses [count, N-1])."""
    gap_rsd = crystal_rsd if gap_rsd is None else gap_rsd
    return scattered(rng, crystal_mean, crystal_rsd, (count, crystals)), scattered(rng, gap_mean, gap_rsd, (count, crystals - 1))


def mixture(rng, shape, type1_share):
    """Which crystals are type 1 and which type 2, and the type 2 crystals' angles [jordan2014 section 5.1]."""
    kinds = np.where(rng.uniform(size=shape) < type1_share, TYPE1, TYPE2)
    return kinds, rng.uniform(0.0, math.pi, shape)


HERRING = dict(crystal_mean=83.0, gap_mean=165.0, crystal_rsd=16.0 / 83.0, gap_rsd=78.0 / 165.0)   # Clupea harengus [table 1]

# Reflectors measured in fish [jordan2014 table 1]: crystals, (mean, s.d.) of crystal and of gap in nm, the law
# the thicknesses follow, and the share of type 1 crystals (the rest type 2). Only the herring's mixture is known
# [jordan2012]; the others are taken as type 1 throughout, "the most commonly reported type".
REFLECTORS = {
    "herring":    dict(crystals=37,  crystal=(83.0, 16.0),  gap=(165.0, 78.0), law="uniform", type1_share=0.75),   # stratum argenteum, silver
    "ribbonfish": dict(crystals=100, crystal=(110.0, 32.0), gap=(160.0, 44.0), law="uniform", type1_share=1.0),    # skin, silver
    "carp":       dict(crystals=30,  crystal=(19.0, 6.0),   gap=(231.0, 94.0), law="normal",  type1_share=1.0),    # iridophore, thin crystals
    "whiptail":   dict(crystals=10,  crystal=(52.0, 4.0),   gap=(84.0, 12.0),  law="normal",  type1_share=1.0),    # iridophore, blue
}


def reflector(rng, name, wavelengths, angles, stacks_=300, crystals=None, **changes):
    """Mean reflectivity of a reflector of REFLECTORS (or a dict like its entries), with `changes` to its entries.
    Returns (Rs, Rp), each [angles, wavelengths], for light arriving through water or cytoplasm."""
    spec = dict(REFLECTORS[name] if isinstance(name, str) else name, **changes)
    n = crystals or spec["crystals"]
    (tg, sg), (tc, sc) = spec["crystal"], spec["gap"]
    rs, rp = (np.empty((len(angles), len(wavelengths))) for _ in "sp")
    # the same stacks at every angle, so that what changes from one angle to the next is the angle alone
    dg = scattered(rng, tg, sg / tg, (stacks_, n), spec["law"])
    dc = scattered(rng, tc, sc / tc, (stacks_, n - 1), spec["law"])
    mix = mixture(rng, dg.shape, spec["type1_share"])
    for i, angle in enumerate(angles):
        if spec["type1_share"] >= 1.0:
            got = response(dg, dc, wavelengths, angle, "type1")
        else:
            got = response(dg, dc, wavelengths, angle, "mixed", *mix)
        rs[i], rp[i] = got["Rs"][-1].mean(axis=0), got["Rp"][-1].mean(axis=0)
    return rs, rp


# ---- the two polarisations apart -----------------------------------------------------------------------------

def _halves(kx, in_plane, through):
    """For a layer whose index is `in_plane` across the stack and `through` along it: the pair (a, b) of each
    polarisation's 2x2 equation  d/dz (E, H) = i k0 [[0, a], [b, 0]] (E, H)."""
    return {"s": (1.0, in_plane ** 2 - kx ** 2), "p": (1.0 - kx ** 2 / through ** 2, in_plane ** 2)}


def _apart(dg, dc, k0, kx, crystal, n_c, n_o, n_e):
    gap = _halves(kx, n_c, n_c)
    cry = _halves(kx, n_o, n_o if crystal == ISOTROPIC else n_e)
    count, n = dg.shape
    out = {}
    for pol in "sp":
        admit = math.sqrt(gap[pol][0] * gap[pol][1]) / gap[pol][0]         # H / E of a wave going forward outside
        q11 = np.ones((count, k0.size), complex)
        q12 = np.zeros_like(q11)
        q21 = np.zeros_like(q11)
        q22 = np.ones_like(q11)
        refl = np.empty((n, count, k0.size))
        trans = np.empty_like(refl)
        for j in range(2 * n - 1):
            (a, b), d = (cry[pol], dg[:, j // 2]) if j % 2 == 0 else (gap[pol], dc[:, j // 2])
            q = math.sqrt(a * b)
            phase = k0[None, :] * d[:, None] * q
            c, s = np.cos(phase), np.sin(phase)
            up, down = -1j * a / q * s, -1j * b / q * s                     # the layer's matrix taken backwards
            q11, q12 = q11 * c + q12 * down, q11 * up + q12 * c
            q21, q22 = q21 * c + q22 * down, q21 * up + q22 * c
            if j % 2 == 0:
                # the field at the front that leaves one unit of light going forward at the back
                e, h = q11 + q12 * admit, q21 + q22 * admit
                forward, backward = (e + h / admit) / 2, (e - h / admit) / 2
                refl[j // 2] = np.abs(backward / forward) ** 2
                trans[j // 2] = 1.0 / np.abs(forward) ** 2
        out["R" + pol], out["T" + pol] = refl, trans
    return out


# ---- the two polarisations together --------------------------------------------------------------------------

def _together(dg, dc, k0, kx, kinds, phis, n_c, n_o, n_e):
    """Field vector (Ex, Hy, Ey, -Hx); the plane of incidence is x-z, the stack is along z."""
    count, n = dg.shape
    cos_t = math.sqrt(1.0 - (kx / n_c) ** 2)
    qs = n_c * cos_t
    split = np.array([[0, 0, 0.5, 0.5 / qs], [0.5 / cos_t, 0.5 / n_c, 0, 0],               # rows: s+, p+, s-, p-
                      [0, 0, 0.5, -0.5 / qs], [0.5 / cos_t, -0.5 / n_c, 0, 0]], complex)
    gap = _halves(kx, n_c, n_c)

    def plain(blocks, d):
        """A layer that keeps the polarisations apart, backwards: p in rows 0-1, s in rows 2-3."""
        m = np.zeros((count, k0.size, 4, 4), complex)
        for at, pol in ((0, "p"), (2, "s")):
            a, b = blocks[pol]
            q = math.sqrt(a * b)
            phase = k0[None, :] * d[:, None] * q
            c, s = np.cos(phase), np.sin(phase)
            m[..., at, at] = m[..., at + 1, at + 1] = c
            m[..., at, at + 1] = -1j * a / q * s
            m[..., at + 1, at] = -1j * b / q * s
        return m

    waves = np.linalg.inv(split)                                            # columns: s+, p+, s-, p-
    forward = np.exp(1j * k0[None, :] * qs)                                 # phase of a wave crossing unit length of gap
    eye = np.eye(2, dtype=complex)
    names = ("Rss", "Rsp", "Rps", "Rpp", "Tss", "Tsp", "Tps", "Tpp")
    out = {k: np.empty((n, count, k0.size)) for k in names}
    # Reflection and transmission of the stack so far, from the front (R, T) and from the back (Rb, Tb), as 2x2
    # matrices over (s, p). Multiplying 4x4 layer matrices straight through a long stack loses the polarisation
    # that dies away slowly beside the one that dies away fast; joining layers this way does not.
    R = T = Rb = Tb = None
    for i in range(n):
        d, kind = dg[:, i], kinds[:, i]
        layer = plain(_halves(kx, n_o, n_e), d)                                             # as if all were type 1
        iso, two = kind == ISOTROPIC, kind == TYPE2
        if iso.any():
            layer[iso] = plain(_halves(kx, n_o, n_o), d)[iso]
        if two.any():
            # optic axis in the plate at angle phi: the in-plane indices differ and the polarisations mix
            phi, dn = phis[two, i], n_e ** 2 - n_o ** 2
            e11, e22, e12 = n_o ** 2 + dn * np.cos(phi) ** 2, n_o ** 2 + dn * np.sin(phi) ** 2, dn * np.sin(phi) * np.cos(phi)
            delta = np.zeros((phi.size, 4, 4))
            delta[:, 0, 1] = 1.0 - kx ** 2 / n_o ** 2
            delta[:, 1, 0], delta[:, 1, 2] = e11, e12
            delta[:, 2, 3] = 1.0
            delta[:, 3, 0], delta[:, 3, 2] = e12, e22 - kx ** 2
            w, v = np.linalg.eig(delta)
            turn = np.exp(-1j * k0[None, :, None] * d[two][:, None, None] * w[:, None, :])
            layer[two] = (v[:, None, :, :] * turn[:, :, None, :]) @ np.linalg.inv(v)[:, None, :, :]
        m = split @ layer @ waves                                           # waves in front from waves behind
        A, B, C, D = m[..., :2, :2], m[..., :2, 2:], m[..., 2:, :2], m[..., 2:, 2:]
        t = np.linalg.inv(A)
        r, rb, tb = C @ t, -t @ B, D - C @ t @ B
        if R is None:
            R, T, Rb, Tb = r, t, rb, tb
        else:
            p = forward ** dc[:, i - 1][:, None]
            g = (p * p)[..., None, None]
            p = p[..., None, None]
            there = np.linalg.inv(eye - g * (Rb @ r)) @ T                   # going forward in the gap, per unit sent in
            back = np.linalg.inv(eye - g * (r @ Rb)) @ (p * tb)             # going backward in the gap, per unit sent from behind
            R, T, Rb, Tb = R + Tb @ (g * r) @ there, (p * t) @ there, rb + (p * t) @ Rb @ back, Tb @ back
        for name, mat, (o, i_) in (("Rss", R, (0, 0)), ("Rsp", R, (1, 0)), ("Rps", R, (0, 1)), ("Rpp", R, (1, 1)),
                                   ("Tss", T, (0, 0)), ("Tsp", T, (1, 0)), ("Tps", T, (0, 1)), ("Tpp", T, (1, 1))):
            out[name][i] = np.abs(mat[..., o, i_]) ** 2
    out["Rs"], out["Rp"] = out["Rss"] + out["Rsp"], out["Rpp"] + out["Rps"]
    out["Ts"], out["Tp"] = out["Tss"] + out["Tsp"], out["Tpp"] + out["Tps"]
    return out


# ---- what is asked of it -------------------------------------------------------------------------------------

def response(dg, dc, wavelengths, angle=0.0, crystal="isotropic", kinds=None, phis=None, n_c=N_C, n_o=N_O, n_e=N_E, together=None):
    """Reflectivity and transmissivity of each stack as it is built up one crystal at a time.

    dg, dc       crystal and gap thicknesses, [stacks, N] and [stacks, N-1] (nm)
    wavelengths  in vacuum (nm)
    angle        of incidence in the cytoplasm (degrees)
    crystal      "isotropic", "type1" or "mixed"; for "mixed" give `kinds` and `phis`, both [stacks, N] (see mixture)

    Returns arrays [N, stacks, wavelengths]: entry n-1 is the stack cut off after its n-th crystal.
        Rs, Rp   share of s- and of p-polarised light reflected (into either polarisation)
        Ts, Tp   share transmitted
    """
    dg, dc = np.atleast_2d(np.asarray(dg, float)), np.atleast_2d(np.asarray(dc, float))
    if dc.shape != (dg.shape[0], dg.shape[1] - 1):
        dc = dc.reshape(dg.shape[0], dg.shape[1] - 1)
    k0 = 2 * math.pi / np.atleast_1d(np.asarray(wavelengths, float))
    kx = n_c * math.sin(math.radians(angle))
    if crystal == "mixed":
        return _together(dg, dc, k0, kx, np.asarray(kinds), np.asarray(phis), n_c, n_o, n_e)
    if together:
        return _together(dg, dc, k0, kx, np.full(dg.shape, _KIND[crystal]), np.zeros(dg.shape), n_c, n_o, n_e)
    return _apart(dg, dc, k0, kx, _KIND[crystal], n_c, n_o, n_e)


def lengths(crystals, crystal_mean, gap_mean):
    """Mean length (nm) of a stack after 1..crystals crystals."""
    n = np.arange(1, crystals + 1)
    return n * crystal_mean + (n - 1) * gap_mean


def localisation_length(log_trans, length, over=None):
    """The length over which light dies away inside the stack [eq. 3.3]: transmission falls as exp(-2 L / l).

    log_trans  mean over stacks of ln T, [N, ...] for stacks of the `length`s given (nm)
    over       (lo, hi): fit only where lo <= length <= hi
    Returns l in nm, [...]; infinite where transmission does not fall.
    """
    length = np.asarray(length, float)
    keep = np.ones(length.size, bool) if over is None else (length >= over[0]) & (length <= over[1])
    x = length[keep] - length[keep].mean()
    y = log_trans[keep]
    slope = np.tensordot(x, y - y.mean(axis=0), axes=(0, 0)) / (x ** 2).sum()
    with np.errstate(divide="ignore"):
        return np.where(slope < 0, -2.0 / slope, np.inf)


def brewster(crystal="isotropic", n_c=N_C, n_o=N_O, n_e=N_E):
    """Angle (degrees, in the cytoplasm) at which p-polarised light passes a crystal face unreflected [eqs. 5.1, 5.2]."""
    if crystal == "isotropic":
        return math.degrees(math.atan(n_o / n_c))
    return math.degrees(math.atan(n_e / n_c * math.sqrt((n_c ** 2 - n_o ** 2) / (n_c ** 2 - n_e ** 2))))

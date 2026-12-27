"""Shared Mitsuba 3 code for the differentiable-rendering feasibility test: variant set-up, the exported fish as
Mitsuba meshes, the scene both renderers build, and a small port of the skin shader as a Python BSDF.

Not run by itself; the other scripts in this folder import it:

    import fishmi                       # picks the variant, see below
    mi, dr = fishmi.mi, fishmi.dr
    scene = fishmi.build(spec)          # spec: the dict of data/diffrender/agree/scene_*.json (see agree_spec.py)

Variant: $FISH_VARIANT, default llvm_ad_rgb (CPU). It needs a libLLVM.dylib, which the pip wheel does not carry:
$DRJIT_LIBLLVM_PATH, or one found in /nix/store. metal_ad_rgb (Apple GPU) renders this scene correctly with the
"path" integrator and about four times faster, but with the "prb" integrator and the Python BSDF below it gave
wrong, unrepeatable pictures here (Mitsuba 3.10.0, Dr.Jit 1.6.0): do not optimise with it.

LIGHT. spec["light"]["type"] is "lamp" (a square area light: the agreement test) or "lobe": a soft light from one
direction, radiance = irradiance * k / (2 pi (1 - exp(-2k))) * exp(k (cos(angle from its direction) - 1)), with
k = 1 / sigma^2, over an even ambient level. The lobe is written into an environment map (lobe_data), whose texels
are a differentiable function of direction, irradiance, sigma and ambient: that is how light direction is fitted
(moving an area light gives no gradient with the prb integrator). Azimuth is from +Y (the camera's side) toward
+X (the head), elevation from the horizontal, both in degrees.

THE PORT (class FishSkin, and the same arithmetic as Cycles nodes in cycles_scene.py). A deliberately small part
of simulated-medaka/fish/shade_gummy.py's skin_material, with its noise replaced by the noise's mean:
    colour  = flesh, browner on the back where black cells lie deep, paler underneath, then mixed toward BLACK by
              `black` = clamp(melanin * field(s, theta)); field is shade_gummy's: thick on the back, a ridge stripe,
              the crown of the head
    silver  = coverage: (gill cover, cheek and throat regions of shade_gummy) * silver_cover + silver_flank on the
              rest of the body (the second is not in shade_gummy: it is there to have something to fit), less where
              black cells lie
    surface = (1 - silver) * Lambert(colour) + silver * iridophore(Spacing, Layers, Disorder, Tilt Spread,
              Backing=colour)
    iridophore = simulated-medaka/fish/iridophore.py's node group: R from the baked table by the angle between view and normal,
              then a GGX lobe of colour R and alpha tan(Tilt Spread), plus Lambert of (1-R)^2 B / (1 - R B)
    fins    = an opaque matte sheet of `fin_colour`
    maps    = two optional pictures over the body, MAP_W x MAP_H texels across (s from 0 to 1.21, theta from -pi/2
              to pi/2), bilinear: `tint_map` (stored as its logarithm; the matte colour is multiplied by it) and
              `silver_map` (added to the silver coverage before clamping). Zero, they change nothing. They stand
              for the per-place pigment and silver maps a real fit needs; Cycles reads the same pictures as image
              textures addressed by the s and theta attributes.
Left out: the flesh's subsurface light, the frosted window on the organs, the wet highlight, every noise (pigment
dots, flakes, mottle), each flake's own tilt, fin transparency and rays, the shadow-ray trick, Filter and Transmit.
"""

import glob
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.environ.get("AQUARIUM_DATA_DIR", os.path.join(ROOT, "data")), "diffrender")
MESH = os.path.join(DATA, "mesh")
TABLE = os.path.join(os.path.dirname(DATA), "assets", "iridophore", "family_c25_m0.75.npz")

if "DRJIT_LIBLLVM_PATH" not in os.environ:
    found = sorted(glob.glob("/nix/store/*-llvm-*-lib/lib/libLLVM.dylib"))
    if found:
        os.environ["DRJIT_LIBLLVM_PATH"] = found[0]
VARIANT = os.environ.get("FISH_VARIANT", "llvm_ad_rgb" if "DRJIT_LIBLLVM_PATH" in os.environ else "metal_ad_rgb")

import drjit as dr  # noqa: E402
import mitsuba as mi  # noqa: E402

mi.set_variant(VARIANT)

BLACK = (0.012, 0.010, 0.009)
PALE = (0.82, 0.77, 0.72)
BROWN = (0.60, 0.56, 0.36)

# The shader's parameters and what the tests start from
DEFAULTS = dict(flesh=(0.80, 0.56, 0.24), melanin=1.0, silver_cover=1.0, silver_flank=0.25,
                spacing=190.0, layers=40.0, disorder=0.45, tilt=13.0, fin_colour=(0.70, 0.60, 0.30))


def smooth(x, lo, hi):
    """Blender's Map Range, smoothstep: 0 at lo, 1 at hi; lo may be above hi (as Nodes.step of shade_medaka.py)."""
    if lo > hi:
        return 1.0 - smooth(x, hi, lo)
    t = dr.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def band(x, lo, hi, soft):
    return smooth(x, lo - soft, lo + soft) * smooth(x, hi + soft, hi - soft)


def lerp(a, b, f):
    return a + (b - a) * f


MAP_W, MAP_H, S_MAX = 48, 16, 1.21


def map_weights(s, theta):
    """The four texels of a map round (s, theta) and their shares, with texel centres where Blender has them."""
    x = dr.clip(s * (MAP_W / S_MAX) - 0.5, 0.0, MAP_W - 1.0)
    y = dr.clip((theta / math.pi + 0.5) * MAP_H - 0.5, 0.0, MAP_H - 1.0)
    x0, y0 = dr.minimum(dr.floor(x), MAP_W - 2.0), dr.minimum(dr.floor(y), MAP_H - 2.0)
    fx, fy = x - x0, y - y0
    i = mi.UInt32(y0) * MAP_W + mi.UInt32(x0)
    return ((i, (1 - fx) * (1 - fy)), (i + 1, fx * (1 - fy)), (i + MAP_W, (1 - fx) * fy), (i + MAP_W + 1, fx * fy))


class Table:
    """The baked reflectance of a family of reflectors (optics/bake_family.py), read as iridophore.py's nodes read
    it: linear between entries in disorder, spacing, layers and angle."""

    def __init__(self, path=TABLE, light="D65"):
        with np.load(path) as f:
            rgb = f["rgb"][list(f["lights"]).index(light)]                 # [disorder, spacing, layers, angle, 3]
            self.disorder, self.spacing, self.angles = f["disorder"], f["spacing"], f["angles"]
        self.np = np.maximum(rgb, 0.0).astype(np.float32)
        self.nd, self.ns, self.nl, self.na, _ = rgb.shape
        self.flat = mi.Float(self.np.ravel())

    def _place(self, value, first, step, n):
        f = dr.clip((value - first) / step, 0.0, n - 1.0)
        lo = dr.floor(dr.minimum(f, n - 1.001))
        return mi.UInt32(lo), f - lo

    def __call__(self, cos_view, spacing, layers, disorder):
        """Colour reflected, for the cosine of the angle between view and normal."""
        cos_view = dr.clip(dr.abs(cos_view), 0.0, 1.0)
        a = dr.clip(dr.acos(cos_view) * (180.0 / math.pi) / float(self.angles[1] - self.angles[0]), 0.0, self.na - 1.0)
        a0 = mi.UInt32(dr.minimum(dr.floor(a), self.na - 2.0))
        fa = a - a0
        row = dr.clip(layers, 1.0, float(self.nl)) - 1.0
        l0 = mi.UInt32(dr.minimum(dr.floor(row), self.nl - 2.0))
        fl = row - l0
        s0, fs = self._place(spacing, float(self.spacing[0]), float(self.spacing[1] - self.spacing[0]), self.ns)
        d0, fd = self._place(disorder, float(self.disorder[0]), float(self.disorder[1] - self.disorder[0]), self.nd)
        out = mi.Color3f(0.0)
        for dd, wd in ((0, 1.0 - fd), (1, fd)):
            for ds, ws in ((0, 1.0 - fs), (1, fs)):
                for dl, wl in ((0, 1.0 - fl), (1, fl)):
                    for da, wa in ((0, 1.0 - fa), (1, fa)):
                        i = (((d0 + dd) * self.ns + (s0 + ds)) * self.nl + (l0 + dl)) * self.na + (a0 + da)
                        out += dr.gather(mi.Color3f, self.flat, i) * (wd * ws * wl * wa)
        return out


def ggx_d(cos_h, alpha):
    a2 = alpha * alpha
    t = (a2 - 1.0) * cos_h * cos_h + 1.0
    return a2 / (math.pi * t * t)


def ggx_lambda(cos_t, alpha):
    c2 = dr.maximum(cos_t * cos_t, 1e-8)
    return 0.5 * (dr.sqrt(1.0 + alpha * alpha * (1.0 - c2) / c2) - 1.0)


class FishSkin(mi.BSDF):
    """The port described at the top of this file. Its parameters are Dr.Jit variables, exposed to mi.traverse."""

    def __init__(self, props):
        mi.BSDF.__init__(self, props)
        get = lambda k: props.get(k, DEFAULTS[k])
        self.flesh = mi.Color3f(get("flesh"))
        self.fin_colour = mi.Color3f(get("fin_colour"))
        self.melanin = mi.Float(get("melanin"))
        self.silver_cover = mi.Float(get("silver_cover"))
        self.silver_flank = mi.Float(get("silver_flank"))
        self.spacing = mi.Float(get("spacing"))
        self.layers = mi.Float(get("layers"))
        self.disorder = mi.Float(get("disorder"))
        self.tilt = mi.Float(get("tilt"))
        self.tint_map = mi.TensorXf(dr.zeros(mi.Float, MAP_H * MAP_W * 3), (MAP_H, MAP_W, 3))      # log of the tint
        self.silver_map = mi.TensorXf(dr.zeros(mi.Float, MAP_H * MAP_W), (MAP_H, MAP_W, 1))
        self.table = Table()
        self.m_components = [mi.BSDFFlags.DiffuseReflection | mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide,
                             mi.BSDFFlags.GlossyReflection | mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide]
        self.m_flags = self.m_components[0] | self.m_components[1]

    NAMES = ("flesh", "fin_colour", "melanin", "silver_cover", "silver_flank", "spacing", "layers", "disorder", "tilt",
             "tint_map", "silver_map")

    def traverse(self, cb):
        for k in self.NAMES:
            cb.put(k, getattr(self, k), mi.ParamFlags.Differentiable)

    def parameters_changed(self, keys):
        pass

    def layers_at(self, si, active):
        """(colour of the matte ground, share of silver) at the points si."""
        sh = si.shape
        s = sh.eval_attribute_1("vertex_s", si, active)
        theta = sh.eval_attribute_1("vertex_theta", si, active)
        fin = sh.eval_attribute_1("vertex_fin", si, active)
        level = sh.eval_attribute_1("vertex_fin_level", si, active)
        mel1 = dr.minimum(self.melanin, 1.0)
        back = smooth(theta, -0.15, 0.95)
        ridge = smooth(theta, 1.05, 1.42) * smooth(s, 0.16, 0.30)
        crown = smooth(s, 0.40, 0.12) * smooth(theta, 0.22, 0.62)
        field = back * 0.33 + (1.0 - back) * 0.07 + ridge * 0.85 + crown
        black = dr.clip(field * self.melanin, 0.0, 1.0)
        base = lerp(self.flesh, self.flesh * mi.Color3f(BROWN), smooth(theta, -0.05, 0.55) * mel1)
        base = lerp(base, 0.5 * (self.flesh + mi.Color3f(PALE)), smooth(theta, -0.55, -1.30) * 0.40)
        colour = lerp(base, mi.Color3f(BLACK), black)
        at = map_weights(s, theta)
        tint, more = mi.Color3f(0.0), mi.Float(0.0)
        for i, w in at:
            tint += dr.exp(dr.gather(mi.Color3f, self.tint_map.array, i)) * w
            more += dr.gather(mi.Float, self.silver_map.array, i) * w
        colour = dr.minimum(colour * tint, 0.98)
        cover = band(s, 0.165, 0.245, 0.040) * band(theta, -0.85, 0.25, 0.28) * 0.85
        throat = band(s, 0.05, 0.25, 0.03) * smooth(theta, -0.15, -0.75) * 0.675
        cheek = band(s, 0.035, 0.18, 0.03) * band(theta, -0.80, 0.22, 0.18) * 0.55
        silver = dr.maximum(dr.maximum(cover, throat), cheek) * self.silver_cover + self.silver_flank + more
        silver = dr.clip(silver, 0.0, 1.0) * (1.0 - 0.85 * black)
        on_fin = smooth(fin, 0.5, 0.6) * smooth(level, 0.02, 0.22)
        return lerp(colour, self.fin_colour, on_fin), silver * (1.0 - on_fin)

    def _terms(self, si, wi, active):
        colour, silver = self.layers_at(si, active)
        r = self.table(wi.z, self.spacing, self.layers, self.disorder)
        through = 1.0 - r
        returned = through * through * colour / (1.0 - r * colour)
        matte = lerp(colour, returned, silver)                      # Lambert albedo: skin, and the reflector's backing
        alpha = dr.maximum(dr.tan(dr.clip(self.tilt, 0.0, 80.0) * (math.pi / 180.0)), 1e-4)
        return matte, silver * r, alpha, silver

    def _spec(self, wi, wo, alpha):
        """GGX with the height-correlated Smith term, as Cycles has it; times the cosine of wo."""
        h = dr.normalize(wi + wo)
        d = ggx_d(h.z, alpha)
        g = 1.0 / (1.0 + ggx_lambda(wi.z, alpha) + ggx_lambda(wo.z, alpha))
        return d * g / (4.0 * dr.maximum(wi.z, 1e-6))

    def _pdfs(self, wi, wo, alpha, silver):
        p_spec = dr.select(silver > 0.0, 0.5, 0.0)
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, dr.detach(alpha), True)
        h = dr.normalize(wi + wo)
        pdf_s = dist.pdf(wi, h) / dr.maximum(4.0 * dr.dot(wo, h), 1e-8)
        pdf_d = mi.warp.square_to_cosine_hemisphere_pdf(wo)
        return p_spec, dr.detach(p_spec * pdf_s + (1.0 - p_spec) * pdf_d)

    @staticmethod
    def _up(si):
        """Both sides are the same skin: work on the side the viewer is on."""
        flip = si.wi.z < 0.0
        return flip, mi.Vector3f(si.wi.x, si.wi.y, dr.abs(si.wi.z))

    def eval(self, ctx, si, wo, active):
        flip, wi = self._up(si)
        wo = mi.Vector3f(wo.x, wo.y, dr.select(flip, -wo.z, wo.z))
        ok = active & (wo.z > 0.0) & (wi.z > 0.0)
        matte, mirror, alpha, _ = self._terms(si, wi, ok)
        value = matte * (wo.z / math.pi) + mirror * self._spec(wi, wo, alpha)
        return dr.select(ok, value, 0.0)

    def pdf(self, ctx, si, wo, active):
        flip, wi = self._up(si)
        wo = mi.Vector3f(wo.x, wo.y, dr.select(flip, -wo.z, wo.z))
        ok = active & (wo.z > 0.0) & (wi.z > 0.0)
        _, _, alpha, silver = self._terms(si, wi, ok)
        return dr.select(ok, self._pdfs(wi, wo, alpha, dr.detach(silver))[1], 0.0)

    def sample(self, ctx, si, sample1, sample2, active):
        flip, wi = self._up(si)
        matte, mirror, alpha, silver = self._terms(si, wi, active)
        p_spec = dr.select(dr.detach(silver) > 0.0, 0.5, 0.0)
        pick = sample1 < p_spec
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, dr.detach(alpha), True)
        m, _ = dist.sample(wi, sample2)
        wo = dr.select(pick, mi.reflect(wi, m), mi.warp.square_to_cosine_hemisphere(sample2))
        ok = active & (wo.z > 0.0) & (wi.z > 0.0)
        _, pdf = self._pdfs(wi, wo, alpha, dr.detach(silver))
        ok &= pdf > 0.0
        value = matte * (wo.z / math.pi) + mirror * self._spec(wi, wo, alpha)
        bs = mi.BSDFSample3f()
        bs.wo = mi.Vector3f(wo.x, wo.y, dr.select(flip, -wo.z, wo.z))
        bs.pdf = pdf
        bs.eta = 1.0
        bs.sampled_type = dr.select(pick, mi.UInt32(+mi.BSDFFlags.GlossyReflection), mi.UInt32(+mi.BSDFFlags.DiffuseReflection))
        bs.sampled_component = dr.select(pick, mi.UInt32(1), mi.UInt32(0))
        return bs, dr.select(ok, value / pdf, 0.0)

    def eval_pdf(self, ctx, si, wo, active):
        return self.eval(ctx, si, wo, active), self.pdf(ctx, si, wo, active)

    def to_string(self):
        return "FishSkin[]"


mi.register_bsdf("fishskin", lambda props: FishSkin(props))


def load_mesh(stem, bsdf, attributes=("s", "theta", "fin", "fin_level")):
    """One exported mesh as a Mitsuba shape with its vertex normals and, where it has them, point attributes."""
    with np.load(os.path.join(MESH, stem + ".npz")) as f:
        d = {k: f[k] for k in f.files}
    uv = d["uv"] if "uv" in d else np.zeros((0, 2), np.float32)
    mesh = mi.Mesh(stem, faces=mi.TensorXu(d["F"]), positions=mi.TensorXf(d["V"]), normals=mi.TensorXf(d["N"]),
                   texcoords=mi.TensorXf(uv))
    mesh.set_bsdf(bsdf)
    for a in attributes:
        if a in d:
            mesh.add_attribute("vertex_" + a, mi.TensorXf(d[a].astype(np.float32)[:, None]))
    return mesh


def stems():
    return list(json.load(open(os.path.join(MESH, "export.json")))["meshes"])


def diffuse(colour):
    return mi.load_dict({"type": "twosided", "material": {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(colour)}}})


def light_frame(spec):
    """Centre of the lamp and the transform that puts a unit square there, its normal toward the target."""
    lt = spec["light"]
    target = np.array(spec["camera"]["target"])
    d = np.array(lt["direction"], float)
    d /= np.linalg.norm(d)
    centre = target + d * lt["distance"]
    up = [0, 0, 1] if abs(d[2]) < 0.99 else [1, 0, 0]
    return centre, mi.ScalarTransform4f().look_at(origin=centre.tolist(), target=target.tolist(), up=up) @ \
        mi.ScalarTransform4f().scale([lt["size"] / 2, lt["size"] / 2, 1.0])


def sensor(spec, width=None):
    cam = spec["camera"]
    w = width or cam["width"]
    h = round(w * cam["height"] / cam["width"])
    target = np.array(cam["target"])
    d = np.array(cam["direction"], float)
    d /= np.linalg.norm(d)
    origin = target + d * cam["distance"]
    half = cam["span"] / 2
    return {"type": "orthographic", "near_clip": 0.001, "far_clip": 10.0,
            "to_world": mi.ScalarTransform4f().look_at(origin=origin.tolist(), target=target.tolist(), up=[0, 0, 1]) @
            mi.ScalarTransform4f().scale([half, half, 1.0]),
            "film": {"type": "hdrfilm", "width": w, "height": h, "pixel_format": "rgb", "rfilter": {"type": "box"},
                     "sample_border": False},
            "sampler": {"type": "independent"}}


ENV_H, ENV_W = 128, 256
ENV_TO_WORLD = mi.ScalarTransform4f().rotate([1, 0, 0], 90)          # the map's up (its +Y) to the world's +Z


def _env_dirs():
    """World direction of each texel of the map (rows then columns), and the index that pads a row for Mitsuba:
    its `data` has one more column at either end, the copies that close the circle."""
    u, v = (np.arange(ENV_W) + 0.5) / ENV_W, (np.arange(ENV_H) + 0.5) / ENV_H
    ph, th = 2 * math.pi * u[None, :], math.pi * v[:, None]
    x, y, z = np.sin(th) * np.sin(ph), np.cos(th) * np.ones_like(ph), -np.sin(th) * np.cos(ph)
    world = np.stack([x, -z, y], -1).reshape(-1, 3).astype(np.float32)
    cols = (np.arange(ENV_W + 2) - 1) % ENV_W
    pad = (np.arange(ENV_H)[:, None] * ENV_W + cols[None, :]).ravel()
    return mi.Vector3f(world[:, 0], world[:, 1], world[:, 2]), mi.UInt32(pad.astype(np.uint32))


_DIRS = None


def lobe_direction(az, el):
    az, el = az * (math.pi / 180.0), el * (math.pi / 180.0)
    return mi.Vector3f(dr.sin(az) * dr.cos(el), dr.cos(az) * dr.cos(el), dr.sin(el))


def lobe_data(az, el, irradiance, sigma, ambient, colour=None):
    """The environment map of a lobe light, as the tensor Mitsuba's envmap keeps ("env.data"). Differentiable in
    every argument (Dr.Jit Floats or numbers; colour an optional Color3f tint of the lobe)."""
    global _DIRS
    if _DIRS is None:
        _DIRS = _env_dirs()
    dirs, pad = _DIRS
    k = 1.0 / dr.square(sigma * (math.pi / 180.0))
    peak = irradiance * k / (2.0 * math.pi * (1.0 - dr.exp(-2.0 * k)))
    lobe = peak * dr.exp(k * (dr.dot(dirs, lobe_direction(mi.Float(az), mi.Float(el))) - 1.0))
    rgb = (mi.Color3f(1.0) if colour is None else colour) * lobe + ambient
    flat = dr.gather(mi.Color3f, dr.ravel(rgb), pad)
    return mi.TensorXf(dr.ravel(flat), (ENV_H, ENV_W + 2, 3))


def lobe_emitter(lt, ambient):
    data = np.array(lobe_data(lt["az"], lt["el"], lt["irradiance"], lt["sigma"], ambient))[:, 1:-1]
    return {"type": "envmap", "bitmap": mi.Bitmap(np.ascontiguousarray(data)), "to_world": ENV_TO_WORLD}


def build(spec, mode=None, width=None, integrator=None, only=None, sensor_dict=None):
    """The scene of a spec in one of its modes: "diffuse" (everything matte grey) or "skin" (the port)."""
    mode = mode or spec["mode"]
    grey = diffuse([spec["grey"]] * 3)
    shapes = {}
    if mode == "diffuse":
        for stem in stems():
            shapes[stem] = load_mesh(stem, grey, attributes=())
    else:
        skin = mi.load_dict({"type": "fishskin", **{k: (list(v) if isinstance(v, (list, tuple)) else v)
                                                    for k, v in spec["skin"].items()}})
        if spec.get("skin_maps"):
            with np.load(spec["skin_maps"]) as f:                       # tint (not its log) and silver, [MAP_H, MAP_W, .]
                sp = mi.traverse(skin)
                sp["tint_map"] = mi.TensorXf(np.log(f["tint"]).astype(np.float32))
                sp["silver_map"] = mi.TensorXf(f["silver"].astype(np.float32).reshape(MAP_H, MAP_W, 1))
                sp.update()
        other = spec["other"]
        for stem in stems():
            if stem == "body__0":
                shapes[stem] = load_mesh(stem, skin)
            elif stem == "body__1":
                continue                                               # the clear cover of the eye: left out
            else:
                key = stem if stem in other else "rest"
                shapes[stem] = load_mesh(stem, diffuse(other[key]), attributes=())
    if only:
        shapes = {k: v for k, v in shapes.items() if k in only}
    scene = {"type": "scene",
             "integrator": integrator or {"type": "path", "max_depth": spec["bounces"] + 2, "rr_depth": 1000},
             "sensor": sensor_dict or sensor(spec, width), **shapes}
    lt = spec["light"]
    if lt.get("type", "lamp") == "lobe":
        scene["env"] = lobe_emitter(lt, spec["env"])
    else:
        _, to_world = light_frame(spec)
        scene["env"] = {"type": "constant", "radiance": {"type": "rgb", "value": [spec["env"]] * 3}}
        scene["lamp"] = {"type": "rectangle", "to_world": to_world,
                         "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [lt["radiance"]] * 3}}}
    return mi.load_dict(scene)


def to_np(img):
    return np.array(img, dtype=np.float32)


def srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)

"""From a reflection spectrum to the three numbers a renderer wants.

Cycles carries light as red, green and blue (linear Rec.709, whose white is daylight, D65) and finds reflected
light by multiplying, channel by channel, the lamp's colour by the surface's. That is exact only if the lamp's
spectrum or the surface's is smooth. This module makes the surface's three numbers from its spectrum, for a chosen
light, and says how far the channel-by-channel product is from the truth for any other light.

    surface_rgb(R, "D65")        the colour to give the shader
    shortcut_error(R, "LED-B1")  how wrong that colour is under a warm LED

Spectra are sampled at WAVELENGTHS (380 to 780 nm, every 5 nm). The observer is the CIE 1931 2-degree one; it and
the lights come from cie_tables.csv (see make_cie_tables.py). Plain numpy.
"""

import os

import numpy as np

_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cie_tables.csv")
with open(_path) as _f:
    _head = _f.readline().strip().split(",")
_table = dict(zip(_head, np.loadtxt(_path, delimiter=",", skiprows=1).T))
WAVELENGTHS = _table["nm"]
OBSERVER = np.stack([_table["x"], _table["y"], _table["z"]])                # [3, wavelengths]
STANDARD_LIGHTS = tuple(_head[4:])

# CIE XYZ to linear Rec.709 / sRGB (IEC 61966-2-1)
XYZ_TO_RGB = np.array([[3.2406255, -1.5372080, -0.4986286], [-0.9689307, 1.8757561, 0.0415175], [0.0557101, -0.2040211, 1.0569959]])
RGB_TO_XYZ = np.linalg.inv(XYZ_TO_RGB)


def light(name):
    """Power spectrum of a light at WAVELENGTHS (any scale). `name` is one of STANDARD_LIGHTS, or
        "E"                   equal power at every wavelength
        "blackbody:5000"      a glowing body at that temperature (K)
        "aquarium-blue"       NOT a standard: the cool white LED with a royal-blue LED (450 nm, 20 nm wide) added at
                              equal power, to stand for the blue-heavy lamps sold for aquaria
    or an array, which is returned as it is."""
    if not isinstance(name, str):
        return np.asarray(name, float)
    if name in STANDARD_LIGHTS:
        return _table[name]
    if name == "E":
        return np.ones_like(WAVELENGTHS)
    if name.startswith("blackbody:"):
        lam, t = WAVELENGTHS * 1e-9, float(name.split(":")[1])
        return lam ** -5 / np.expm1(1.438777e-2 / (lam * t)) * 1e-30
    if name == "aquarium-blue":
        white = _table["LED-B5"]
        blue = np.exp(-0.5 * ((WAVELENGTHS - 450.0) / (20.0 / 2.355)) ** 2)
        return white / white.sum() + blue / blue.sum()
    raise KeyError(name)


def xyz(power):
    """CIE XYZ of light with spectrum `power` [..., wavelengths]."""
    return np.asarray(power) @ OBSERVER.T * 5.0


def rgb(power):
    """Linear Rec.709 of light with spectrum `power` [..., wavelengths]; may leave 0..1, and go negative for
    colours outside the gamut."""
    return xyz(power) @ XYZ_TO_RGB.T


def lamp_rgb(name):
    """Colour of a light, scaled to luminance 1: what a lamp of this kind is in the renderer."""
    p = light(name)
    return rgb(p) / xyz(p)[1]


def surface_rgb(reflectance, under="D65"):
    """The colour to give a surface of `reflectance` [..., wavelengths] so that the renderer's product, lamp colour
    times surface colour, is exactly right for the light `under`. A perfect mirror is (1, 1, 1) under any light."""
    p = light(under)
    return rgb(np.asarray(reflectance) * p) / rgb(p)


def lab(xyz_, white):
    """CIELAB of XYZ, for an eye adapted to `white` (XYZ)."""
    t = np.asarray(xyz_) / white
    f = np.where(t > (6 / 29) ** 3, np.cbrt(np.maximum(t, 0)), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def shortcut_error(reflectance, under, baked="D65"):
    """How far the renderer's product is from the truth when the surface colour was made for the light `baked` but
    the lamp is `under`. Returns (true rgb, renderer's rgb, colour difference): both colours are of the reflected
    light for a lamp of luminance 1; the difference is CIELAB delta E (1976) for an eye adapted to the lamp, where
    about 1 is the least a careful eye can see side by side and 2 to 3 is noticed at a glance."""
    p = light(under)
    scale = xyz(p)[1]
    true = rgb(np.asarray(reflectance) * p) / scale
    made = lamp_rgb(under) * surface_rgb(reflectance, baked)
    white = xyz(p) / scale
    diff = np.linalg.norm(lab(true @ RGB_TO_XYZ.T, white) - lab(made @ RGB_TO_XYZ.T, white), axis=-1)
    return true, made, diff


def encode(linear):
    """Linear Rec.709 to sRGB values for a screen, clipped to 0..1."""
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)

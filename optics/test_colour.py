"""Checks of colour.py.    uv run --with numpy python optics/test_colour.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colour as co  # noqa: E402

EVERY = co.STANDARD_LIGHTS + ("E", "blackbody:3000", "aquarium-blue")


def test_daylight_is_white():
    x, y, z = co.xyz(co.light("D65"))
    assert abs(x / (x + y + z) - 0.3127) < 0.0005 and abs(y / (x + y + z) - 0.3290) < 0.0005
    assert np.allclose(co.lamp_rgb("D65"), 1.0, atol=0.003)


def test_tungsten_is_tungsten():
    x, y, z = co.xyz(co.light("A"))
    assert abs(x / (x + y + z) - 0.4476) < 0.001 and abs(y / (x + y + z) - 0.4074) < 0.001


def test_a_mirror_is_white_under_any_light():
    for name in EVERY:
        assert np.allclose(co.surface_rgb(np.ones_like(co.WAVELENGTHS), name), 1.0), name
        assert np.allclose(co.surface_rgb(np.full_like(co.WAVELENGTHS, 0.4), name), 0.4), name


def test_grey_has_no_error_and_the_baked_light_has_none():
    grey = np.full_like(co.WAVELENGTHS, 0.6)
    spiky = 0.5 + 0.5 * np.sin(co.WAVELENGTHS / 9.0)
    for name in EVERY:
        assert co.shortcut_error(grey, name)[2] < 1e-9, name
        assert co.shortcut_error(spiky, name, baked=name)[2] < 1e-9, name
    assert co.shortcut_error(spiky, "LED-RGB1")[2] > 1.0                    # and a spiky surface under a spiky lamp has some


def test_colours_fall_where_they_should():
    blue = np.exp(-0.5 * ((co.WAVELENGTHS - 460) / 20) ** 2)
    r, g, b = co.surface_rgb(blue)
    assert b > 3 * max(r, g)
    red = (co.WAVELENGTHS > 620).astype(float)
    r, g, b = co.surface_rgb(red)
    assert r > 3 * max(g, b)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)

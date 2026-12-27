# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "colour-science"]
# ///
"""Write optics/cie_tables.csv: the standard observer and a few standard lights, 380 to 780 nm in 5 nm steps.

    uv run optics/make_cie_tables.py

The numbers are the CIE's published tables, taken from the colour-science package so that colour.py needs only
numpy. Run again only to add a light. Columns:
    nm           wavelength
    x, y, z      CIE 1931 2-degree colour-matching functions
    D65          daylight, the white of Rec.709 / sRGB
    A            tungsten lamp, 2856 K
    LED-B1       white LED, phosphor, about 2700 K (warm)
    LED-B3       white LED, phosphor, about 4100 K
    LED-B5       white LED, phosphor, about 6600 K (cool)
    LED-RGB1     white made of separate red, green and blue LEDs (three narrow peaks)
    FL11         three-band fluorescent tube, 4000 K
"""

import os

import colour
import numpy as np

LIGHTS = ("D65", "A", "LED-B1", "LED-B3", "LED-B5", "LED-RGB1", "FL11")
shape = colour.SpectralShape(380, 780, 5)
cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
columns = [shape.wavelengths, *cmfs.values.T]
columns += [colour.SDS_ILLUMINANTS[name].copy().align(shape).values for name in LIGHTS]
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cie_tables.csv")
np.savetxt(path, np.array(columns).T, delimiter=",", fmt="%.6g", header=",".join(("nm", "x", "y", "z") + LIGHTS), comments="")
print(path, np.array(columns).T.shape)

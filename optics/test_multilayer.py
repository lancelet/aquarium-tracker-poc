"""Checks of multilayer.py against results known without it, and against numbers printed in jordan2014.

    uv run --with numpy --with pytest pytest optics/test_multilayer.py
    uv run --with numpy python optics/test_multilayer.py
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multilayer as ml  # noqa: E402

LAMBDA = np.linspace(300.0, 800.0, 101)


def test_one_film_matches_the_textbook():
    """A single crystal at normal incidence: the Airy formula for a film."""
    d, n, n0 = 90.0, ml.N_O, ml.N_C
    r = (n0 - n) / (n0 + n)
    beta = 2 * math.pi * n * d / LAMBDA
    want = np.abs(r * (1 - np.exp(2j * beta)) / (1 - r ** 2 * np.exp(2j * beta))) ** 2
    got = ml.response([[d]], np.zeros((1, 0)), LAMBDA)
    assert np.allclose(got["Rs"][0, 0], want, atol=1e-12)
    assert np.allclose(got["Rp"][0, 0], want, atol=1e-12)


def test_quarter_wave_peak():
    """N quarter-wave crystals with quarter-wave gaps: the peak reflectivity has a closed form."""
    tg, tc = ml.quarter_wave(550.0)
    for n in (1, 3, 6):
        y = ml.N_O ** (2 * n) / ml.N_C ** (2 * n - 1)
        want = ((ml.N_C - y) / (ml.N_C + y)) ** 2
        got = ml.response(np.full((1, n), tg), np.full((1, n - 1), tc), [550.0])["Rs"][-1, 0, 0]
        assert abs(got - want) < 1e-12, (n, got, want)


def test_nothing_is_lost():
    """Clear layers: what is not reflected is transmitted, whatever the crystals, angle or polarisation."""
    rng = np.random.default_rng(1)
    dg, dc = ml.stacks(rng, 6, 12, **ml.HERRING)
    kinds, phis = ml.mixture(rng, dg.shape, 0.5)
    for angle in (0.0, 35.0, 70.0, 85.0):
        for crystal in ("isotropic", "type1", "mixed"):
            got = ml.response(dg, dc, LAMBDA, angle, crystal, kinds, phis)
            for pol in "sp":
                assert np.allclose(got["R" + pol] + got["T" + pol], 1.0, atol=1e-9), (angle, crystal, pol)


def test_long_mixed_stacks_stay_sound():
    """200 crystals at a steep angle: s-polarised light dies away some 1e25 times faster than p. Nothing may be
    lost, and stacks of type 1 crystals alone must agree with the simple method, even so."""
    rng = np.random.default_rng(3)
    dg, dc = ml.stacks(rng, 3, 200, **ml.HERRING)
    kinds, phis = ml.mixture(rng, dg.shape, 0.75)
    lam = LAMBDA[::10]
    got = ml.response(dg, dc, lam, 75.0, "mixed", kinds, phis)
    for pol in "sp":
        assert np.allclose(got["R" + pol] + got["T" + pol], 1.0, atol=1e-8), pol
    a = ml.response(dg, dc, lam, 75.0, "type1")
    b = ml.response(dg, dc, lam, 75.0, "type1", together=True)
    assert np.allclose(a["Rp"], b["Rp"], atol=1e-8)
    assert np.allclose(np.log(a["Tp"]), np.log(b["Tp"]), atol=1e-6)
    assert np.allclose(np.log(a["Ts"]), np.log(b["Ts"]), atol=1e-6)


def test_both_ways_of_following_light_agree():
    rng = np.random.default_rng(2)
    dg, dc = ml.stacks(rng, 4, 10, **ml.HERRING)
    for crystal in ("isotropic", "type1"):
        a = ml.response(dg, dc, LAMBDA, 50.0, crystal)
        b = ml.response(dg, dc, LAMBDA, 50.0, crystal, together=True)
        for k in ("Rs", "Rp", "Ts", "Tp"):
            assert np.allclose(a[k], b[k], atol=1e-9), (crystal, k)
        assert np.all(b["Rsp"] < 1e-18) and np.all(b["Rps"] < 1e-18)        # and these crystals do not mix the polarisations


def test_brewster_angles():
    """jordan2014 gives 54 degrees for isotropic crystals and 67 for type 1; there p-polarised light is not reflected."""
    assert round(ml.brewster("isotropic")) == 54
    assert abs(ml.brewster("type1") - 67) < 1.0
    for crystal in ("isotropic", "type1"):
        got = ml.response([[83.0]], np.zeros((1, 0)), LAMBDA, ml.brewster(crystal), crystal)
        assert np.all(got["Rp"] < 1e-20), crystal
        assert np.all(got["Rs"][:, :, 10:] > 1e-4)


def test_type2_at_normal_incidence():
    """Seen square on, a crystal with its axis in the plate is a film of index 1.83 to light polarised one way and
    1.46 the other: unpolarised light sees the mean of the two, whatever way the axis points."""
    d = 83.0
    films = [ml.response([[d]], np.zeros((1, 0)), LAMBDA, n_o=n)["Rs"][0, 0] for n in (ml.N_O, ml.N_E)]
    for phi in (0.0, 0.4, 1.3):
        got = ml.response([[d]], np.zeros((1, 0)), LAMBDA, 0.0, "mixed", kinds=[[ml.TYPE2]], phis=[[phi]])
        assert np.allclose((got["Rs"][0, 0] + got["Rp"][0, 0]) / 2, (films[0] + films[1]) / 2, atol=1e-10), phi


def test_localisation_lengths_of_figure_4():
    """jordan2014 fig. 4: thickness spread 0.4 about a quarter-wave stack for 550 nm; l = 6.65, 4.17, 2.94 um at
    400, 500, 600 nm (500 stacks, lengths to 5 um)."""
    rng = np.random.default_rng(4)
    tg, tc = ml.quarter_wave(550.0)
    n = 29                                                                  # about 5 um
    dg, dc = ml.stacks(rng, 2000, n, tg, tc, 0.4)
    got = ml.response(dg, dc, [400.0, 500.0, 600.0])
    l = ml.localisation_length(np.log(got["Ts"]).mean(axis=1), ml.lengths(n, tg, tc)) / 1000.0
    for have, want in zip(l, (6.65, 4.17, 2.94)):
        assert abs(have - want) / want < 0.08, (l, "against 6.65, 4.17, 2.94")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)

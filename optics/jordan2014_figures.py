# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Redraw the computed figures of jordan2014 (figs. 3 to 11) with multilayer.py, to check the one against the other.

    uv run optics/jordan2014_figures.py [--out DIR] [--stacks 500] [--only 3,4,...] [--quick]

Figures are written as fig03.png ... fig11.png, laid out and scaled like the paper's so they can be held side by
side, with numbers.json beside them (the quantities the paper prints). The default output directory is
data/renders/optics/jordan2014 (outside git). Every figure averages over `--stacks` random stacks, 500 as in the
paper; `--quick` uses 60 and coarser grids, for a look in a few seconds.
"""

import argparse
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multilayer as ml  # noqa: E402

SPREADS = (0.05, 0.1, 0.2, 0.3, 0.4)
STYLE = {0.05: ("red", "-"), 0.1: ("tab:blue", "-"), 0.2: ("black", "--"), 0.3: ("red", "--"), 0.4: ("tab:blue", "--")}
TG, TC = ml.quarter_wave(550.0)
NUMBERS = {}


def mean_log(t):
    return np.log(t).mean(axis=1)


def fig03(a):
    """One random stack against the average of many: spread 0.4."""
    lam = np.arange(300.0, 800.5, 1.0)
    n = 40
    dg, dc = ml.stacks(a.rng, a.stacks, n, TG, TC, 0.4)
    r = ml.response(dg, dc, lam)["Rs"][-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(lam, r[0], "k--", lw=0.8, label="one stack")
    ax.plot(lam, r.mean(axis=0), "k-", lw=1.4, label=f"mean of {a.stacks}")
    ax.set(xlim=(300, 800), ylim=(0, 1), xlabel="wavelength (nm)", ylabel="reflectivity",
           title=f"fig. 3: spread 0.4, {n} crystals")
    ax.legend(loc="lower center", fontsize=8)
    NUMBERS["fig3_mean_reflectivity_300_800"] = float(r.mean())
    return fig


def fig04(a):
    """Transmission dies away exponentially with length; the slope gives the localisation length."""
    lam = np.array([400.0, 500.0, 600.0])
    n = 29
    dg, dc = ml.stacks(a.rng, a.stacks, n, TG, TC, 0.4)
    logt = mean_log(ml.response(dg, dc, lam)["Ts"])
    length = ml.lengths(n, TG, TC)
    l = ml.localisation_length(logt, length) / 1000.0
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, (mark, paper) in enumerate(zip(("o", "x", "+"), (6.65, 4.17, 2.94))):
        ax.plot(length / 1000.0, logt[:, i], "k" + mark, ms=4, label=f"{lam[i]:.0f} nm: l = {l[i]:.2f} um (paper {paper})")
    ax.set(xlim=(0, 5), ylim=(-3.5, 0), xlabel="system length (um)", ylabel="mean of ln T", title="fig. 4: spread 0.4")
    ax.legend(fontsize=8)
    NUMBERS["fig4_localisation_length_um"] = {"400nm": float(l[0]), "500nm": float(l[1]), "600nm": float(l[2]),
                                              "paper": [6.65, 4.17, 2.94]}
    return fig


def fig05(a):
    """Localisation length across the spectrum for five spreads, and its floor in the band gap."""
    lam = np.arange(300.0, 800.5, 4.0 if a.quick else 1.0)
    n = 120 if a.quick else 260
    length = ml.lengths(n, TG, TC)
    curves = {}
    for spread in SPREADS:
        dg, dc = ml.stacks(a.rng, a.stacks, n, TG, TC, spread)
        curves[spread] = ml.localisation_length(mean_log(ml.response(dg, dc, lam)["Ts"]), length) / 1000.0
    even = ml.response(np.full((1, n), TG), np.full((1, n - 1), TC), lam)["Ts"]
    floor = ml.localisation_length(mean_log(even), length, over=(0, 6000)) / 1000.0
    gap = (lam > 503) & (lam < 609)
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 6.4))
    for ax, xlim, ylim in ((axes[0], (300, 800), (0, 40)), (axes[1], (450, 650), (0, 5))):
        for spread in SPREADS:
            ax.plot(lam, curves[spread], color=STYLE[spread][0], ls=STYLE[spread][1], lw=1.1, label=f"{spread}")
        ax.plot(lam[gap], floor[gap], "k-", lw=1.6, label="even stack")
        ax.set(xlim=xlim, ylim=ylim, xlabel="wavelength (nm)", ylabel="localisation length (um)")
    axes[0].set_title("fig. 5: localisation length, by spread of thickness")
    axes[0].legend(fontsize=7, ncol=3, title="spread")
    NUMBERS["fig5_floor_min_um"] = float(floor[gap].min())
    NUMBERS["fig5_length_at_550nm_um"] = {str(s): float(np.interp(550.0, lam, curves[s])) for s in SPREADS}
    NUMBERS["band_gap_paper_nm"] = [500, 612]
    return fig


def fig06(a):
    """Reflectivity of the perturbed quarter-wave stack: 6, 40 and 100 crystals."""
    lam = np.arange(300.0, 800.5, 2.0 if a.quick else 0.5)
    n = 100
    runs = {0.0: ml.response(np.full((1, n), TG), np.full((1, n - 1), TC), lam)["Rs"].mean(axis=1)}
    for spread in SPREADS:
        dg, dc = ml.stacks(a.rng, a.stacks, n, TG, TC, spread)
        runs[spread] = ml.response(dg, dc, lam)["Rs"].mean(axis=1)
    fig, axes = plt.subplots(3, 1, figsize=(5.2, 9.0), sharex=True)
    for ax, count in zip(axes, (6, 40, 100)):
        ax.plot(lam, runs[0.0][count - 1], "k-", lw=0.8, label="even")
        for spread in SPREADS:
            ax.plot(lam, runs[spread][count - 1], color=STYLE[spread][0], ls=STYLE[spread][1], lw=1.1, label=f"{spread}")
        ax.set(xlim=(300, 800), ylim=(0, 1), ylabel="reflectivity")
        ax.set_title(f"{count} crystals, {ml.lengths(count, TG, TC)[-1] / 1000:.2f} um", fontsize=9, loc="right")
    axes[0].set_title("fig. 6: by spread of thickness", fontsize=9, loc="left")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("wavelength (nm)")
    NUMBERS["fig6_mean_reflectivity_300_800"] = {f"N{c}": {str(s): float(runs[s][c - 1].mean()) for s in runs} for c in (6, 40, 100)}
    NUMBERS["fig6_peak_even_N6"] = float(runs[0.0][5].max())
    return fig


def fig07(a):
    """Localisation length against spread, inside and outside the band gap."""
    lam = np.array([550.0, 500.0, 400.0, 800.0])
    spreads = np.linspace(0.02, 0.55, 14 if a.quick else 54)
    n = 150 if a.quick else 400
    length = ml.lengths(n, TG, TC)
    l = np.array([ml.localisation_length(mean_log(ml.response(*ml.stacks(a.rng, a.stacks, n, TG, TC, s), lam)["Ts"]), length)
                  for s in spreads]) / 1000.0
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, (ls, name) in enumerate((("-", "550 nm"), ("--", "500 nm"), (":", "400 nm"), ("-.", "800 nm"))):
        ax.plot(spreads, l[:, i], "k" + ls, lw=1.2, label=name)
    ax.set(xlim=(0, 0.55), ylim=(0, 40), xlabel="relative standard deviation of layer thickness",
           ylabel="localisation length (um)", title="fig. 7")
    ax.legend(fontsize=8)
    NUMBERS["fig7_length_um_at_spread_0.5"] = {f"{w:.0f}nm": float(np.interp(0.5, spreads, l[:, i])) for i, w in enumerate(lam)}
    return fig


def herring(a, crystal, lam, angles, n, stacks_=None):
    """Mean reflectivity and mean ln T of herring stacks, [angle, N, wavelength] for each of Rs, Rp, Ts, Tp."""
    count = stacks_ or a.stacks
    out = {k: np.empty((len(angles), n, len(lam))) for k in ("Rs", "Rp", "Ts", "Tp")}
    for i, angle in enumerate(angles):
        dg, dc = ml.stacks(a.rng, count, n, **ml.HERRING)
        kinds, phis = ml.mixture(a.rng, dg.shape, 0.75)
        got = ml.response(dg, dc, lam, angle, crystal, kinds, phis)
        for pol in "sp":
            out["R" + pol][i] = got["R" + pol].mean(axis=1)
            out["T" + pol][i] = np.log(got["T" + pol]).mean(axis=1)
    return out


def length_of(run, pol, n, cap=None, over=None):
    l = ml.localisation_length(np.moveaxis(run["T" + pol], 1, 0), ml.lengths(n, ml.HERRING["crystal_mean"], ml.HERRING["gap_mean"]), over) / 1000.0
    return l if cap is None else np.minimum(l, cap)


def maps(a):
    lam = np.arange(300.0, 800.5, 20.0 if a.quick else 5.0)
    angles = np.arange(0.0, 88.5, 8.0 if a.quick else 2.0)
    return lam, angles


def panel(ax, lam, angles, z, top, title):
    im = ax.pcolormesh(lam, angles, z, cmap="jet", vmin=0, vmax=top, shading="gouraud", rasterized=True)
    ax.set(xlabel="wavelength (nm)", ylabel="angle of incidence (deg)", title=title)
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax)


def fig08(a):
    """Herring thicknesses, one kind of crystal: localisation length against angle and wavelength."""
    lam, angles = maps(a)
    fine = np.arange(0.0, 88.5, 4.0 if a.quick else 1.0)
    n1 = 80 if a.quick else 200
    line = {c: herring(a, c, [500.0], fine, n1) for c in ("isotropic", "type1")}
    n2 = 60 if a.quick else 100
    grid = {c: herring(a, c, lam, angles, n2) for c in ("isotropic", "type1")}
    a.keep["grid_iso"], a.keep["grid_type1"], a.keep["n2"] = grid["isotropic"], grid["type1"], n2
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    ax = axes[0, 0]
    ls_ = length_of(line["type1"], "s", n1)[:, 0]
    ax.semilogy(fine, ls_, "r-", lw=1.2, label="s")
    ax.semilogy(fine, length_of(line["isotropic"], "p", n1)[:, 0], "k:", lw=1.2, label="p, isotropic crystals")
    ax.semilogy(fine, length_of(line["type1"], "p", n1)[:, 0], color="tab:blue", ls="--", lw=1.2, label="p, type 1 crystals")
    ax.set(xlim=(0, 88), ylim=(0.1, 1000), xlabel="angle of incidence (deg)", ylabel="localisation length (um)")
    ax.set_title("fig. 8a: herring thicknesses, 500 nm", fontsize=9)
    ax.legend(fontsize=8)
    panel(axes[0, 1], lam, angles, length_of(grid["isotropic"], "s", n2, 25), 25, "8b: l, s-polarised, isotropic (um)")
    panel(axes[1, 0], lam, angles, length_of(grid["isotropic"], "p", n2, 25), 25, "8c: l, p-polarised, isotropic (um)")
    panel(axes[1, 1], lam, angles, length_of(grid["type1"], "p", n2, 25), 25, "8d: l, p-polarised, type 1 (um)")
    NUMBERS["fig8a_l_s_at_normal_incidence_um"] = {"ours": float(ls_[0]), "paper": "approximately 4.5"}
    NUMBERS["brewster_deg"] = {"isotropic": ml.brewster("isotropic"), "type1": ml.brewster("type1"), "paper": [54, 67]}
    return fig


def reflect_figure(a, crystal, grid, n2, number, note):
    lam, angles = maps(a)
    fine = np.arange(0.0, 89.5, 4.0 if a.quick else 1.0)
    line = herring(a, crystal, [500.0], fine, 100)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    rs, rp = grid["Rs"][:, 39], grid["Rp"][:, 39]
    panel(axes[0, 0], lam, angles, rs, 1, f"{number}a: Rs, 40 crystals")
    panel(axes[0, 1], lam, angles, rp, 1, f"{number}b: Rp, 40 crystals")
    panel(axes[1, 0], lam, angles, (rs + rp) / 2, 1, f"{number}c: mean of the two")
    ax = axes[1, 1]
    for count, ls in ((40, "--"), (100, "-")):
        s, p = line["Rs"][:, count - 1, 0], line["Rp"][:, count - 1, 0]
        ax.plot(fine, s, color="red", ls=ls, lw=1.1, label=f"Rs, {count}")
        ax.plot(fine, p, color="tab:blue", ls=ls, lw=1.1, label=f"Rp, {count}")
        ax.plot(fine, (s + p) / 2, color="black", ls=ls, lw=1.1, label=f"mean, {count}")
        NUMBERS[f"fig{number}d_min_over_angle_N{count}"] = {"Rp": float(p.min()), "mean": float(((s + p) / 2).min()),
                                                           "angle_of_Rp_min_deg": float(fine[p.argmin()])}
    ax.set(xlim=(0, 90), ylim=(0, 1.02), xlabel="angle of incidence (deg)", ylabel="reflectivity")
    ax.set_title(f"{number}d: 500 nm; {note}", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    return fig


def fig09(a):
    """Type 1 crystals only: a mirror that polarises (reflectivity falls to a half at 67 degrees)."""
    if "grid_type1" not in a.keep:
        fig08(a)
    return reflect_figure(a, "type1", a.keep["grid_type1"], a.keep["n2"], 9, "type 1 crystals only")


def mixed_grid(a):
    if "grid_mixed" not in a.keep:
        lam, angles = maps(a)
        a.keep["n2"] = a.keep.get("n2", 60 if a.quick else 100)
        a.keep["grid_mixed"] = herring(a, "mixed", lam, angles, a.keep["n2"], stacks_=min(a.stacks, a.mixed_stacks))
    return a.keep["grid_mixed"]


SHORT = (0.0, 5000.0)   # nm; the lengths fig. 4 is fitted over


def fig10(a):
    """Three type 1 crystals to one of type 2: light of either polarisation is stopped at every angle.

    Type 2 crystals pass light from one polarisation to the other, so ln T is no longer a straight line in length:
    s-polarised light dies fast at first, then, once what is left has been through the other polarisation, at the
    slower rate of p. The length fitted therefore depends on how much stack is fitted. The paper does not say; a
    fit over the first 5 um (the range of its fig. 4) gives its curves, and is used here. The fit over the whole
    200 crystals is drawn thin beside it."""
    lam, angles = maps(a)
    grid = mixed_grid(a)
    n2 = a.keep["n2"]
    fine = np.arange(0.0, 88.5, 4.0 if a.quick else 1.0)
    n1 = 80 if a.quick else 200
    line = herring(a, "mixed", [500.0], fine, n1)
    fig, axes = plt.subplots(3, 1, figsize=(5.6, 10.5))
    lp = length_of(line, "p", n1, over=SHORT)[:, 0]
    ls_ = length_of(line, "s", n1, over=SHORT)[:, 0]
    axes[0].plot(fine, ls_, "r-", lw=1.2, label="s, fitted to 5 um")
    axes[0].plot(fine, lp, color="tab:blue", ls="--", lw=1.2, label="p, fitted to 5 um")
    axes[0].plot(fine, length_of(line, "s", n1)[:, 0], "r-", lw=0.5, alpha=0.6, label=f"s, fitted to {n1} crystals")
    axes[0].plot(fine, length_of(line, "p", n1)[:, 0], color="tab:blue", ls="--", lw=0.5, alpha=0.6, label=f"p, fitted to {n1} crystals")
    axes[0].set(xlim=(0, 88), ylim=(0, 20), xlabel="angle of incidence (deg)", ylabel="localisation length (um)")
    axes[0].set_title("fig. 10a: herring, type 1 : type 2 = 3 : 1, 500 nm", fontsize=9)
    axes[0].legend(fontsize=7)
    panel(axes[1], lam, angles, length_of(grid, "s", n2, 25, SHORT), 25, "10b: l, s-polarised (um), fitted to 5 um")
    panel(axes[2], lam, angles, length_of(grid, "p", n2, 25, SHORT), 25, "10c: l, p-polarised (um), fitted to 5 um")
    NUMBERS["fig10a_l_at_normal_incidence_um"] = {"s": float(ls_[0]), "p": float(lp[0]), "paper": "about 4.9"}
    NUMBERS["fig10a_l_s_at_60deg_um"] = {"fit_5um": float(np.interp(60.0, fine, ls_)),
                                         "fit_all": float(np.interp(60.0, fine, length_of(line, "s", n1)[:, 0])), "paper": "about 1.5"}
    NUMBERS["fig10a_l_p_max_um"] = {"ours": float(lp.max()), "at_deg": float(fine[lp.argmax()]), "paper": "less than 20 at every angle"}
    return fig


def fig11(a):
    """The same mixture: reflectivity stays high at every angle for both polarisations."""
    return reflect_figure(a, "mixed", mixed_grid(a), a.keep["n2"], 11, "type 1 : type 2 = 3 : 1")


FIGURES = {3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08, 9: fig09, 10: fig10, 11: fig11}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=os.path.join(HERE, "..", "data", "renders", "optics", "jordan2014"))
    p.add_argument("--stacks", type=int, default=500)
    p.add_argument("--mixed-stacks", type=int, default=200, help="stacks for the wavelength-angle maps of the two-crystal mixture, the slow part")
    p.add_argument("--only", default="")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seed", type=int, default=2014)
    a = p.parse_args()
    if a.quick:
        a.stacks, a.mixed_stacks = min(a.stacks, 60), 30
    a.rng, a.keep = np.random.default_rng(a.seed), {}
    os.makedirs(a.out, exist_ok=True)
    wanted = [int(x) for x in a.only.split(",") if x] or list(FIGURES)
    for number in wanted:
        t0 = time.time()
        fig = FIGURES[number](a)
        fig.tight_layout()
        path = os.path.join(a.out, f"fig{number:02d}.png")
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"fig. {number}: {time.time() - t0:5.1f} s  {os.path.abspath(path)}", flush=True)
    NUMBERS["stacks"], NUMBERS["quick"] = a.stacks, a.quick
    path = os.path.join(a.out, "numbers.json")
    if os.path.exists(path) and a.only:                                     # a part run adds to what is there
        with open(path) as f:
            NUMBERS.update({k: v for k, v in json.load(f).items() if k not in NUMBERS})
    with open(path, "w") as f:
        json.dump(NUMBERS, f, indent=1)
    print(json.dumps(NUMBERS, indent=1))


if __name__ == "__main__":
    main()

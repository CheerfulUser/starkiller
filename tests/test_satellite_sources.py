"""A star on a satellite streak must not be taken as satellite light."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

np.alltrue = np.all  # pysynphot under NumPy 2

from starkiller.cube_simulator import cube_simulator  # noqa: E402
from starkiller.satellite_finder import sat_killer  # noqa: E402
from starkiller.trail_psf import create_psf  # noqa: E402


def _run(star_peak, mask_sources, offset=0.0):
    ny = nx = 160
    nl = 6
    m, c = 0.6, 20.0
    yy, xx = np.indices((ny, nx))
    v = (yy + 0.5 - (m * (xx + 0.5) + c)) / np.sqrt(1 + m * m)
    line = np.exp(-0.5 * (v / 3.0) ** 2)
    satspec = np.linspace(1, 1.6, nl) * 40
    starspec = np.linspace(1.6, 0.6, nl)
    sx = 85.0
    sy = m * (sx + 0.5) + c - 0.5 + offset
    star = np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / 2.0**2) * star_peak
    rng = np.random.default_rng(1)
    clean = line[None] * satspec[:, None, None]
    cube = clean + star[None] * starspec[:, None, None] + rng.normal(0, 0.5, (nl, ny, nx)) + 5
    psf = create_psf(21, 21, 0, 1, stddev=2.0)
    psf.generate_line_psf()
    sat = sat_killer(cube.copy(), psf, num_cores=1, run=False, scint_psf=True, fit_profile=True,
                     mask_sources=mask_sources)
    sat._make_image(minPer=1, maxPer=98)
    sat.streak_coef = np.array([[m, c]])
    sat.opt_streak_params()
    plt.close("all")
    sat._find_center()
    sat.make_mask()
    sat._detected()
    sat.make_satellite_psf()
    sat._fit_spec()
    sim = cube_simulator(cube, psf=psf, catalog=None, satellite=sat)
    sim.make_scene(None, kill_stars=False)
    bias = sim.sim.sum((1, 2)) / clean.sum((1, 2)) - 1
    ap = ((xx - sx) ** 2 + (yy - sy) ** 2) < 6**2
    removed = (sim.sim - clean)[:, ap].sum(1) / (star[ap].sum() * starspec)
    return bias, removed, sat


@pytest.mark.parametrize("offset", [0.0, 6.0])
def test_star_on_trail_is_masked(offset):
    bias, removed, sat = _run(200, True, offset)
    assert sat.source_masks[0].any()
    assert np.all(np.abs(bias) < 0.02)
    assert abs(bias[0] - bias[-1]) < 0.01  # no colour term from the blue star
    assert np.all(np.abs(removed) < 0.1)  # the star is left in the data


def test_star_on_trail_biases_without_mask():
    bias, removed, _ = _run(200, False)
    assert abs(bias[0] - bias[-1]) > 0.05


def test_clean_streak_is_not_masked():
    bias, _, sat = _run(0, True)
    assert not sat.source_masks[0].any()
    assert np.all(np.abs(bias) < 0.02)

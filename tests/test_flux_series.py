import numpy as np
np.alltrue = np.all
import pytest
from starkiller.trail_psf import create_psf


def _streak(angle, bright, nwave=6, noise=0.5, seed=0, size=121, colour=None):
    """Streak across the stamp whose brightness along it is ``bright(u)``, u in 0-1."""
    y, x = np.mgrid[:size, :size]
    psf = create_psf(x=size, y=size, angle=angle, length=size*1.6, stddev=2.0, psf_profile='gaussian')
    psf.generate_line_psf()
    nodes = np.linspace(0, 1, 81)
    hats = psf._trail_basis(nodes)
    rng = np.random.default_rng(seed)
    cube = []
    for k in range(nwave):
        w = bright(nodes) * (1.0 if colour is None else colour(nodes, k))
        cube.append(np.tensordot(w, hats, axes=1))
    cube = np.array(cube)
    scale = 2000.0/cube[0].sum()*1.0
    cube = cube*scale + 3.0 + rng.normal(0, noise, cube.shape)
    return psf, cube, scale, hats.sum()


@pytest.mark.parametrize("angle", [0.0, 30.0, 80.0])
def test_series_follows_brightness_along_streak(angle):
    bright = lambda u: 1 + 0.6*np.sin(2*np.pi*u*1.5)
    psf, cube, scale, tot = _streak(angle, bright)
    out = psf.psf_flux_series(cube, n_segments=12)
    ok = out['cover'] > 0.9
    assert ok.sum() >= 5
    e = out['edges']
    # a section measures the average brightness over its length
    truth = np.array([bright(np.linspace(a, b, 50)).mean() for a, b in zip(e[:-1], e[1:])])[ok]
    got = np.nanmean(out['flux'], axis=1)[ok]
    got = got/np.mean(got)*np.mean(truth)
    assert np.max(np.abs(got-truth)) < 0.08


def test_series_mean_matches_full_streak_flux():
    psf, cube, scale, tot = _streak(20.0, lambda u: np.ones_like(u))
    full = psf.psf_flux_cube(cube)[0]
    out = psf.psf_flux_series(cube, n_segments=8)
    ok = out['cover'] > 0.9
    assert np.allclose(np.nanmean(out['flux'][ok], axis=0), full, rtol=0.03)


def test_series_errors_are_honest():
    psf, cube, scale, tot = _streak(20.0, lambda u: np.ones_like(u), nwave=40, seed=5)
    out = psf.psf_flux_series(cube, n_segments=8)
    ok = out['cover'] > 0.9
    scatter = np.std(out['flux'][ok], axis=1)
    claimed = np.mean(out['flux_err'][ok], axis=1)
    assert np.all(scatter/claimed > 0.6) and np.all(scatter/claimed < 1.6)


def test_series_recovers_colour_change_along_streak():
    # red at one end, blue at the other: a tumbling or glinting object
    colour = lambda u, k: 1 + (k/5 - 0.5)*(u - 0.5)*1.2
    psf, cube, scale, tot = _streak(10.0, lambda u: np.ones_like(u), colour=colour, noise=0.2)
    out = psf.psf_flux_series(cube, n_segments=8)
    ok = np.where(out['cover'] > 0.9)[0]
    slope = out['flux'][ok, -1]/out['flux'][ok, 0]
    assert slope[-1] > slope[0]*1.2


def test_masked_section_is_nan_not_wrong():
    psf, cube, scale, tot = _streak(0.0, lambda u: np.ones_like(u))
    cube[:, :, 50:66] = np.nan
    out = psf.psf_flux_series(cube, n_segments=12)
    assert np.isnan(out['flux']).any()
    ok = out['cover'] > 0.9
    got = np.nanmean(out['flux'][ok], axis=1)
    assert np.all(np.abs(got/np.median(got) - 1) < 0.08)

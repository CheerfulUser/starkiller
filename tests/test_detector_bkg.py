"""Tests for the MUSE detector block background correction."""
import numpy as np
import pytest

from starkiller import detector_bkg as db
from starkiller.trail_psf import create_psf


def _fake_cube(rng, theta=0.0, n_wave=40, shape=(315, 306), amp=0.6, noise=1.0):
    """Cube with a 24 x 4 block pattern whose offsets drift with wavelength."""
    labels = db._labels(shape, theta, -152.0, 12.6, -148.0, 74.0, 'stack')
    nlab = labels.max() + 1
    blue = rng.normal(0, amp, nlab)
    red = rng.normal(0, amp, nlab)
    frac = np.linspace(0, 1, n_wave)[:, None]
    offsets = (1 - frac) * blue + frac * red
    cube = offsets[:, labels] + rng.normal(0, noise, (n_wave,) + shape) + 5.0
    yy, xx = np.indices(shape)
    star = 200 * np.exp(-0.5 * ((xx - 100) ** 2 + (yy - 200) ** 2) / 3**2)
    return cube + star, labels, offsets


def test_find_blocks_recovers_grid_and_orientation():
    rng = np.random.default_rng(0)
    for theta in [0.0, 90.0]:
        cube, truth, _ = _fake_cube(rng, theta=theta)
        labels, info = db.find_blocks(np.mean(cube, axis=0), posang=0.0)
        assert info['theta'] == theta
        assert info['explained'] > 0.7
        assert abs(info['p_pitch'] - 12.6) < 0.1
        assert abs(info['q_pitch'] - 74.0) < 1.5


@pytest.mark.parametrize('method', ['edges', 'median'])
def test_correct_cube_removes_pattern_and_keeps_sources(method):
    rng = np.random.default_rng(1)
    cube, truth, offsets = _fake_cube(rng)
    fixed, info = db.correct_cube(cube, method=method)
    assert info['applied']
    flat = truth.ravel()
    ids, counts = np.unique(flat, return_counts=True)
    ids = ids[counts > 400]  # skip slivers at the field edge
    for i in [2, 20, 37]:
        before = np.array([np.median(cube[i].ravel()[flat == l]) for l in ids])
        after = np.array([np.median(fixed[i].ravel()[flat == l]) for l in ids])
        assert np.std(after) < (0.65 if method == 'edges' else 0.4) * np.std(before)
    # the star keeps its flux
    assert abs(fixed[:, 190:211, 90:111].sum() / cube[:, 190:211, 90:111].sum() - 1) < 0.02


def test_correct_cube_leaves_unpatterned_cube_alone():
    rng = np.random.default_rng(2)
    cube = rng.normal(0, 1, (20, 315, 306))
    fixed, info = db.correct_cube(cube)
    assert not info['applied']
    assert fixed is cube


def test_block_backgrounds_in_photometry():
    rng = np.random.default_rng(3)
    psf = create_psf(81, 81, 40, 150, stddev=3)
    psf.generate_line_psf()
    labels = (np.indices((81, 81))[1] // 13).astype(int)
    steps = rng.normal(0, 2, labels.max() + 1)
    flux = rng.uniform(4000, 6000, 12)
    cube = psf.longpsf[None] * flux[:, None, None] + steps[labels][None] + rng.normal(0, 0.05, (12, 81, 81))
    plain, _ = psf.psf_flux_cube(cube)
    blocked, _ = psf.psf_flux_cube(cube, labels=labels)
    assert np.abs(blocked / flux - 1).max() < 0.005
    assert np.abs(blocked / flux - 1).max() < 0.2 * np.abs(plain / flux - 1).max()
    assert psf.block_background.shape == (12, labels.max() + 1)
    assert np.allclose(psf.block_background[0], steps, atol=0.05)


def test_edges_method_preserves_extended_emission():
    """A coma filling every block must survive the correction."""
    rng = np.random.default_rng(4)
    cube, truth, offsets = _fake_cube(rng, n_wave=20, amp=0.4, noise=0.3)
    yy, xx = np.indices(cube.shape[1:])
    rho = np.hypot(xx - 150, yy - 160)
    coma = 300.0 / (rho + 8.0)          # ~1/rho, 2-37 counts across the field
    cube = cube + coma
    pattern = offsets[:, truth]
    sky = np.zeros(cube.shape[1:], bool)
    err = {}
    for method in ['edges', 'median']:
        fixed, info = db.correct_cube(cube, method=method)
        assert info['applied']
        removed = cube - fixed            # what the correction took out
        good = ~info['mask']
        # anything removed beyond the true pattern is lost source flux
        lost = (removed - pattern)[:, good]
        err[method] = np.sqrt(np.mean((lost - lost.mean()) ** 2))
    assert err['edges'] < 0.25
    assert err['edges'] < 0.5 * err['median']

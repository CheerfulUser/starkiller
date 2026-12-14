"""Tests for the trailed PSF: line rendering, cube photometry and trail-profile fitting."""
import numpy as np
import pytest
from scipy.special import erf

from starkiller.trail_psf import create_psf, scintillation_sigma


def analytic_trail(ny, nx, x0, y0, angle, length, sigma, weight_func, n=2000):
    """Independent render: pixel-integrated Gaussians summed along the line."""
    u = (np.arange(n) + 0.5) / n
    s = (u - 0.5) * length
    a = np.radians(angle)
    xs = x0 + s * np.cos(a)
    ys = y0 + s * np.sin(a)
    w = weight_func(u)
    xe = np.arange(nx + 1)
    ye = np.arange(ny + 1)
    px = np.diff(0.5 * erf((xe[None, :] - xs[:, None]) / (np.sqrt(2) * sigma)), axis=1)
    py = np.diff(0.5 * erf((ye[None, :] - ys[:, None]) / (np.sqrt(2) * sigma)), axis=1)
    return np.einsum('k,ky,kx->yx', w, py, px) / w.sum()


@pytest.mark.parametrize("angle", [0, 30, 90, 135, -60])
def test_line_psf_matches_analytic_at_any_angle(angle):
    psf = create_psf(51, 51, angle, 20, stddev=2)
    psf.generate_line_psf()
    truth = analytic_trail(51, 51, 25.5, 25.5, angle, 20, 2, np.ones_like)
    assert np.abs(psf.longpsf - truth).sum() < 0.05


def test_basis_sums_to_line_psf():
    psf = create_psf(61, 41, 25, 25, stddev=2)
    psf.generate_line_psf()
    basis = psf._trail_basis(np.linspace(0, 1, 7)).sum(axis=0)
    assert np.allclose(basis / basis.sum(), psf.longpsf, atol=1e-6)


def test_psf_flux_cube_matches_per_slice():
    rng = np.random.default_rng(0)
    psf = create_psf(41, 31, 20, 15, stddev=2)
    psf.source_x, psf.source_y = 0.3, -0.4
    psf.generate_line_psf(shiftx=0.3, shifty=-0.4)
    cube = psf.longpsf[None] * rng.uniform(50, 100, 20)[:, None, None]
    cube = cube + rng.normal(0, 0.01, cube.shape) + 3
    cube[5, 10:15, 10:15] = np.nan
    loop = np.array([psf.psf_flux(im)[0] for im in cube])
    flux, residual = psf.psf_flux_cube(cube)
    assert np.allclose(flux, loop, rtol=1e-9)
    assert residual.shape == cube.shape


def _modulated_stamps(rng, weight_func, n=3, ny=41, nx=61, angle=25, length=30, sigma=1.8):
    stamps = []
    for flux in 10 ** rng.uniform(4.5, 5.5, n):
        im = analytic_trail(ny, nx, nx / 2, ny / 2, angle, length, sigma, weight_func) * flux
        stamps.append(rng.poisson(im + 50) - 50.0)
    return np.array(stamps)


def test_trail_weights_recover_modulation():
    rng = np.random.default_rng(1)
    wf = lambda u: 1 + 0.4 * np.sin(9 * u)
    stamps = _modulated_stamps(rng, wf)
    truth = analytic_trail(41, 61, 30.5, 20.5, 25, 30, 1.8, wf)
    psf = create_psf(61, 41, 25, 30, stddev=1.8)
    psf.generate_line_psf()
    err_uniform = np.abs(psf.longpsf - truth).sum()
    psf.fit_trail_weights(stamps, fit_pos=False)
    err_fit = np.abs(psf.longpsf - truth).sum()
    assert err_fit < 0.3 * err_uniform
    assert np.isclose(psf.trail_weights.mean(), 1)


def test_trail_weights_stay_uniform_without_modulation():
    rng = np.random.default_rng(2)
    stamps = _modulated_stamps(rng, np.ones_like)
    psf = create_psf(61, 41, 25, 30, stddev=1.8)
    psf.fit_trail_weights(stamps, fit_pos=False)
    assert np.abs(psf.trail_weights - 1).max() < 0.05


def test_smooth_prior_and_clear():
    rng = np.random.default_rng(3)
    wf = lambda u: 0.5 + u
    stamps = _modulated_stamps(rng, wf, n=1)
    psf = create_psf(61, 41, 25, 30, stddev=1.8)
    w = psf.fit_trail_weights(stamps[0], prior='smooth', fit_pos=False)
    assert w[-1] > 1.5 * w[0]
    psf.clear_trail_weights()
    assert psf.trail_weights is None


def test_scintillation_sigma_scaling():
    base = scintillation_sigma(1.0, 10.0)
    assert np.isclose(scintillation_sigma(1.0, 40.0), base / 2)
    assert scintillation_sigma(8.0, 10.0) < base
    assert scintillation_sigma(1.0, 10.0, airmass=2.0) > base


def _streak(ny, nx, angle, length, sigma, radius, eps=0.14, offset=0.0, slope=0.0, rep=5, pad=20):
    """Independent render of a (possibly defocused) streak by brute-force supersampling."""
    from scipy.ndimage import gaussian_filter
    # render on a padded canvas so the blur has no edge effects inside the stamp
    yy, xx = (np.indices(((ny + 2 * pad) * rep, (nx + 2 * pad) * rep)) + 0.5) / rep - pad
    a = np.radians(angle)
    dx = xx - nx / 2
    dy = yy - ny / 2
    u = dx * np.cos(a) + dy * np.sin(a)
    v = -dx * np.sin(a) + dy * np.cos(a) - offset
    if radius > 0:
        chord = 2 * np.sqrt(np.clip(radius**2 - v**2, 0, None)) - 2 * np.sqrt(np.clip((eps * radius) ** 2 - v**2, 0, None))
    else:
        chord = (np.abs(v) < 0.5 / rep).astype(float)
    im = chord * (np.abs(u) < length / 2) * (1 + slope * u / length)
    im = gaussian_filter(im, sigma * rep)
    im = im.reshape(ny + 2 * pad, rep, nx + 2 * pad, rep).sum(axis=(1, 3))[pad:-pad, pad:-pad]
    return im / im.sum()


def test_cross_profile_recovers_defocus():
    rng = np.random.default_rng(4)
    truth = _streak(121, 121, 40, 300, 1.5, 6.0, offset=0.7)
    im = truth * 5e5 + rng.normal(0, 1, truth.shape) + 10
    psf = create_psf(121, 121, 40, 300, stddev=2)
    psf.generate_line_psf()
    gauss_flux, gauss_res = psf.psf_flux_cube(im[None])
    fit = psf.fit_cross_profile(im)
    assert fit['profile'] == 'defocus'
    assert abs(fit['defocus_radius'] - 6.0) < 0.3
    assert abs(fit['stddev'] - 1.5) < 0.3
    assert abs(fit['offset'] - 0.7) < 0.15
    flux, res = psf.psf_flux_cube(im[None])
    assert np.nanstd(res) < 0.3 * np.nanstd(gauss_res)


def test_cross_profile_keeps_gaussian_for_focused_streak():
    rng = np.random.default_rng(5)
    truth = _streak(121, 121, 40, 300, 2.5, 0.0)
    im = truth * 5e5 + rng.normal(0, 1, truth.shape) + 10
    psf = create_psf(121, 121, 40, 300, stddev=1.5)
    fit = psf.fit_cross_profile(im)
    assert fit['profile'] == 'gaussian'
    assert abs(fit['stddev'] - 2.5) < 0.15
    assert abs(fit['angle_correction']) < 0.05


def test_cross_profile_corrects_angle():
    rng = np.random.default_rng(6)
    truth = _streak(121, 121, 40.8, 300, 2.5, 0.0, offset=-0.5)
    im = truth * 5e5 + rng.normal(0, 1, truth.shape) + 10
    psf = create_psf(121, 121, 40, 300, stddev=2)
    fit = psf.fit_cross_profile(im)
    assert abs(psf.angle - 40.8) < 0.05
    assert abs(fit['offset'] + 0.5) < 0.1


def _wiggly(ny, nx, angle, sigma, offset, amp, rep=5, pad=20):
    """Streak whose centre wanders about a straight line."""
    from scipy.ndimage import gaussian_filter
    yy, xx = (np.indices(((ny + 2 * pad) * rep, (nx + 2 * pad) * rep)) + 0.5) / rep - pad
    a = np.radians(angle)
    dx = xx - nx / 2
    dy = yy - ny / 2
    u = dx * np.cos(a) + dy * np.sin(a)
    v = -dx * np.sin(a) + dy * np.cos(a) - offset - amp * np.sin(u / 18.0)
    im = gaussian_filter((np.abs(v) < 0.5 / rep).astype(float), sigma * rep)
    return im.reshape(ny + 2 * pad, rep, nx + 2 * pad, rep).sum(axis=(1, 3))[pad:-pad, pad:-pad]


def _fit_resid(psf, im):
    psf.generate_line_psf(shiftx=psf.source_x, shifty=psf.source_y)
    A = np.c_[psf.longpsf.ravel(), np.ones(im.size)]
    return np.std(im.ravel() - A @ np.linalg.lstsq(A, im.ravel(), rcond=None)[0])


def test_wander_follows_wiggly_streak():
    rng = np.random.default_rng(0)
    truth = _wiggly(81, 201, 12, 2.5, 0.6, 1.0)
    im = truth / truth.max() * 100 + rng.normal(0, 1, truth.shape) + 3
    psf = create_psf(201, 81, 12, 400, stddev=2.0)
    psf.fit_cross_profile(im)
    straight = _fit_resid(psf, im)
    assert psf.fit_wander(im) is not None
    psf.fit_cross_profile(im, angle_bound=0)
    assert _fit_resid(psf, im) < 0.5 * straight
    assert 1.5 < np.ptp(psf.wander_offsets) < 3.0
    assert psf.stddev == pytest.approx(2.5, abs=0.15)


def test_wander_leaves_straight_streak_straight():
    rng = np.random.default_rng(1)
    truth = _wiggly(81, 201, 12, 2.5, 0.6, 0.0)
    im = truth / truth.max() * 100 + rng.normal(0, 1, truth.shape) + 3
    psf = create_psf(201, 81, 12, 400, stddev=2.0)
    psf.fit_cross_profile(im)
    psf.fit_wander(im)
    assert np.ptp(psf.wander_offsets) < 0.4


def test_masked_gap_does_not_break_fits():
    """NaNs over part of the streak (a masked star) leave the fits well behaved."""
    rng = np.random.default_rng(2)
    truth = _wiggly(81, 201, 12, 2.5, 0.0, 0.0)
    im = truth / truth.max() * 100 + rng.normal(0, 1, truth.shape) + 3
    yy, xx = np.indices(im.shape)
    im[(xx - 110) ** 2 + (yy - 42) ** 2 < 12**2] = np.nan
    psf = create_psf(201, 81, 12, 400, stddev=2.0)
    psf.fit_cross_profile(im)
    psf.fit_wander(im)
    assert np.all(np.abs(psf.wander_offsets) < 1.0)
    w = psf.fit_trail_weights(im, prior="smooth", offsets=[[psf.source_x, psf.source_y]])
    assert psf.trail_hidden.any()
    vis = np.where(~psf.trail_hidden)[0]
    inside = np.arange(vis[2], vis[-2])  # away from the ends of the stamp
    ref = np.median(w[inside])
    assert np.all(np.abs(w[inside] / ref - 1) < 0.1)
    # the nodes under the mask sit level with their neighbours rather than dipping
    under = inside[psf.trail_hidden[inside]]
    assert len(under) > 0
    assert np.all(np.abs(w[under] / ref - 1) < 0.05)


def _chromatic_cube(profile='gaussian', power=-0.25, n=24, size=121, seed=0):
    """Streak with the same flux at every wavelength but a width that shrinks to the red."""
    lam = np.linspace(4800, 9300, n)
    rng = np.random.default_rng(seed)
    cube = []
    for l in lam:
        p = create_psf(x=size, y=size, angle=20.0, length=size*1.5, stddev=1.8*(l/lam.mean())**power,
                       alpha=3.0*(l/lam.mean())**power, psf_profile=profile)
        p.generate_line_psf()
        cube.append(p.longpsf/p.longpsf.sum()*5000.0 + 2.0 + rng.normal(0, 0.05, p.longpsf.shape))
    psf = create_psf(x=size, y=size, angle=20.0, length=size*1.5, stddev=1.8, alpha=3.0, psf_profile=profile)
    psf.generate_line_psf()
    return psf, np.array(cube), lam


@pytest.mark.parametrize("profile", ['gaussian', 'moffat'])
def test_fixed_width_tilts_the_spectrum_and_width_trend_removes_it(profile):
    psf, cube, lam = _chromatic_cube(profile)
    flat, _ = psf.psf_flux_cube(cube)
    tilt_fixed = np.mean(flat[-4:])/np.mean(flat[:4])
    assert tilt_fixed > 1.04                      # the bias being fixed
    scale = psf.fit_width_trend(cube, lam)
    assert -0.35 < psf.width_trend['power'] < -0.15
    flux, res = psf.psf_flux_cube(cube, width_scale=scale)
    assert abs(np.mean(flux[-4:])/np.mean(flux[:4]) - 1) < 0.015
    assert res.shape == cube.shape
    assert np.nanstd(res[0] - np.nanmedian(res[0])) < 0.2


def test_width_trend_leaves_an_achromatic_streak_alone():
    psf, cube, lam = _chromatic_cube(power=0.0)
    scale = psf.fit_width_trend(cube, lam)
    assert np.all(np.abs(scale - 1) < 0.02)
    a, _ = psf.psf_flux_cube(cube); b, _ = psf.psf_flux_cube(cube, width_scale=scale)
    assert np.allclose(a, b, rtol=0.01)

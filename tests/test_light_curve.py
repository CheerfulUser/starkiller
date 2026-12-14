import numpy as np
np.alltrue = np.all
import pytest
from starkiller.trail_psf import create_psf


def _streak(angle, bright, noise=0.5, seed=0, size=141, flux=4000.0, sigma=2.0):
    psf = create_psf(x=size, y=size, angle=angle, length=size*1.6, stddev=sigma, psf_profile='gaussian')
    psf.generate_line_psf()
    nodes = np.linspace(0, 1, 901)          # much finer than the fit, so the truth is continuous
    hats = psf._trail_basis(nodes)
    img = np.tensordot(bright(nodes), hats, axes=1)
    img *= flux/np.tensordot(np.ones(len(nodes)), hats, axes=1).sum()
    rng = np.random.default_rng(seed)
    return psf, img + 3.0 + rng.normal(0, noise, img.shape)


def _truth(lc, bright):
    return bright(lc['nodes'])


def test_flat_streak_gives_flat_light_curve():
    psf, img = _streak(0.0, lambda u: np.ones_like(u))
    lc = psf.fit_light_curve(img)
    ok = lc['cover'] > 0.9
    w = lc['white'][ok]
    assert np.std(w)/np.mean(w) < 0.01
    # no alternation between neighbouring nodes
    assert np.corrcoef(np.diff(w)[:-1], np.diff(w)[1:])[0, 1] > -0.3


@pytest.mark.parametrize("angle", [0.0, 35.0, 80.0])
def test_recovers_structure_wider_than_psf(angle):
    bright = lambda u: 1 + 0.5*np.sin(2*np.pi*u*6) + 0.8*np.exp(-0.5*((u-0.52)/0.02)**2)
    psf, img = _streak(angle, bright, noise=0.3)
    lc = psf.fit_light_curve(img)
    ok = lc['cover'] > 0.9
    got = lc['white'][ok]/np.mean(lc['white'][ok]); tr = _truth(lc, bright)[ok]; tr = tr/np.mean(tr)
    assert np.sqrt(np.mean((got-tr)**2)) < 0.04


def test_sharper_than_blurred_profile():
    """A glint narrower than the PSF: the fit must come out narrower than the streak itself looks."""
    width = 0.006                                   # 1.35 px sigma along a 226 px track; PSF sigma is 2 px
    bright = lambda u: 1 + 3*np.exp(-0.5*((u-0.5)/width)**2)
    psf, img = _streak(0.0, bright, noise=0.1, flux=20000.0)
    lc = psf.fit_light_curve(img, min_resolution=0.3)      # exact PSF here, so allow deconvolution
    ok = lc['cover'] > 0.9
    pos = lc['position'][ok]; got = lc['white'][ok]/np.median(lc['white'][ok]) - 1
    def fwhm(x, v):
        k = np.argmax(v); a = np.where(v >= 0.5*v[k])[0]
        return x[a.max()] - x[a.min()]
    # the streak's own along-track profile, which is the light curve blurred by the PSF
    row = img[img.shape[0]//2] - 3.0; row = row/np.median(row) - 1
    assert fwhm(pos, got) < 0.85*fwhm(np.arange(len(row)).astype(float), row)


def test_errors_match_scatter():
    bright = lambda u: 1 + 0.3*np.sin(2*np.pi*u*3)
    res = []
    for seed in range(12):
        psf, img = _streak(20.0, bright, seed=seed)
        lc = psf.fit_light_curve(img, smooth=1.0)
        res.append(lc['white'])
        err = lc['white_err']
    res = np.array(res); ok = lc['cover'] > 0.9
    ratio = np.std(res[:, ok], axis=0)/err[ok]
    assert 0.6 < np.median(ratio) < 1.5


def test_per_wavelength_light_curves():
    bright = lambda u: 1 + 0.5*np.sin(2*np.pi*u*4)
    cube = []
    for k, f in enumerate([4000.0, 2000.0, 500.0]):
        psf, img = _streak(15.0, bright, seed=k, flux=f)
        cube.append(img)
    lc = psf.fit_light_curve(np.array(cube))
    ok = lc['cover'] > 0.9
    tr = _truth(lc, bright)[ok]; tr = tr/np.mean(tr)
    for i, tol in enumerate([0.04, 0.06, 0.15]):
        got = lc['flux'][i, ok]/np.mean(lc['flux'][i, ok])
        assert np.sqrt(np.mean((got-tr)**2)) < tol


def _moffat_streak(angle, bright, noise=0.3, seed=0, size=141, flux=20000.0):
    """Streak made with a Moffat PSF (broad wings), which a Gaussian cannot match."""
    true = create_psf(x=size, y=size, angle=angle, length=size*1.6, alpha=3.0, beta=2.5, psf_profile='moffat')
    true.generate_line_psf()
    nodes = np.linspace(0, 1, 901)
    hats = true._trail_basis(nodes)
    img = np.tensordot(bright(nodes), hats, axes=1)
    img *= flux/np.tensordot(np.ones(len(nodes)), hats, axes=1).sum()
    rng = np.random.default_rng(seed)
    fit = create_psf(x=size, y=size, angle=angle, length=size*1.6, stddev=1.6, psf_profile='gaussian')
    fit.generate_line_psf()
    return fit, img + 3.0 + rng.normal(0, noise, img.shape)


@pytest.mark.parametrize("angle", [0.0, 35.0])
def test_psf_from_streak_matches_non_gaussian_streak(angle):
    bright = lambda u: 1 + 0.4*np.sin(2*np.pi*u*5)
    psf, img = _moffat_streak(angle, bright)
    before = psf.fit_light_curve(img)
    r0 = np.nanstd(before['residual'])
    psf.fit_empirical_psf(img)
    after = psf.fit_light_curve(img)
    r1 = np.nanstd(after['residual'])
    assert r1 < 0.5*r0                 # the wings are now in the model
    assert r1 < 1.5*0.3                # and the residual is down to the noise
    assert abs(psf.fwhm() - 2*3.0*np.sqrt(2**(1/2.5)-1)) < 0.5
    ok = after['cover'] > 0.9
    got = after['white'][ok]/np.mean(after['white'][ok]); tr = bright(after['nodes'])[ok]; tr = tr/np.mean(tr)
    assert np.sqrt(np.mean((got-tr)**2)) < 0.03


def test_positive_solution_needs_no_smoothing():
    bright = lambda u: 1 + 0.5*np.sin(2*np.pi*u*6) + 0.8*np.exp(-0.5*((u-0.52)/0.02)**2)
    psf, img = _streak(20.0, bright, noise=0.3)
    free = psf.fit_light_curve(img, smooth=0.0, min_resolution=0)
    pos = psf.fit_light_curve(img, positive=True)
    ok = pos['cover'] > 0.9
    assert np.all(pos['white'][ok] >= 0)
    tr = bright(pos['nodes'])[ok]; tr = tr/np.mean(tr)
    e_free = np.sqrt(np.mean((free['white'][ok]/np.mean(free['white'][ok]) - tr)**2))
    e_pos = np.sqrt(np.mean((pos['white'][ok]/np.mean(pos['white'][ok]) - tr)**2))
    assert e_pos <= e_free            # never worse than the unconstrained solution
    # light is conserved: the mean matches a well-conditioned fit at one PSF width
    coarse = psf.fit_light_curve(img, smooth=0.0, min_resolution=0, node_spacing=psf.fwhm())
    okc = coarse['cover'] > 0.9
    assert abs(np.mean(pos['white'][ok])/np.mean(coarse['white'][okc]) - 1) < 0.02
    print('rms error vs truth: unconstrained %.2f, non-negative %.2f' % (e_free, e_pos))

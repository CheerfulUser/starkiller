import numpy as np
np.alltrue = np.all
import pytest
from starkiller.trail_psf import create_psf
from starkiller.streak_variability import check_variability, measure_floor, section_contamination

LAM = np.linspace(4800, 9300, 8)


def _series(bright, colour=None, seed=0, noise=0.4, size=161, flux=6000.0, calib=0.0):
    psf = create_psf(x=size, y=size, angle=15.0, length=size*1.5, stddev=1.7, psf_profile='gaussian')
    psf.generate_line_psf()
    nodes = np.linspace(0, 1, 241)
    hats = psf._trail_basis(nodes)
    rng = np.random.default_rng(seed)
    cube = []
    for k in range(len(LAM)):
        w = bright(nodes)*(1.0 if colour is None else colour(nodes, (LAM[k]-LAM.mean())/np.ptp(LAM)))
        img = np.tensordot(w, hats, axes=1)
        cube.append(img)
    cube = np.array(cube); cube *= flux/np.tensordot(np.ones(len(nodes)), hats, axes=1).sum()
    if calib:
        # column-to-column calibration errors, as between the slices of an IFU
        cube = cube*(1 + calib*rng.normal(size=size))[None, None, :]
    cube = cube + 3.0 + rng.normal(0, noise, cube.shape)
    return psf.psf_flux_series(cube, segment_length=12.5)


@pytest.mark.parametrize("seed", range(6))
def test_steady_streak_raises_nothing(seed):
    res = check_variability(_series(lambda u: np.ones_like(u), seed=seed, calib=0.01), LAM)
    assert not res['variable'], res['summary']


def test_brightening_is_found():
    res = check_variability(_series(lambda u: 0.8 + 0.4*u), LAM)
    assert 'trend' in res['brightness']['flags']
    assert res['brightness']['trend']['change'] > 0.15
    assert res['colour']['flags'] == []          # brighter, but the same colour


def test_glint_is_found():
    res = check_variability(_series(lambda u: 1 + 0.6*np.exp(-0.5*((u-0.45)/0.03)**2)), LAM)
    assert 'glint' in res['brightness']['flags']
    assert res['colour']['flags'] == []


def test_tumbling_is_found():
    res = check_variability(_series(lambda u: 1 + 0.25*np.sin(2*np.pi*u*3)), LAM)
    assert 'variable' in res['brightness']['flags']


def test_colour_change_is_found_without_brightness_change():
    res = check_variability(_series(lambda u: np.ones_like(u), colour=lambda u, l: 1 + 0.5*l*(u-0.5)), LAM)
    assert 'trend' in res['colour']['flags']
    assert res['brightness']['flags'] == []


def test_small_changes_are_not_claimed():
    # a 2% drift is below what the calibration supports
    res = check_variability(_series(lambda u: 0.99 + 0.02*u, calib=0.01), LAM)
    assert not res['variable'], res['summary']


def test_faint_streak_is_not_tested():
    ser = _series(lambda u: 1 + 0.6*np.exp(-0.5*((u-0.45)/0.03)**2))
    res = check_variability(ser, LAM, contrast=4.0)
    assert not res['testable'] and not res['variable']
    assert 'too faint' in res['summary']
    assert 'glint' in res['brightness']['untested_flags']     # still measured
    assert check_variability(ser, LAM, contrast=30.0)['variable']


def test_shared_scatter_sets_the_floor():
    # every streak carries the same 8% section scatter: the instrument's, not theirs
    rng = np.random.default_rng(3)
    def fake(extra=None):
        n = 20; f = 1 + 0.08*rng.normal(size=n)
        if extra is not None: f = f*extra(np.linspace(0, 1, n))
        flux = f[:, None]*np.ones((n, 8)); pos = np.linspace(-120, 120, n)
        return dict(flux=flux, flux_err=0.002*np.ones_like(flux), position=pos)
    sers = [fake(), fake(), fake(), fake(lambda u: 0.7 + 0.6*u)]
    first = [check_variability(s, LAM, contrast=30.0) for s in sers]
    assert sum(r['variable'] for r in first) >= 3               # default floor is too low here
    fl = measure_floor(first)
    assert 0.05 < fl[0] < 0.12
    second = [check_variability(s, LAM, contrast=30.0, floor=fl[0], colour_floor=fl[1]) for s in sers]
    assert [r['variable'] for r in second] == [False, False, False, True]
    assert measure_floor(first[:2]) is None


def _cube_with_star(star=True, seed=0, size=161):
    psf = create_psf(x=size, y=size, angle=15.0, length=size*1.5, stddev=1.7, psf_profile='gaussian')
    psf.generate_line_psf()
    img = psf._trail_basis(np.linspace(0, 1, 241)).sum(axis=0)
    img = img/img.sum()*6000.0
    yy, xx = np.indices((size, size))
    rng = np.random.default_rng(seed)
    cube = []
    for k in range(len(LAM)):
        im = img.copy()
        if star:   # a red star 2.5 px off the centre line
            x0 = 95.0; y0 = size/2 + np.tan(np.radians(15.0))*(x0 - size/2) + 2.5
            im += (20.0 if k >= len(LAM)//2 else 4.0)*np.exp(-0.5*((xx-x0)**2 + (yy-y0)**2)/1.7**2)
        cube.append(im + 3.0 + rng.normal(0, 0.4, im.shape))
    cube = np.array(cube)
    ser = dict(psf.psf_flux_series(cube, segment_length=12.5))
    ser['contamination'] = section_contamination(cube, ser['x'] - 0.5, ser['y'] - 0.5, ser['position'], LAM)
    return ser


def test_star_under_the_streak_is_left_out():
    ser = _cube_with_star()
    res = check_variability(ser, LAM)
    assert 1 <= len(res['contaminated']) <= 2
    k = res['contaminated'][0]
    assert abs(ser['x'][k] - 0.5 - 95) < 13                      # the section holding the star
    assert ser['contamination'][k, 1] > 3*abs(ser['contamination'][k, 0])   # and it is red
    assert not res['variable'], res['summary']
    # without the measure the star reads as a colour change
    bare = {key: val for key, val in ser.items() if key != 'contamination'}
    assert check_variability(bare, LAM)['variable']


def test_clean_streak_loses_no_sections():
    res = check_variability(_cube_with_star(star=False), LAM)
    assert len(res['contaminated']) == 0 and not res['variable']


def test_real_glint_is_not_removed_as_contamination():
    # a glint is on the centre line and the same colour as the streak, but it is
    # also "not a smooth streak": make sure a strong one is still reported
    ser = _series(lambda u: 1 + 0.6*np.exp(-0.5*((u-0.45)/0.03)**2))
    assert 'contamination' not in ser
    assert 'glint' in check_variability(ser, LAM)['brightness']['flags']

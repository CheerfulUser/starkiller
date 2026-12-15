"""Median Radon streak detection."""

import numpy as np
import pytest

from starkiller.streak_detect import find_streaks, streak_coefficients


def _field(streaks, seed=0, n=240, stars=25, galaxy=True, bands=True):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((n, n))
    im = rng.normal(0, 1.0, (n, n)) + 20
    for ang, c, peak, sig in streaks:
        m = np.tan(np.radians(ang))
        v = (yy - (m * xx + c)) / np.sqrt(1 + m * m)
        im += peak * np.exp(-0.5 * (v / sig) ** 2)
    for _ in range(stars):
        x, y = rng.uniform(0, n, 2)
        im += 10 ** rng.uniform(0.3, 2.5) * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 1.8**2)
    if galaxy:
        im += 30 * np.exp(-np.sqrt(((xx - 140) / 35.0) ** 2 + ((yy - 100) / 22.0) ** 2))
    if bands:
        im += np.repeat(rng.normal(0, 0.4, 24), 13)[:n][None, :] + np.repeat(rng.normal(0, 0.3, 4), 75)[:n][:, None]
    return im


def _matched(found, ang, c, n=240):
    y_mid = np.tan(np.radians(ang)) * n / 2 + c
    return [s for s in found if abs(s["angle"] - ang) < 0.6 and abs(s["m"] * n / 2 + s["c"] - y_mid) < 3]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_false_streaks_in_busy_field(seed):
    assert find_streaks(_field([], seed=seed)) == []


@pytest.mark.parametrize("ang,c", [(25, 40), (-40, 220), (80, -560), (0.3, 120)])
def test_faint_streak_found(ang, c):
    """One sigma per pixel at peak: invisible to a pixel threshold, clear along the line."""
    found = find_streaks(_field([(ang, c, 1.3, 2.5)], seed=3))
    assert len(found) == 1
    assert len(_matched(found, ang, c)) == 1


def test_parallel_train_is_separated():
    truth = [(-0.3, 60, 6, 2.2), (-0.3, 72, 3, 2.2), (-0.3, 84, 6, 2.2), (-0.3, 96, 2, 2.2)]
    found = find_streaks(_field(truth, seed=4))
    assert len(found) == 4
    assert all(len(_matched(found, a, c)) == 1 for a, c, _, _ in truth)


def test_crossing_streaks():
    truth = [(30, 30, 1.5, 2.5), (-20, 160, 1.5, 2.5)]
    found = find_streaks(_field(truth, seed=5))
    assert len(found) == 2
    assert streak_coefficients(found).shape == (2, 2)


def test_angle_is_accurate_for_bright_streak():
    found = find_streaks(_field([(25, 40, 25, 2.5)], seed=6, stars=0, galaxy=False, bands=False))
    assert found[0]["angle"] == pytest.approx(25, abs=0.3)


def test_line_emission_rejected_with_cube():
    """A streak present in only one part of the spectrum is not reflected sunlight."""
    base = _field([], seed=7)
    line = _field([(25, 40, 6, 2.5)], seed=7) - base
    cube = np.array([base + (line * 4 if k == 0 else 0) for k in range(4)])
    cube += np.random.default_rng(8).normal(0, 1, cube.shape)
    white = cube.mean(axis=0)
    assert len(find_streaks(white)) == 1
    assert find_streaks(white, cube=cube) == []


def _rotated_field(angle, n=300, side=200):
    """Blank square field of view turned by `angle` degrees, NaN outside."""
    y, x = np.mgrid[:n, :n] - n/2.0; a = np.radians(angle)
    u = x*np.cos(a) + y*np.sin(a); v = -x*np.sin(a) + y*np.cos(a)
    img = np.zeros((n, n)); img[(np.abs(u) > side/2) | (np.abs(v) > side/2)] = np.nan
    return img


@pytest.mark.parametrize('angle', [0.0, 12.0, 30.0, 45.0, 77.0])
def test_field_angle_from_outline(angle):
    from starkiller.streak_detect import field_angle
    got = field_angle(_rotated_field(angle))
    assert abs((got - angle + 45) % 90 - 45) < 1.0


def test_saturated_band_found_and_galaxy_ignored():
    from starkiller.streak_detect import saturated_bands
    n = 300; y, x = np.mgrid[:n, :n].astype(float); img = np.full((n, n), 0.1)
    m, c = 0.4, 60.0; img[np.abs(y - m*x - c)/np.hypot(m, 1) < 9] = 1.0          # 18 px wide band right across the field
    img[((x - 150)/60)**2 + ((y - 230)/8)**2 < 1] = 1.0                           # saturated edge-on galaxy that stops inside the field
    found = saturated_bands(img)
    assert len(found) == 1
    assert abs(found[0]['m'] - m) < 0.02 and abs(found[0]['c'] - c) < 3 and 15 < found[0]['width'] < 21


def test_streak_length_on_valid_pixels():
    from starkiller.streak_detect import streak_length
    valid = np.zeros((200, 300), bool); valid[:, 50:250] = True
    on, in_frame = streak_length(valid, 0.0, 100.0)
    assert abs(on - 200) < 1.5 and abs(in_frame - 299) < 1.5
    on, _ = streak_length(valid, 1.0, 0.0)                                        # diagonal: the frame is 200 high, the valid part 150 wide from x=50
    assert abs(on - 150*np.sqrt(2)) < 2


def test_east_west_streak_kept_and_seam_rejected_by_profile():
    """Along a slicer direction the profile decides: a faint streak with the same ridge all the way along is kept,
    a sharp line whose height changes from one stack to the next is not."""
    rng = np.random.default_rng(3); n = 240; y, x = np.mgrid[:n, :n].astype(float)
    img = rng.normal(0, 1, (n, n))
    img += 2.0*np.exp(-0.5*((y - 150.0)/1.6)**2)                                  # real: horizontal, seeing-wide, constant
    seam = np.zeros((n, n)); seam[60, :] = 1.0; seam *= np.repeat([6.0, 1.5, 5.0, 0.8], n//4)[None, :]
    img += seam                                                                   # seam: one pixel wide, different in each quarter
    found = find_streaks(img, grid_angle=0.0)
    cs = [f['c'] for f in found if abs(f['angle']) < 1]
    assert any(abs(c - 150) < 2 for c in cs)
    assert not any(abs(c - 60) < 2 for c in cs)


def test_saturated_rim_of_field_ignored():
    from starkiller.streak_detect import saturated_bands
    img = _rotated_field(12.0) + 0.1; valid = np.isfinite(img)
    from scipy.ndimage import binary_erosion
    rim = valid & ~binary_erosion(valid, iterations=3); y, x = np.mgrid[:300, :300]
    img[rim & (x < 150) & (y > 80) & (y < 220)] = 1.0                              # one edge of the field is saturated
    assert saturated_bands(img) == []


def test_streak_that_stops_inside_the_field_is_kept_and_a_disc_is_not():
    """A streak that ends part way across (exposure ended, or the object went into shadow) is kept;
    an edge-on galaxy disc, bright in the middle and fading both ways, is not."""
    rng = np.random.default_rng(5); n = 240; y, x = np.mgrid[:n, :n].astype(float)
    img = rng.normal(0, 1, (n, n)); m = 0.3
    d = (y - m*x - 60)/np.hypot(m, 1); img += 6.0*np.exp(-0.5*(d/1.7)**2)*(x < 150)                # streak from the left edge to x = 150
    d2 = (y + 0.5*x - 280)/np.hypot(0.5, 1); t = (x - 120)/np.hypot(0.5, 1)
    img += 12.0*np.exp(-0.5*(d2/2.5)**2)*np.exp(-0.5*(t/35.0)**2)                                  # disc
    found = find_streaks(img)
    assert any(abs(f['m'] - m) < 0.03 and abs(f['c'] - 60) < 3 and f.get('partial') for f in found)
    assert not any(abs(f['m'] + 0.5) < 0.05 for f in found)


def test_faint_streak_found_when_direction_is_given():
    """A streak below the blind threshold is found when only its predicted direction is searched, at a lower threshold."""
    hit_blind = hit_forced = false_forced = 0
    for seed in range(6):
        rng = np.random.default_rng(seed); n = 240; y, x = np.mgrid[:n, :n].astype(float); m = np.tan(np.radians(20.0))
        noise = rng.normal(0, 1, (n, n)); img = noise + 0.42*np.exp(-0.5*(((y - m*x - 60)/np.hypot(m, 1))/1.7)**2)
        ok = lambda found: any(abs(f['angle'] - 20) < 1.5 and abs(f['c'] - 60) < 4 for f in found)
        hit_blind += ok(find_streaks(img)); hit_forced += ok(find_streaks(img, nsigma=4.0, angles=20 + np.arange(-1.5, 1.51, 0.5), parallel_sigma=0))
        false_forced += len(find_streaks(noise, nsigma=4.0, angles=20 + np.arange(-1.5, 1.51, 0.5), parallel_sigma=0))
    assert hit_forced >= 5 and hit_forced > hit_blind and false_forced <= 1


def test_thin_disc_of_a_bright_galaxy_is_not_a_streak():
    """A thin straight line along the long axis of a bright elongated galaxy, through its centre,
    is the galaxy's own edge-on disc. The same line 70 pixels to the side is a streak."""
    n = 300; y, x = np.mgrid[:n, :n].astype(float); ang = np.radians(35.0)
    t = (x - 150)*np.cos(ang) + (y - 150)*np.sin(ang); d = -(x - 150)*np.sin(ang) + (y - 150)*np.cos(ang)
    def image(offset):
        rng = np.random.default_rng(8)
        return rng.normal(0, 1, (n, n)) + 60.0*np.exp(-0.5*((t/70.0)**2 + (d/22.0)**2)) + 6.0*np.exp(-0.5*((d - offset)/1.8)**2)
    along = lambda found: [f for f in found if abs(f['angle'] - 35) < 1.5]
    assert len(along(find_streaks(image(0), max_galaxy_angle=-1))) == 1          # found when the rule is off
    assert along(find_streaks(image(0))) == []
    assert len(along(find_streaks(image(70)))) == 1


def test_line_hugging_the_outline_of_the_field_is_not_a_streak():
    """A bright row of pixels on the very edge of a rotated field has too few pixels to be checked."""
    rng = np.random.default_rng(9); n = 300; y, x = np.mgrid[:n, :n].astype(float); ang = np.radians(12.0)
    u = (x - 150)*np.cos(ang) + (y - 150)*np.sin(ang); v = -(x - 150)*np.sin(ang) + (y - 150)*np.cos(ang)
    img = rng.normal(0, 1, (n, n)); img[(np.abs(v - 118) < 1.6) & (np.abs(u) < 120)] += 30.0                  # two bright rows on the top edge
    img[(np.abs(u) > 120) | (np.abs(v) > 120)] = np.nan
    assert find_streaks(img) == []

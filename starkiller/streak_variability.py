"""
Automatic check for brightness and colour changes along a streak.

Position along a satellite streak is time, so a change in brightness or
colour along it is a change during the pass: a tumbling body, a glint off a
flat surface, a change of phase angle, or the object entering shadow.

The check works on sections of the streak (``create_psf.psf_flux_series``),
each a few PSF widths long. That scale is deliberate: it is long enough for
the sections to be measured independently of each other, and for MUSE one
section spans a whole IFU channel, so the channel-to-channel calibration
pattern averages out instead of being read as variability.

Formal errors from the fit are much smaller than the calibration errors of
a real cube, so every test here judges a change against the scatter actually
seen between sections, with a floor for what the instrument can deliver.
"""
import numpy as np
from scipy import stats


def _trend(x, y, floor):
    """Straight-line fit; the slope's error comes from the scatter about the line."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 4:
        return dict(change=np.nan, sigma=np.nan, p=np.nan, scatter=np.nan)
    x = x[ok]; y = y[ok]
    span = x.max() - x.min()
    A = np.column_stack([np.ones(n), (x - x.mean())/span])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    s = np.sqrt(max(np.sum(resid**2)/(n - 2), floor**2))
    err = s*np.sqrt(np.linalg.inv(A.T @ A)[1, 1])
    t = coef[1]/err
    return dict(change=float(coef[1]), sigma=float(t), p=float(2*stats.t.sf(abs(t), n - 2)),
                scatter=float(np.std(resid)), fit=A @ coef, ok=ok)


def _excess(y, err, floor):
    """Is the scatter larger than the errors and the instrument floor allow?"""
    ok = np.isfinite(y) & np.isfinite(err)
    n = int(ok.sum())
    if n < 4:
        return dict(rms=np.nan, chi2=np.nan, p=np.nan)
    v = y[ok]; e = np.hypot(err[ok], floor)
    mean = np.sum(v/e**2)/np.sum(1/e**2)
    chi2 = float(np.sum(((v - mean)/e)**2))
    return dict(rms=float(np.std(v)), chi2=chi2, dof=n - 1, p=float(stats.chi2.sf(chi2, n - 1)),
                peak_to_peak=float(v.max() - v.min()))


def section_contamination(cube, x, y, position, wavelength=None, half_width=8.0,
                          sky_inner=14.0, sky_outer=20.0, smooth=25):
    """
    Light in each section of a streak that does not belong to the streak.

    A star or galaxy under the streak is hidden in the white-light image but
    changes the brightness and colour of the sections it falls in. The streak
    is straightened, its own cross-track profile (the same all along it) is
    scaled to a smoothed run of its brightness and subtracted, and what is
    left within ``half_width`` of the centre line is summed per section.

    A real change of the satellite sharper than ``smooth`` pixels is also
    left behind by this, so it measures "not a smooth streak", which for a
    compact excess is nearly always a field source.

    Parameters
    ----------
    cube : 3d array (wavelength, y, x)
    x, y : 1d arrays
        Section centres in the pixel coordinates of ``cube`` (pixel centres
        at integers).
    position : 1d array
        Distance of each section centre along the track, in pixels.
    wavelength : 1d array, optional
        Used to split the cube into a blue and a red half, as the colour
        check does.

    Returns
    -------
    frac : array (n_sections, 2)
        Non-streak light as a fraction of the streak's light in the section,
        for the blue and the red half. NaN where it cannot be measured.
    """
    from scipy.ndimage import map_coordinates, median_filter
    cube = np.asarray(cube, dtype=float)
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float); position = np.asarray(position, dtype=float)
    nlam = cube.shape[0]
    lam = np.arange(nlam) if wavelength is None else np.asarray(wavelength, dtype=float)
    order = np.argsort(lam); half = nlam//2
    out = np.full((len(position), 2), np.nan)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(position)
    if ok.sum() < 4 or half < 1:
        return out
    px = np.polyfit(position[ok], x[ok], 1); py = np.polyfit(position[ok], y[ok], 1)
    norm = np.hypot(px[0], py[0]); ux = px[0]/norm; uy = py[0]/norm
    width = np.median(np.diff(np.sort(position[ok])))
    t = np.arange(position[ok].min() - width/2, position[ok].max() + width/2 + 0.01, 1.0)
    c = np.arange(-sky_outer, sky_outer + 0.01, 1.0)
    T, C = np.meshgrid(t, c)
    X = np.polyval(px, T) - uy*C; Y = np.polyval(py, T) + ux*C
    core = np.abs(c) <= 3; near = np.abs(c) <= half_width; sky = np.abs(c) > sky_inner
    for j, sel in enumerate((order[:half], order[nlam - half:])):
        with np.errstate(all='ignore'):
            img = np.nanmean(cube[sel], axis=0)
        good = np.isfinite(img)
        if good.sum() < 10:
            continue
        S = map_coordinates(np.where(good, img, 0.0), [Y, X], order=1, mode='constant', cval=0.0)
        Wt = map_coordinates(good.astype(float), [Y, X], order=1, mode='constant', cval=0.0)
        S = np.where(Wt > 0.99, S, np.nan)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            S = S - np.nanmedian(S[sky], axis=0)
            prof = np.nanmedian(S, axis=1)
            if not np.isfinite(prof[core]).all() or np.nansum(prof[core]) <= 0:
                continue
            amp = np.nansum(np.where(np.isfinite(S[core]), S[core]*prof[core, None], 0), axis=0) / \
                np.nansum(np.where(np.isfinite(S[core]), prof[core, None]**2, np.nan), axis=0)
            fin = np.isfinite(amp)
            if fin.sum() < smooth:
                continue
            amp_s = np.full_like(amp, np.nan)
            amp_s[fin] = median_filter(amp[fin], smooth, mode='nearest')
            left = S - prof[:, None]*amp_s[None, :]
            ptot = np.nansum(prof[near])
            for k in np.where(ok)[0]:
                m = np.abs(t - position[k]) <= width/2
                blk = left[near][:, m]
                if m.sum() == 0 or np.isfinite(blk).mean() < 0.7:
                    continue
                streak = ptot*np.nansum(amp_s[m])
                if streak > 0:
                    out[k, j] = np.nansum(blk)/streak*(blk.size/np.isfinite(blk).sum())
    return out


def measure_floor(results, minimum=0.01):
    """
    Section-to-section scatter that the streaks of one cube have in common.

    Several streaks in the same cube pass through the same detector and the
    same calibration, so the scatter they share is the instrument's, not the
    satellites'. Returns the median detrended scatter of the testable streaks
    as (brightness floor, colour floor), or None with fewer than three.
    A group of satellites that all vary by a similar amount would be hidden
    by this, so it is only used when asked for.
    """
    good = [r for r in results if r is not None and r.get('testable', False)]
    if len(good) < 3:
        return None
    b = np.nanmedian([r['brightness']['scatter'] for r in good])
    c = np.nanmedian([r['colour']['scatter'] for r in good])
    return max(float(b), minimum), max(float(c), minimum)


def check_variability(series, wavelength=None, floor=0.04, colour_floor=0.02,
                      alpha=1e-3, min_change=0.05, trim=1, contrast=None, min_contrast=10.0,
                      max_contamination=0.10, contamination_sigma=4.0):
    """
    Test a streak for changes in brightness and colour along its length.

    Parameters
    ----------
    series : dict
        Output of ``create_psf.psf_flux_series``: ``flux`` and ``flux_err``
        of shape (n_sections, n_wavelengths) and ``position`` along the track.
    wavelength : 1d array, optional
        Wavelength of each slice. Without it, colour is the ratio of the
        second half of the slices to the first.
    floor : float
        Fractional brightness error of a section that the instrument cannot
        beat (flat-field and background errors), added to the formal errors.
        The default of 4% is the scatter shared by the bright streaks of a
        MUSE satellite train; see ``measure_floor`` to measure it per cube.
    colour_floor : float
        The same for the colour (red/blue ratio) of a section.
    alpha : float
        Chance of a false alarm allowed for each test.
    min_change : float
        Smallest fractional change reported, however significant: changes
        below the calibration accuracy are not claimed.
    contrast : float, optional
        Brightness of the streak's centre line over the background noise of
        the white-light image. Below ``min_contrast`` the streak is reported
        as too faint to test: background structure and field sources under
        a faint streak change its sections by more than any real variation,
        and the formal errors do not include them.
    max_contamination, contamination_sigma : float
        If ``series`` carries ``contamination`` (from
        ``section_contamination``), sections where the non-streak light in
        either half exceeds ``max_contamination`` of the streak and stands
        ``contamination_sigma`` robust deviations above the other sections
        are left out, along with a neighbouring section that is also over
        ``max_contamination``; they are listed in ``contaminated``.
    min_contrast : float
        Smallest ``contrast`` that is tested.
    trim : int
        Sections dropped at each end of the streak, where the stamp or the
        field cuts the streak and the fit is least reliable.

    Returns
    -------
    result : dict
        ``brightness`` and ``colour``, each with the per-section values, a
        ``trend`` (fractional ``change`` from one end to the other, its
        significance ``sigma`` and ``p``), an ``excess`` scatter test, the
        most deviant section (``outlier``), and ``flags``;
        ``colour_follows_brightness``: correlation between the two;
        ``variable``: True if any flag is set; ``summary``: one line of text.
    """
    flux = np.asarray(series['flux'], dtype=float)
    err = np.asarray(series['flux_err'], dtype=float)
    pos = np.asarray(series['position'], dtype=float)
    nsec, nlam = flux.shape
    use = np.isfinite(flux).all(axis=1)
    contaminated = np.zeros(nsec, dtype=bool)
    cont = series.get('contamination', None) if hasattr(series, 'get') else None
    if cont is not None:
        cont = np.asarray(cont, dtype=float)
        for j in range(cont.shape[1]):
            v = cont[:, j]; fin = np.isfinite(v) & use
            if fin.sum() >= 5:
                med = np.median(v[fin]); mad = 1.4826*np.median(np.abs(v[fin] - med))
                contaminated |= fin & (v > max_contamination) & (v > med + contamination_sigma*mad)
        # a source spreads over a few pixels, so it can straddle two sections:
        # a neighbour of a contaminated section that is itself over the limit goes too
        over = np.nan_to_num(cont, nan=0.0).max(axis=1) > max_contamination
        near = np.zeros(nsec, dtype=bool)
        near[1:] |= contaminated[:-1]; near[:-1] |= contaminated[1:]
        contaminated |= near & over & use
        use &= ~contaminated
    if trim:
        idx = np.where(use)[0]
        if len(idx) > 2*trim + 4:
            use[idx[:trim]] = False; use[idx[-trim:]] = False
    lam = np.arange(nlam, dtype=float) if wavelength is None else np.asarray(wavelength, dtype=float)

    # ---- brightness: mean over wavelength, relative to the median section
    b = np.full(nsec, np.nan); be = np.full(nsec, np.nan)
    b[use] = flux[use].mean(axis=1); be[use] = np.sqrt(np.sum(err[use]**2, axis=1))/nlam
    norm = np.nanmedian(b)
    b = b/norm; be = be/abs(norm)

    # ---- colour: red half over blue half, relative to the median section
    order = np.argsort(lam); half = nlam//2
    blue = order[:half]; red = order[nlam - half:]
    c = np.full(nsec, np.nan); ce = np.full(nsec, np.nan)
    fr = flux[:, red].mean(axis=1); fb = flux[:, blue].mean(axis=1)
    er = np.sqrt(np.sum(err[:, red]**2, axis=1))/half; eb = np.sqrt(np.sum(err[:, blue]**2, axis=1))/half
    good = use & (fb > 0) & (fr > 0)
    c[good] = fr[good]/fb[good]
    ce[good] = c[good]*np.hypot(er[good]/fr[good], eb[good]/fb[good])
    cn = np.nanmedian(c)
    c = c/cn; ce = ce/abs(cn)

    out = {}
    for name, v, e, fl in (('brightness', b, be, floor), ('colour', c, ce, colour_floor)):
        tr = _trend(pos, v, fl)
        ex = _excess(v, e, fl)
        flags = []
        if np.isfinite(tr['p']) and tr['p'] < alpha and abs(tr['change']) >= min_change:
            flags.append('trend')
        # scatter left after taking the trend out
        detr = v.copy()
        if 'fit' in tr:
            detr[tr['ok']] = v[tr['ok']] - tr['fit'] + 1.0
        ex_d = _excess(detr, e, fl)
        if np.isfinite(ex_d['p']) and ex_d['p'] < alpha and ex_d['rms'] >= min_change/2:
            flags.append('variable')
        # one section standing out from its neighbours: a glint or a dip
        okv = np.isfinite(detr)
        outlier = dict(section=-1, deviation=np.nan, sigma=np.nan)
        if okv.sum() >= 5:
            med = np.nanmedian(detr)
            mad = 1.4826*np.nanmedian(np.abs(detr[okv] - med))
            scale = np.maximum(np.hypot(e, fl), mad)
            z = (detr - med)/scale
            k = int(np.nanargmax(np.abs(z)))
            outlier = dict(section=k, deviation=float(detr[k] - med), sigma=float(z[k]),
                           position=float(pos[k]))
            # allow for having looked at every section
            p_one = 2*stats.norm.sf(abs(z[k]))*okv.sum()
            if p_one < alpha and abs(detr[k] - med) >= min_change:
                flags.append('glint' if z[k] > 0 else 'dip')
        okd = np.isfinite(detr)
        rob = float(1.4826*np.median(np.abs(detr[okd] - np.median(detr[okd])))) if okd.sum() >= 4 else np.nan
        out[name] = dict(value=v, error=e, scatter=rob, floor=fl, trend={k: tr[k] for k in ('change', 'sigma', 'p', 'scatter')},
                         excess=ex_d, raw_excess=ex, outlier=outlier, flags=flags)

    both = np.isfinite(b) & np.isfinite(c)
    out['colour_follows_brightness'] = float(np.corrcoef(b[both], c[both])[0, 1]) if both.sum() >= 4 else np.nan
    out['position'] = pos
    out['n_sections'] = int(use.sum())
    out['contaminated'] = np.where(contaminated)[0]
    out['contrast'] = contrast
    out['testable'] = bool(contrast is None or contrast >= min_contrast)
    if not out['testable']:
        # keep the measurements, but claim nothing
        for name in ('brightness', 'colour'):
            out[name]['untested_flags'] = out[name]['flags']; out[name]['flags'] = []
    out['variable'] = bool(out['brightness']['flags'] or out['colour']['flags'])

    def describe(name, word_up, word_down):
        d = out[name]; t = d['trend']; parts = []
        if 'trend' in d['flags']:
            parts.append('%s by %.0f%% along the streak (%.1f sigma)' % (word_up if t['change'] > 0 else word_down,
                                                                         100*abs(t['change']), abs(t['sigma'])))
        if 'variable' in d['flags']:
            parts.append('varies by %.0f%% rms between sections' % (100*d['excess']['rms']))
        for f in ('glint', 'dip'):
            if f in d['flags']:
                parts.append('%s of %+.0f%% at section %d' % (f, 100*d['outlier']['deviation'], d['outlier']['section'] + 1))
        return parts
    bt = describe('brightness', 'brightens', 'fades')
    ct = describe('colour', 'reddens', 'becomes bluer')
    text = []
    text.append('brightness ' + '; '.join(bt) if bt else 'brightness steady (rms %.1f%%)' % (100*out['brightness']['excess']['rms']))
    text.append('colour ' + '; '.join(ct) if ct else 'colour steady (rms %.1f%%)' % (100*out['colour']['excess']['rms']))
    out['summary'] = '. '.join(text) + ' [%d sections]' % out['n_sections']
    if contaminated.any():
        out['summary'] += ' [%d left out: field source under the streak]' % contaminated.sum()
    if not out['testable']:
        out['summary'] = 'too faint to test (streak is %.1f times the background noise, need %.0f) [%d sections]' % (
            contrast, min_contrast, out['n_sections'])
    return out

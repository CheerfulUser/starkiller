"""
Streak detection by a median Radon transform.

A satellite crosses the whole field, so its light is spread over a few hundred
pixels along a straight line. Thresholding individual pixels (as an edge
detector followed by a Hough transform does) throws most of that away: a
streak well under the noise in every pixel is still an obvious detection when
the pixels along the line are combined. Here every line through the image is
tested directly. For each trial angle the pixels are grouped by their
perpendicular distance from the image centre and the median of each group is
taken, which is the line integral made robust to stars and galaxies sitting on
the line (Nir et al. 2018; Stark et al. 2022). Detected streaks are masked and
the search repeated, so parallel trains and crossing streaks separate cleanly.
"""

import numpy as np
from scipy.ndimage import median_filter, gaussian_filter, label, find_objects, binary_erosion


def _mad(x):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return 1.4826*np.median(np.abs(x - np.median(x)))


def _group_median(bins, vals, nbins):
    """Median and count of ``vals`` in each integer bin."""
    order = np.lexsort((vals, bins))
    b = bins[order]; v = vals[order]
    count = np.bincount(b, minlength=nbins)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    has = count > 0
    med = np.full(nbins, np.nan)
    lo = start[has] + (count[has]-1)//2
    hi = start[has] + count[has]//2
    med[has] = 0.5*(v[lo] + v[hi])
    return med, count


def highpass(image, size=25):
    """
    Remove structure broader than a streak.

    A running median over ``size`` pixels follows galaxies, gradients and
    detector banding but not a streak a few pixels wide, so subtracting it
    leaves streaks (and stars) on a flat background.
    """
    img = np.asarray(image, dtype=float)
    good = np.isfinite(img)
    # pixels outside the field take the value of the nearest pixel inside it,
    # so the background next to the edge of a rotated field is not dragged
    # towards the level of the whole image
    if good.all() or not good.any():
        fill = np.where(good, img, 0.0)
    else:
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(~good, return_distances=False, return_indices=True)
        fill = img[tuple(idx)]
    out = fill - median_filter(fill, size=size, mode='nearest')
    out[~good] = np.nan
    return out


def radon_map(image, angles, valid=None, statistic='median'):
    """
    Median Radon transform of an image.

    Parameters
    ----------
    image : 2d array
        Image, NaN where there is no data.
    angles : 1d array
        Trial streak angles in degrees, measured from the x axis.
    valid : 2d bool array, optional
        Pixels to use.
    statistic : {'median', 'mean'}
        'mean' is several times faster and a little more sensitive, but
        needs compact sources masked first.

    Returns
    -------
    med, count : arrays, shape (n_angles, n_rho)
        Median and number of pixels along each line.
    rho : 1d array
        Perpendicular offset of each line from the image centre in pixels.
    """
    img = np.asarray(image, dtype=float)
    ok = np.isfinite(img)
    if valid is not None:
        ok &= valid
    yy, xx = np.indices(img.shape)
    y0 = (img.shape[0]-1)/2; x0 = (img.shape[1]-1)/2
    x = (xx[ok] - x0); y = (yy[ok] - y0); v = img[ok]
    half = int(np.ceil(np.hypot(*img.shape)/2)) + 1
    rho = np.arange(-half, half+1)
    med = np.full((len(angles), len(rho)), np.nan)
    count = np.zeros((len(angles), len(rho)), dtype=int)
    for i, a in enumerate(np.radians(angles)):
        r = np.floor(-x*np.sin(a) + y*np.cos(a) + 0.5).astype(int) + half
        if statistic == 'mean':
            count[i] = np.bincount(r, minlength=len(rho))
            med[i] = np.bincount(r, weights=v, minlength=len(rho))/np.maximum(count[i], 1)
        else:
            med[i], count[i] = _group_median(r, v, len(rho))
    return med, count, rho


def _significance(med, count, sigma, min_pixels, statistic='median', scale=None, spread=0):
    """
    Signal to noise of each line; lines with too few pixels are dropped.

    The result is divided by the scatter of the lines at the same angle. For
    most angles that is close to 1, but along the axes of a sliced or
    mosaicked detector the offsets between segments make every line noisier,
    and a streak there has to stand out from those rather than from the pixel
    noise.
    """
    eff = 1.0 if statistic == 'mean' else 1.2533
    z = med*np.sqrt(count)/(eff*sigma)
    z[count < min_pixels] = np.nan
    with np.errstate(all='ignore'):
        centre = np.nanmedian(z, axis=1, keepdims=True)
        scale_ = 1.4826*np.nanmedian(np.abs(z - centre), axis=1, keepdims=True)
        own = np.where(np.isfinite(scale_), np.maximum(scale_, 1.0), 1.0)
    if spread:
        # a line a degree or two off a detector axis still runs along the
        # segments for much of its length, so share the scale with neighbours
        from scipy.ndimage import maximum_filter1d
        own = maximum_filter1d(own, size=2*spread+1, axis=0, mode='wrap')
    if scale is None:
        scale = own
    return (z - np.nan_to_num(centre))/scale, own


def compact_sources(work, sigma, nsigma=5.0, max_extent=40, grow=1.0, min_grow=2, elong=4.0):
    """
    Mask of stars and other compact sources in a flattened image.

    Bright pixels are grouped into connected regions; regions shorter than
    ``max_extent`` pixels are sources, longer ones may be streaks and are
    left alone. Each source is grown by ``grow`` times its own size, since
    the faint outskirts of a galaxy or a bright star extend in proportion to
    the part that stands above the threshold, and a line through them would
    otherwise look like a faint streak.
    """
    from scipy.ndimage import label, find_objects, binary_dilation
    w0 = np.nan_to_num(work)
    lab, n = label(w0 > nsigma*sigma)
    out = np.zeros(work.shape, dtype=bool)
    ny, nx = work.shape
    # a streak whose ridge is close to the threshold shows up as a row of
    # small separate regions, each of which looks like a faint star. At half
    # the threshold they join up: regions that sit inside a long, thin
    # lower-level region and are no brighter than the rest of it are pieces
    # of a streak, not sources
    low, _ = label(w0 > 0.5*nsigma*sigma, structure=np.ones((3, 3)))
    thin = {}
    for j, ls in enumerate(find_objects(low), start=1):
        if max(ls[0].stop - ls[0].start, ls[1].stop - ls[1].start) < max_extent: continue
        yy, xx = np.nonzero(low[ls] == j)
        xm, ym = xx.mean(), yy.mean()
        ev, vec = np.linalg.eigh(np.cov(np.vstack([xx - xm, yy - ym])) + np.eye(2)/12)
        if ev[1] > (2*elong)**2*ev[0]:
            ux, uy = vec[:, 1]; perp = -(xx - xm)*uy + (yy - ym)*ux
            # level of the ridge, its axis, and its half width (median, so a star or galaxy sitting on it does not count)
            thin[j] = (np.median(w0[ls][low[ls] == j]), xm + ls[1].start, ym + ls[0].start, ux, uy, np.median(np.abs(perp)))
    for k, sl in enumerate(find_objects(lab), start=1):
        ext = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        if ext >= max_extent:
            continue
        if thin:
            me = lab[sl] == k; j = int(low[sl][me][0])
            if j in thin:
                level, xm, ym, ux, uy, half = thin[j]; by, bx = np.nonzero(me)
                perp = -(bx + sl[1].start - xm)*uy + (by + sl[0].start - ym)*ux
                # no brighter and no wider than the ridge it sits in
                if np.max(w0[sl][me]) <= 2.5*level and np.max(np.abs(perp)) <= 3*half + 1:
                    continue
        # a piece of a streak that the detector bands have cut into sections
        # is short but thin: leave elongated regions alone
        if ext >= 8:
            yy, xx = np.nonzero(lab[sl] == k)
            if len(yy) >= 8:
                ev = np.linalg.eigvalsh(np.cov(np.vstack([xx, yy])) + np.eye(2)/12)
                if ev[1] > elong**2*ev[0]:
                    continue
        g = int(max(min_grow, round(grow*ext)))
        big = (slice(max(sl[0].start-g, 0), min(sl[0].stop+g, ny)),
               slice(max(sl[1].start-g, 0), min(sl[1].stop+g, nx)))
        out[big] |= binary_dilation(lab[big] == k, iterations=g)
    return out


def extended_objects(smooth, sigma, levels=(0.5, 0.2, 0.08), min_level=20.0, min_area=150, min_ratio=1.5):
    """
    Elongated bright extended objects (galaxies) in the smooth part of an image.

    ``smooth`` is what the high-pass filter took out: galaxies and gradients,
    without stars' cores or streaks. Regions above a few fractions of its peak
    are measured by their second moments. Returns a list of ``(x, y, ux, uy,
    major, minor)``: centre, unit vector along the long axis, and the rms
    extent along and across it in pixels, for regions at least ``min_ratio``
    times longer than wide. Empty when nothing stands ``min_level`` sigma
    above the background.
    """
    from scipy.ndimage import label, find_objects
    good = np.isfinite(smooth)
    if good.sum() < 100: return []
    s = np.where(good, smooth - np.nanmedian(smooth[good]), 0.0); top = s.max(); out = []
    if not top > min_level*sigma: return []
    for lev in levels:
        if lev*top < 0.5*min_level*sigma: continue
        lab, n = label(s > lev*top)
        for k, sl in enumerate(find_objects(lab), start=1):
            yy, xx = np.nonzero(lab[sl] == k)
            if len(yy) < min_area: continue
            xm, ym = xx.mean(), yy.mean()
            ev, vec = np.linalg.eigh(np.cov(np.vstack([xx - xm, yy - ym])) + np.eye(2)/12)
            if ev[1] >= min_ratio**2*ev[0]:
                out.append((xm + sl[1].start, ym + sl[0].start, float(vec[0, 1]), float(vec[1, 1]), float(np.sqrt(ev[1])), float(np.sqrt(ev[0]))))
    return out


def profile_consistency(work, dist, along, valid, width, sigma, n_segments=8, reach=8):
    """
    How alike the brightness profile across a line is from one end to the other.

    A satellite streak is the same seeing-broadened ridge all the way along:
    the same height, the same width, centred on the same line. A join between
    detector segments is not: it is a pixel or two wide, its height and sign
    change from one slicer stack to the next, and it is often a step.

    The line is cut into ``n_segments`` pieces along its length. In each the
    median profile across the line is measured out to ``reach`` pixels, with
    the wings (beyond ``max(1.5*width, 4)`` pixels) as the local background.

    Returns a dict: ``corr`` (lowest correlation of a piece's profile with the
    mean profile, leaving out the single worst piece), ``amp_scatter``
    (robust scatter of the ridge heights over their median), ``positive``
    (fraction of pieces whose ridge stands more than 2 sigma above its
    wings), ``centre_rms`` (scatter of the ridge centres, pixels), ``n``
    (pieces measured), and three numbers that describe one smooth hump, as an
    elongated galaxy gives: ``single_peak`` (fraction of steps between
    neighbouring pieces that rise towards the brightest piece and fall beyond
    it), ``peak_pos`` (where the brightest piece is, 0 to 1 along the line)
    and ``end_ratio`` (the brighter end piece over the brightest piece).
    Empty if the line is too short to measure.
    """
    reach = int(max(reach, np.ceil(1.5*width) + 4))                      # room for wings beyond a wide streak
    sel = valid & (np.abs(dist) <= reach + 0.5) & np.isfinite(work)
    if sel.sum() < 20*n_segments: return {}
    d = np.round(dist[sel]).astype(int) + reach; a = along[sel]; v = work[sel]; nb = 2*reach + 1
    core_al = a[np.abs(dist[sel]) <= max(width/2, 1.5)]
    if len(core_al) < 4*n_segments: return {}
    edges = np.quantile(core_al, np.linspace(0, 1, n_segments + 1)); seg = np.clip(np.searchsorted(edges, a, side='right') - 1, 0, n_segments - 1)
    off = np.arange(nb) - reach; wing = np.abs(off) >= max(1.5*width, 4.0); core = np.abs(off) <= max(width/2, 1.5)
    if wing.sum() < 4: return {}
    profs = []; amps = []; errs = []; cens = []
    for k in range(n_segments):
        p = np.full(nb, np.nan); cnt = np.zeros(nb)
        for j in range(nb):
            q = v[(seg == k) & (d == j)]; cnt[j] = len(q)
            if len(q) >= 3: p[j] = np.median(q)
        if np.isfinite(p[core]).sum() < core.sum() or np.isfinite(p[wing]).sum() < 4: continue
        p = p - np.nanmedian(p[wing]); amp = np.nanmax(p[core]); err = 1.2533*sigma/np.sqrt(max(np.nanmedian(cnt[core]), 1))
        pc = np.clip(np.nan_to_num(p), 0, None)*(np.abs(off) <= max(width, 3))
        profs.append(np.nan_to_num(p)); amps.append(amp); errs.append(err); cens.append(np.sum(pc*off)/pc.sum() if pc.sum() > 0 else np.nan)
    if len(profs) < max(4, n_segments//2): return {}
    profs = np.array(profs); amps = np.array(amps); errs = np.array(errs); mean = np.median(profs, axis=0)
    cc = []
    for p in profs:
        s1 = p.std(); s2 = mean.std(); cc.append(float(np.mean((p - p.mean())*(mean - mean.mean()))/(s1*s2)) if s1 > 0 and s2 > 0 else 0.0)
    cc = np.sort(cc); med = np.median(amps); cens = np.array(cens); cens = cens[np.isfinite(cens)]
    # One smooth hump: the height rises to a single piece and falls away on both sides of it.
    kp = int(np.argmax(amps)); steps = np.r_[np.diff(amps[:kp + 1]) > 0, np.diff(amps[kp:]) < 0]
    top = amps[kp]; ends = max(amps[0], amps[-1])
    return dict(corr=float(cc[1] if len(cc) > 1 else cc[0]), amp_scatter=float(1.4826*np.median(np.abs(amps - med))/med) if med > 0 else np.inf,
                positive=float(np.mean(amps > 2*errs)), centre_rms=float(np.std(cens)) if len(cens) > 2 else np.inf, n=int(len(profs)),
                single_peak=float(np.mean(steps)) if len(steps) else 0.0, peak_pos=float(kp/(len(amps) - 1)), end_ratio=float(ends/top) if top > 0 else 1.0)


def find_streaks(image, nsigma=6.0, angle_step=0.5, min_length=0.4, max_width=15.0, min_width=1.5,
                 grid_angle=None, axis_tol=2.0, axis_sigma=12.0, axis_min_width=4.0, seam_tol=6.0, min_corr=0.9, max_amp_scatter=0.2, max_ridge_scatter=0.55, max_galaxy_angle=6.0, min_chord=40, short_sigma=10.0,
                 highpass_size=25, max_streaks=20, mask=None, cube=None, n_bands=4,
                 n_segments=8, parallel_sigma=4.5, min_lit=0.85, max_uneven=0.6, max_step=0.7, max_jump=1.5, rejected=None, angles=None,
                 galaxies=None, core_level=20.0, core_frac=0.5, min_rise=1.0, verbose=False):
    """
    Find straight streaks that cross an image.

    Parameters
    ----------
    image : 2d array
        White-light image; NaN (or exactly zero, for rotated fields) outside
        the field of view.
    nsigma : float
        Detection threshold on the line signal to noise.
    angle_step : float
        Spacing of trial angles in degrees for the coarse search.
    angles : 1d array, optional
        Search only these angles (degrees from the x axis, spaced by
        ``angle_step``) instead of all directions: for a streak whose
        direction is predicted, which can then be looked for at a lower
        ``nsigma``.
    min_chord : int
        Shortest chord through the field, in pixels, on which a streak is looked for.
    short_sigma : float
        Signal to noise needed on chords shorter than ``min_length`` of the image.
    min_length : float
        Shortest line considered, as a fraction of the smaller image side.
        The median only responds when a streak covers more than half the
        line, so this also limits how short a detected streak can be.
    max_width : float
        Widest streak accepted (FWHM, pixels). Broader features are detector
        bands or galaxy discs rather than satellites.
    min_width : float
        Narrowest streak accepted (FWHM, pixels). Real streaks can measure
        as little as 2 px here, so this only removes single bad rows.
    grid_angle : float, optional
        Orientation of the detector segments in the image, in degrees (for
        MUSE the rotator position angle). Seams between segments look like
        faint straight lines along that direction and the one at right
        angles to it, so candidates within ``axis_tol`` degrees of either
        are judged by their profile across the line, which for a satellite
        is the same all the way along (see ``profile_consistency``) and for
        a seam is not. Accepted: every piece of the line has a ridge, and
        either the pieces' profiles correlate with their mean by at least
        ``min_corr``, with heights scattering by no more than
        ``max_amp_scatter`` of the median and centres by no more than half
        a pixel; or the correlation is within 0.05 of ``min_corr`` with
        heights even to 0.4 x ``max_amp_scatter`` and centres to 0.7 pixel.
        Brightness and width do not enter. (Set on MUSE previews: 30 known
        real streaks along a slicer direction measure correlation 0.87-0.99
        and height scatter 0.01-0.17; seams mostly 0.4-0.75 and 0.2-0.5.)
        Only when the profile cannot be measured does the older rule apply:
        signal to noise of at least ``axis_sigma``, and at a slicer-stack
        join a width of at least ``axis_min_width`` pixels. Real satellites along a slicer direction
        (geostationary ones trail east-west) pass; seams do not.
    highpass_size : int
        Size of the running median used to flatten the image; 0 to skip.
    max_streaks : int
        Stop after this many detections.
    mask : 2d bool array, optional
        Pixels to ignore.
    cube : 3d array, optional
        The data cube the image came from. When given, each candidate must be
        present across the wavelength range, as reflected sunlight is; a
        feature seen in only part of the spectrum (line emission) is dropped.
    n_bands : int
        Number of wavelength bands for that check.
    max_jump : float
        A line is the side of a broad bright object, not a streak, when the
        smooth background steps across it by more than this many times the
        line's brightness, and by more than five times the pixel noise.
    max_uneven : float
        Largest scatter of the brightness between sections of the line, as a
        fraction of its mean, after allowing for noise.
    min_lit : float
        Smallest fraction of segments that must be brighter than their noise.
    max_step : float
        The line must stand above the brighter of its two sides by at least
        ``1 - max_step`` of its own brightness. Rejects the edges of the
        field and of detector segments, which are steps rather than ridges.
    rejected : list, optional
        If given, candidates that failed a check are appended to it, with a
        ``reason`` key naming the first check they failed.
    parallel_sigma : float
        Threshold for further streaks parallel (within a degree) to one
        already found. 0 to skip that search.
    n_segments : int
        The line is split into this many segments and must still be detected
        (at 0.7 ``nsigma``) without its two brightest ones. Rejects lines
        through galaxy cores, diffraction spikes and chance alignments.
    galaxies : sequence of (x, y, a, b, angle), optional
        Catalogued galaxies on the image: centre, semi-major and semi-minor
        axes in pixels (a generous ellipse, such as D25 padded), and the
        angle of the major axis in degrees from the x axis. Only a bright core
        fakes a streak along the galaxy, so for each galaxy the core is the part of its ellipse
        where the smooth light (what the high-pass filter took out, opened
        with a disc wider than ``max_width`` so that streaks drop out) stands
        more than ``core_level`` times the pixel noise above the background
        and more than ``core_frac`` of its peak in the ellipse, in one piece,
        the one nearest the catalogued centre.
        A line within ``max_galaxy_angle`` of a galaxy's catalogued major axis
        that passes through its core is the galaxy's disc and is rejected. A
        galaxy with no bright core changes nothing. Cores are not masked: that
        cut real streaks crossing them, and a line that is only galaxy light
        fails ``min_rise``. This adds to the search of the image for
        elongated extended objects, which still runs.
    core_level : float
        Brightness of a galaxy core, in units of the pixel noise.
    core_frac : float
        Brightness of a galaxy core as a fraction of the galaxy's peak (0.5:
        the bright core only, not the halo around it).
    min_rise : float
        A streak adds light, so in every one of the ``n_segments`` pieces of
        the line but one (the lit ones, for a streak that ends in the field) the
        unfiltered image on the line must stand above the mean of its two
        sides (stars, catalogued galaxy cores and clipped pixels left out); the lowest rise allowed, in units of its noise. Set on MUSE previews: real streaks crossing galaxies measured 3 to 70; a line along a galaxy bulge the filter had made, 0.

    Returns
    -------
    streaks : list of dict
        One entry per streak with keys ``m``, ``c`` (y = m*x + c in pixel
        indices), ``angle`` (deg), ``rho``, ``snr``, ``median_snr``, ``width`` (FWHM, px),
        ``length`` (pixels on the line), ``unevenness`` and, when a cube is
        given, ``band_snr``.
    """
    img = np.array(image, dtype=float)
    img[img == 0] = np.nan
    valid = np.isfinite(img)
    if mask is not None:
        valid &= ~np.asarray(mask, dtype=bool)
    if valid.sum() < 100:
        return []
    work = highpass(img, highpass_size) if highpass_size else img - np.nanmedian(img)
    smooth = img - work      # the background the filter took out
    from scipy.ndimage import distance_transform_edt
    # distance of every pixel from the edge of the data
    edge_dist = distance_transform_edt(np.pad(np.isfinite(work), 1))[1:-1, 1:-1]
    sigma = _mad(work[valid])
    if not np.isfinite(sigma):
        return []
    if sigma == 0:
        # quantised or clipped image (e.g. an 8-bit quicklook): most pixels
        # are identical, so fall back to the spread of the ones that are not
        nz = work[valid][work[valid] != 0]
        if len(nz) < 50:
            return []
        sigma = max(np.std(nz)*np.sqrt(len(nz)/valid.sum()), 1e-6)
    # a streak has to cover ``min_length`` of the chord that its line cuts
    # through the field, not of the image: in a rotated field the chords near
    # the corners are short
    footprint = np.isfinite(work)
    _need = {}; _chord = {}
    def need(angles):
        key = tuple(np.round(np.atleast_1d(angles), 4))
        if key not in _need:
            chord = radon_map(footprint.astype(float), np.atleast_1d(angles), footprint, statistic='mean')[1]
            _need[key] = np.maximum(min_chord, min_length*chord)
            _chord[key] = chord
        return _need[key]
    y0 = (img.shape[0]-1)/2; x0 = (img.shape[1]-1)/2
    yy, xx = np.indices(img.shape)

    bands = None
    if cube is not None:
        cube = np.asarray(cube)
        edges = np.linspace(0, len(cube), n_bands+1).astype(int)
        bands = [highpass(np.nanmedian(cube[a:b], axis=0), highpass_size) if highpass_size
                 else np.nanmedian(cube[a:b], axis=0) for a, b in zip(edges[:-1], edges[1:])]

    # stars would dominate a sum along a line, so take them out first
    valid &= ~compact_sources(work, sigma)
    cores = []                                  # catalogued galaxies with a bright core: centre, axis, core extent across the axis
    if galaxies is not None:
        good = np.isfinite(smooth) & np.isfinite(work)
        from scipy.ndimage import grey_opening, label
        light = np.where(good, smooth - np.nanmedian(smooth[good]), 0.0) if good.any() else np.zeros(img.shape)
        # a bright streak leaves light in the smooth image too, but it is narrow:
        # an opening wider than the widest streak keeps only broad light
        w = int(2*np.ceil(max_width) + 1); light = grey_opening(light, footprint=(np.hypot(*np.mgrid[-w//2 + 1:w//2 + 1, -w//2 + 1:w//2 + 1]) <= w/2))
        for gx, gy, ga, gb, gang in galaxies:
            t = np.radians(gang); ux, uy = np.cos(t), np.sin(t)
            s_ = (xx - gx)*ux + (yy - gy)*uy; q_ = -(xx - gx)*uy + (yy - gy)*ux
            ell = good & ((s_/max(ga, 1.0))**2 + (q_/max(gb, 1.0))**2 <= 1)
            if not ell.any(): continue
            core = ell & (light > max(core_level*sigma, core_frac*light[ell].max()))
            if core.sum() < 10: continue
            # the core is the bright region at the galaxy, not any bright patch in its ellipse:
            # keep the piece nearest the catalogued centre
            lab, n = label(core)
            if n > 1:
                d2 = (xx - gx)**2 + (yy - gy)**2; k = lab[core][np.argmin(d2[core])]; core = lab == k
            if core.sum() < 10: continue
            cores.append((gx, gy, ux, uy, float(np.quantile(np.abs(q_[core]), 0.9))))
    extended = extended_objects(np.where(np.isfinite(work), smooth, np.nan), sigma)
    streaks = []

    def search(angles, nsigma, spread):
        nonlocal valid
        coarse = np.atleast_1d(np.asarray(angles, dtype=float))
        while len(streaks) < max_streaks:
            # fast search with the mean, then confirm and measure with the median
            mean, count, rho = radon_map(work, coarse, valid, statistic='mean')
            z, zscale = _significance(mean, count, sigma, need(coarse), 'mean', spread=spread)
            if not np.any(np.isfinite(z)):
                return
            i, j = np.unravel_index(np.nanargmax(z), z.shape)
            if z[i, j] < nsigma:
                return
            fine = coarse[i] + np.arange(-1, 1.0001, 0.05)*angle_step*1.5
            fmean, fcount, _ = radon_map(work, fine, valid, statistic='mean')
            fz, _ = _significance(fmean, fcount, sigma, need(fine), 'mean', scale=zscale[i])
            near = np.abs(rho - rho[j]) <= 6
            fz[:, ~near] = np.nan
            # the profile across the streak is sharpest at the right angle, which
            # pins the angle down much better than the height of the peak does
            sharp = np.nansum(np.clip(np.where(fcount >= need(fine), fmean, 0.0)[:, near], 0, None)**2, axis=1)
            fi = int(np.argmax(sharp))
            if not np.any(np.isfinite(fz[fi])):
                fi = int(np.unravel_index(np.nanargmax(fz), fz.shape)[0])
            fj = int(np.nanargmax(fz[fi]))
            ang = fine[fi]
            mmed, mcount, _ = radon_map(work, [ang], valid)
            mz = _significance(mmed, mcount, sigma, need([ang]), scale=zscale[i])[0][0]
            prof = mmed[0]
            # centre and width from the profile across the streak
            lo = max(fj-20, 0); hi = min(fj+21, len(rho))
            p = np.nan_to_num(prof[lo:hi]); r = rho[lo:hi].astype(float)
            p = np.clip(p, 0, None)
            core = np.abs(r - rho[fj]) <= 3
            k = int(np.where(r == rho[fj])[0][0]); a = k; b = k
            above = p >= 0.5*max(p[k], 1e-300)
            while a > 0 and above[a-1]:
                a -= 1
            while b < len(p)-1 and above[b+1]:
                b += 1
            width = float(b - a + 1)
            centre = float(np.sum(p[core]*r[core])/max(np.sum(p[core]), 1e-300)) if p[core].sum() > 0 else float(rho[fj])
            snr = float(fz[fi, fj]); med_snr = float(np.nan_to_num(mz[fj]))
            ar = np.radians(ang)
            dist = -(xx - x0)*np.sin(ar) + (yy - y0)*np.cos(ar) - centre
            entry = dict(angle=float(ang), rho=centre, snr=snr, median_snr=med_snr, width=width,
                         length=int(fcount[fi, fj]), m=float(np.tan(ar)),
                         c=float(y0 + centre/np.cos(ar) - np.tan(ar)*x0))
            # the median must agree that the line is bright: a sum can be carried
            # by a few pixels, a satellite streak fills the line
            # nothing in the sky is sharper than the seeing: a line only a pixel
            # or two wide is a seam between detector segments or a bad row
            keep = (width <= max_width) & (width >= min_width) & (snr >= nsigma)
            # tests that ask for the line to be bright from one side of the field to
            # the other. A line that fails only these can still be a streak that
            # starts or stops inside the field (see `partial` below)
            along_fail = not (med_snr > 0.5*nsigma); partial_ok = False
            # a short chord across a corner of the field has few pixels and sits
            # next to two edges, so it has to be a clear detection
            entry['chord'] = int(_chord[tuple(np.round(fine, 4))][fi, fj])
            short = entry['chord'] < min_length*min(img.shape)
            keep &= (not short) or ((snr >= short_sigma) and (width >= 3))
            on_axis = False
            if grid_angle is not None:
                on_axis = abs((ang - grid_angle + 45) % 90 - 45) <= axis_tol
                axis_ok = True
                if on_axis:
                    # the joins between slicer stacks sit at the edges and the
                    # quarter points of the field; a line there also has to be
                    # resolved, since the joins are sharp
                    q = (-(xx - x0)*np.sin(ar) + (yy - y0)*np.cos(ar))[footprint]
                    span = q.max() - q.min()
                    frac = (centre - q.min())/max(span, 1.0)
                    at_seam = np.min(np.abs(frac - np.arange(5)/4.0))*span <= seam_tol
                    entry['at_seam'] = bool(at_seam)
                    old_rule = (snr >= axis_sigma) and ((not at_seam) or (width >= axis_min_width))
                    pc = profile_consistency(work, dist, (xx - x0)*np.cos(ar) + (yy - y0)*np.sin(ar), valid, width, sigma, n_segments)
                    entry['profile'] = pc
                    # the same ridge all the way along: either a good match of the
                    # pieces' profiles, or a fair match with very even heights
                    entry['profile_ok'] = bool(pc and pc['positive'] >= 1.0 and pc['n'] >= 6 and (
                        (pc['corr'] >= min_corr and pc['amp_scatter'] <= max_amp_scatter and pc['centre_rms'] <= 0.5) or
                        (pc['corr'] >= min_corr - 0.05 and pc['amp_scatter'] <= 0.4*max_amp_scatter and pc['centre_rms'] <= 0.7)))
                    # the profile decides; brightness and width only when it cannot be measured
                    axis_ok = entry['profile_ok'] if pc else old_rule
                keep &= axis_ok
            # a satellite is about equally bright all the way across the field; a
            # line through a galaxy core or along a diffraction spike is not
            along = (xx - x0)*np.cos(ar) + (yy - y0)*np.sin(ar)
            if 'profile' not in entry: entry['profile'] = profile_consistency(work, dist, along, valid, width, sigma, n_segments)
            # everywhere, not only along the slicers: the ridge of a satellite is about
            # the same height all the way along. The disc of an edge-on galaxy and a
            # diffraction spike peak in the middle and fade (height scatter above
            # ~0.6, against under 0.3 for 95% of real streaks), or wander off the line
            pa = entry['profile']
            entry['ridge_ok'] = not (pa and pa['n'] >= 6 and (pa['amp_scatter'] > max_ridge_scatter or (pa['amp_scatter'] > 0.35 and pa['centre_rms'] > 1.0)))
            keep &= entry['ridge_ok']
            # a line along the long axis of an elongated galaxy, through its centre, is
            # the galaxy's own disc (an edge-on disc is as thin and straight as a
            # streak). A satellite would have to match both the direction and the
            # position of the galaxy by chance. The object has to be much wider than
            # the line (three times, and 20 pixels), so that what the filter leaves of
            # a broad streak or of a train of streaks is not taken for one
            entry['along_galaxy'] = False
            for gx, gy, ux, uy, gmaj, gmin in extended:
                dang = np.degrees(np.arccos(min(abs(ux*np.cos(ar) + uy*np.sin(ar)), 1.0)))
                off = abs(-(gx - x0)*np.sin(ar) + (gy - y0)*np.cos(ar) - centre)
                if dang <= max_galaxy_angle and off <= max(width, 4.0) + 4.0 and 2.355*gmin >= max(3.0*width, 20.0):
                    entry['along_galaxy'] = True; break
            # with a catalogue: along a catalogued major axis and through the bright core
            for gx, gy, ux, uy, half in cores:
                dang = np.degrees(np.arccos(min(abs(ux*np.cos(ar) + uy*np.sin(ar)), 1.0)))
                off = abs(-(gx - x0)*np.sin(ar) + (gy - y0)*np.cos(ar) - centre)
                if dang <= max_galaxy_angle and off <= half + max(width, 4.0):
                    entry['along_galaxy'] = True; break
            keep &= not entry['along_galaxy']
            onl = (np.abs(dist) <= max(width/2, 1.5)) & valid
            # a line with too few pixels on it to measure anything along it (it hugs
            # the outline of the field) cannot be told from the outline itself
            entry['measurable'] = bool(pa) or bool(onl.sum() >= 8*n_segments)
            keep &= entry['measurable']
            entry['unevenness'] = 0.0
            if onl.sum() >= 8*n_segments:
                edges_ = np.quantile(along[onl], np.linspace(0, 1, n_segments+1))
                seg = np.clip(np.searchsorted(edges_, along[onl], side='right')-1, 0, n_segments-1)
                cnt = np.bincount(seg, minlength=n_segments)
                sm = np.bincount(seg, weights=work[onl], minlength=n_segments)/np.maximum(cnt, 1)
                noise2 = np.mean(sigma**2/np.maximum(cnt, 1))
                mean_all = sm.mean()
                if mean_all > 0:
                    intrinsic = np.sqrt(max(sm.var(ddof=1) - noise2, 0.0))
                    entry['unevenness'] = float(intrinsic/mean_all)
                    # scattered bright patches along a line are not a streak
                    along_fail |= not (entry['unevenness'] <= max_uneven)
                # the streak has to be there without its two brightest segments: a
                # line through a galaxy core or a pair of stars is carried by them,
                # while a real streak that crosses such a source is not
                rest = np.argsort(sm)[:-2]
                n_rest = cnt[rest].sum()
                trimmed = np.sum(sm[rest]*cnt[rest])/max(n_rest, 1)*np.sqrt(n_rest)/(sigma*float(zscale[i, 0]))
                entry['trimmed_snr'] = float(trimmed)
                along_fail |= not (trimmed > 0.7*nsigma)
                # a line hugging the edge of the field is the edge itself
                entry['edge_fraction'] = float(np.mean(edge_dist[onl] < 6))
                keep &= entry['edge_fraction'] <= 0.5
                # most of the line has to be lit: a line through an extended
                # galaxy is bright only where it crosses it
                seg_noise = sigma*float(zscale[i, 0])/np.sqrt(np.maximum(cnt, 1))
                # "lit" means a fair fraction of the line's own brightness, not
                # just above the noise: faint galaxy light along the rest of a
                # line that follows a spiral arm does not count
                bright = np.quantile(sm, 0.75)
                entry['lit_fraction'] = float(np.mean(sm > np.maximum(seg_noise, 0.2*bright)))
                along_fail |= not (entry['lit_fraction'] >= min_lit)
                if along_fail:
                    # a streak that starts or stops inside the field (the exposure
                    # began or ended, or the object went into the Earth's shadow):
                    # one unbroken lit stretch from the edge of the field, dark
                    # beyond its end, and the same ridge all along the lit part,
                    # which a galaxy disc or a diffraction spike is not
                    lit = sm > np.maximum(3*seg_noise, 0.4*sm.max()); idx = np.nonzero(lit)[0]
                    entry['segments'] = [float(v/max(sm.max(), 1e-300)) for v in sm]
                    if 2 <= len(idx) < n_segments and np.all(np.diff(idx) == 1) and (idx[0] == 0 or idx[-1] == n_segments - 1):
                        dark = np.ones(n_segments, bool); dark[max(idx[0] - 1, 0):idx[-1] + 2] = False          # leave out the piece where it ends
                        lit_snr = np.sum(sm[idx]*cnt[idx])/np.sqrt(cnt[idx].sum())/(sigma*float(zscale[i, 0]))
                        if lit_snr >= 2*nsigma and (not dark.any() or np.max(sm[dark]) < 0.25*np.median(sm[idx])):
                            part = valid & (along >= edges_[idx[0]]) & (along <= edges_[idx[-1] + 1])
                            pp = profile_consistency(work, dist, along, part, width, sigma, n_segments)
                            partial_ok = bool(pp and pp['positive'] >= 1.0 and pp['n'] >= 6 and pp['corr'] >= min_corr
                                              and pp['amp_scatter'] <= max_amp_scatter and pp['centre_rms'] <= 0.5)
                            if partial_ok: entry['partial'] = True; entry['lit_range'] = (float(edges_[idx[0]]), float(edges_[idx[-1] + 1])); entry['profile_partial'] = pp
                    keep &= partial_ok
                # a streak comes back down to the background on both sides. The
                # edge of the field or of a detector segment is a step: bright
                # on one side only
                offs = max(1.2*width, 3.0)
                band = lambda a, b: work[(dist > a) & (dist <= b) & np.isfinite(work) & (np.abs(along) <= np.abs(along[onl]).max())]
                left = band(-offs - 2, -offs); right = band(offs, offs + 2)
                if len(left) > 20 and len(right) > 20:
                    peak = np.median(work[onl])
                    # how far the line stands above the brighter of its two sides
                    rise = peak - max(np.median(left), np.median(right))
                    entry['step'] = float(1 - rise/max(peak, 1e-300))
                    keep &= entry['step'] < max_step
                    # the same on the image before the background was taken out.
                    # The side of a broad bright object (a saturated column, an
                    # edge-on galaxy) is a step there, and the background filter
                    # turns a step into a ridge. A streak rises above both sides.
                    # measured on the smooth background that the filter removed: a
                    # streak, or its neighbours in a train, are too narrow to be in it
                    rband = lambda a, b: smooth[(dist > a) & (dist <= b) & np.isfinite(smooth) & (np.abs(along) <= np.abs(along[onl]).max())]
                    rl = rband(-offs - 8, -offs); rr = rband(offs, offs + 8)
                    if len(rl) > 20 and len(rr) > 20:
                        jump = abs(np.median(rl) - np.median(rr))
                        entry["jump_peak"] = float(jump/max(peak, 1e-300))
                        # only a step that is bright in every pixel counts: offsets
                        # between detector segments are steps too, but at the noise level
                        entry["jump_sigma"] = float(jump/sigma)
                        keep &= (entry["jump_peak"] < max_jump) or (entry["jump_sigma"] < 5)
                else:
                    # nothing on one side: the line runs along the edge of the data
                    entry['step'] = np.inf
                    keep = False
            if along_fail and not partial_ok: keep = False
            # a satellite adds light: in every piece of the line it stands above the
            # image on both sides of it, before any filtering. Where the filter has
            # turned the edge or the slope of a galaxy into a ridge, the line is
            # fainter than its surroundings somewhere along it
            if keep and onl.sum() >= 8*n_segments:
                offs = max(1.2*width, 3.0); rng = entry.get('lit_range', (-np.inf, np.inf))
                pe = np.quantile(along[onl], np.linspace(0, 1, n_segments + 1)); worst = np.inf; rises = []
                # a clipped (saturated) pixel cannot be brighter than its neighbours:
                # pieces of the line are judged on unclipped pixels only
                top = np.nanmax(img); unclipped = np.isfinite(img) & (img < top - 1e-3*abs(top))
                for a_, b_ in zip(pe[:-1], pe[1:]):
                    if b_ < rng[0] or a_ > rng[1]: continue
                    seg_ = (along >= a_) & (along <= b_) & valid & unclipped          # stars, catalogued cores and clipped pixels left out
                    on_ = img[seg_ & (np.abs(dist) <= max(width/2, 1.5))]
                    sides = [img[seg_ & (dist > lo_) & (dist <= hi_)] for lo_, hi_ in ((-offs - 3, -offs), (offs, offs + 3))]
                    if len(on_) < 4 or min(len(q) for q in sides) < 4: continue
                    noise = 1.2533*sigma*np.sqrt(1/len(on_) + 0.25*(1/len(sides[0]) + 1/len(sides[1])))
                    rises.append((np.median(on_) - 0.5*sum(np.median(q) for q in sides))/noise)     # the mean of the two sides takes out a gradient
                    worst = min(worst, rises[-1])
                entry['min_rise_sigma'] = float(worst); entry['rises'] = [round(float(v), 1) for v in rises]
                # one piece may fail: a streak can end there, or meet the field edge or a star
                eff_rise = min_rise*min(nsigma/6.0, 1.0)
                entry['above_surroundings'] = bool(len(rises) < 3 or sorted(rises)[1] >= eff_rise)
                keep &= entry['above_surroundings']
            if keep and bands is not None:
                on = (np.abs(dist) <= max(width/2, 1.5)) & valid
                bs = []
                for bim in bands:
                    s = _mad(bim[valid & (np.abs(dist) > 3*max(width, 3))])
                    vals = bim[on]; vals = vals[np.isfinite(vals)]
                    bs += [np.median(vals)*np.sqrt(len(vals))/(1.2533*s) if len(vals) and s > 0 else 0.0]
                entry['band_snr'] = [float(q) for q in bs]
                # sunlight is in every band; allow one band to fail on noise
                keep = np.sum(np.array(bs) > 2) >= n_bands - 1
            if verbose:
                print('candidate angle %.2f rho %.1f snr %.1f width %.0f %s'
                      % (ang, centre, entry['snr'], width, 'kept' if keep else 'rejected'))
            if (not keep) and (rejected is not None):
                if width > max_width: why = 'too wide'
                elif width < min_width: why = 'single row or column'
                elif short and (snr < short_sigma or width < 3): why = 'weak line across a corner of the field'
                elif on_axis and not axis_ok: why = 'profile changes along a slicer direction'
                elif entry.get('edge_fraction', 0) > 0.5: why = 'runs along the edge of the field'
                elif snr < nsigma or (med_snr <= 0.5*nsigma and entry.get('lit_fraction', 0) >= min_lit): why = 'not along whole line'
                elif not entry.get('measurable', True): why = 'too few pixels on the line to check it'
                elif entry.get('along_galaxy'): why = 'long axis of a catalogued galaxy' if galaxies is not None else 'long axis of an extended object'
                elif not entry.get('ridge_ok', True): why = 'brightness changes along the line'
                elif entry.get('trimmed_snr', np.inf) <= 0.7*nsigma: why = 'carried by a bright patch'
                elif entry.get('lit_fraction', 1) < min_lit: why = 'only part of line lit'
                elif entry.get('unevenness', 0) > max_uneven: why = 'patchy along the line'
                elif entry.get('step', 0) >= max_step: why = 'edge, not a ridge'
                elif entry.get('jump_peak', 0) >= max_jump and entry.get('jump_sigma', 0) >= 5: why = 'side of a broad bright object'
                elif not entry.get('above_surroundings', True): why = 'fainter than its surroundings'
                else: why = 'not at all wavelengths'
                rejected.append(dict(entry, reason=why))
            if keep:
                streaks.append(entry)
            # hide it and look again; a broad feature (rejected as too wide) hides no
            # more than the widest streak would, so a streak crossing it is still found
            valid = valid & (np.abs(dist) > max(1.5*min(width, max_width), 6))

    search(np.arange(-90 + angle_step, 90 + 1e-9, angle_step) if angles is None else np.atleast_1d(angles), nsigma, int(round(2.5/angle_step)))
    # satellites launched together cross the field as a parallel train, so
    # once one streak is known the same direction is searched more deeply:
    # one angle instead of hundreds means far fewer chances of a false alarm
    if parallel_sigma and len(streaks):
        done = []
        for ang in [q['angle'] for q in streaks]:
            if any(abs(ang - d) < 1.0 for d in done):
                continue
            done += [ang]
            n0 = len(streaks)
            search(ang + np.arange(-1, 1.01, 0.25), parallel_sigma, 0)
            for q in streaks[n0:]:
                q['parallel_to'] = float(ang)
    return streaks


def field_angle(img):
    """
    Direction of the edges of the field of view in degrees (modulo 90), from
    the gradient directions along the outline of the finite pixels. For an
    image slicer this is the direction of the slicer stacks, which is what
    ``find_streaks`` wants as ``grid_angle`` when the rotator angle is not known.
    """
    m = gaussian_filter(np.isfinite(img).astype(float), 3); gy, gx = np.gradient(m); w = np.hypot(gx, gy); sel = w > 0.3*w.max()
    if sel.sum() < 50: return 0.0
    t = np.arctan2(gy[sel], gx[sel]); z = np.sum(w[sel]*np.exp(4j*t))                             # edges are 90 degrees apart: fold with 4x the angle
    return float(np.degrees(np.angle(z))/4 % 90)


def saturated_bands(img, level=0.97, min_length=100, min_elong=4.0, edge=12):
    """
    Bright streaks that are saturated (in the data, or by the stretch of a
    preview picture) into a wide flat band, which ``find_streaks`` does not
    accept (too wide, no ridge). ``img`` is scaled so saturation is 1.
    Finds connected groups of saturated pixels that are long (at least
    `min_length` pixels), at least `min_elong` times longer than wide, and
    straight (they fill their own length x width box), and that run off the
    field at both ends (within `edge` pixels of its outline), which a
    saturated galaxy disc does not, and that do not lie along the outline
    itself (a bright rim on the field). Returns a list of
    dicts like find_streaks: angle (deg), m, c (y = m x + c), width, length,
    snr (NaN: the brightness is unknown once saturated).
    """
    lab, n = label(np.nan_to_num(img) >= level); out = []; ny, nx = img.shape
    inside = binary_erosion(np.isfinite(img), iterations=edge, border_value=0)             # False within `edge` pixels of the field outline
    for k, sl in enumerate(find_objects(lab), 1):
        if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < 0.7*min_length: continue
        y, x = np.nonzero(lab[sl] == k); y = y + sl[0].start; x = x + sl[1].start; xm, ym = x.mean(), y.mean()
        cov = np.cov(np.vstack([x - xm, y - ym])); val, vec = np.linalg.eigh(cov); ux, uy = vec[:, 1]
        along = (x - xm)*ux + (y - ym)*uy; across = -(x - xm)*uy + (y - ym)*ux; length = np.ptp(along) + 1; width = len(x)/length      # mean width of the band
        if length < min_length or length < min_elong*width or np.ptp(across) + 1 > 2.0*width + 3: continue
        ends = [(int(round(xm + t*ux)), int(round(ym + t*uy))) for t in (along.min(), along.max())]
        if any(0 <= ex < nx and 0 <= ey < ny and inside[ey, ex] for ex, ey in ends): continue      # an end well inside the field: not a crossing streak
        if np.mean(inside[y, x]) < 0.5: continue                                                   # most of it within `edge` pixels of the outline: the bright rim of the field, not a streak
        if abs(ux) < 1e-6: ux = 1e-6
        m = uy/ux; out.append(dict(angle=float(np.degrees(np.arctan(m))), m=float(m), c=float(ym - m*xm), width=float(width), length=float(length), snr=np.nan, lit_fraction=1.0, unevenness=0.0, reason='saturated band'))
    return out


def clip_line_to_field(shape, angle=None, rho=None, m=None, c=None, valid=None, step=0.25):
    """
    Analytic intersection and valid-pixel chord of a line across an image.

    Accepts either Hesse form ``(angle, rho)`` (degrees from the x axis and
    signed perpendicular offset in pixels from the image centre) or
    ``(m, c)`` (``y = m x + c``). Works at every angle, including vertical
    lines (``|angle| = 90``).

    Returns a dict with ``in_frame``, ``angle``, ``rho``, ``m``, ``c``,
    ``frame_center`` ``(x, y)``, ``frame_length``, ``center`` ``(x, y)`` of
    the valid span, ``span_length`` (modelled trail length between the first
    and last valid pixels on the line), ``valid_length`` (arc length sitting
    on valid pixels, excluding interior gaps), and ``endpoints``
    ``((x0, y0), (x1, y1))`` of the valid span.
    """
    ny, nx = shape
    x0 = (nx - 1)/2.0; y0 = (ny - 1)/2.0
    if angle is None or rho is None:
        m_val = float(m)
        c_val = float(c)
        angle = float(np.degrees(np.arctan(m_val)))
        ar = np.radians(angle)
        rho = float((m_val*x0 + c_val - y0)*np.cos(ar))
    else:
        angle = float(angle)
        rho = float(rho)
        ar = np.radians(angle)
        if abs(np.cos(ar)) > 1e-8:
            m_val = float(np.tan(ar))
            c_val = float(y0 + rho/np.cos(ar) - m_val*x0)
        else:
            m_val = float(np.sign(np.sin(ar))*1e12)
            c_val = float(y0 - m_val*(x0 - rho*np.sin(ar)))
    ux = float(np.cos(ar)); uy = float(np.sin(ar))
    px = x0 - rho*uy; py = y0 + rho*ux
    s_lo, s_hi = -np.inf, np.inf
    for p, u, lo_b, hi_b in ((px, ux, -0.5, nx - 0.5), (py, uy, -0.5, ny - 0.5)):
        if abs(u) > 1e-12:
            t0 = (lo_b - p)/u; t1 = (hi_b - p)/u
            s_lo = max(s_lo, min(t0, t1))
            s_hi = min(s_hi, max(t0, t1))
        elif not (lo_b <= p <= hi_b):
            s_lo, s_hi = 1.0, -1.0
    if not (np.isfinite(s_lo) and np.isfinite(s_hi) and s_hi > s_lo):
        return dict(in_frame=False, angle=angle, rho=rho, m=m_val, c=c_val,
                    frame_center=(px, py), frame_length=0.0, center=(px, py),
                    span_length=0.0, valid_length=0.0, endpoints=((px, py), (px, py)))
    frame_length = float(s_hi - s_lo)
    s_fmid = 0.5*(s_lo + s_hi)
    f_center = (float(px + s_fmid*ux), float(py + s_fmid*uy))
    f_ends = ((float(px + s_lo*ux), float(py + s_lo*uy)),
              (float(px + s_hi*ux), float(py + s_hi*uy)))
    if valid is None:
        return dict(in_frame=True, angle=angle, rho=rho, m=m_val, c=c_val,
                    frame_center=f_center, frame_length=frame_length, center=f_center,
                    span_length=frame_length, valid_length=frame_length, endpoints=f_ends)
    valid_arr = np.asarray(valid, dtype=bool)
    n_pts = max(int(np.ceil(frame_length/step)), 1)
    ds = frame_length/n_pts
    ss = s_lo + (np.arange(n_pts) + 0.5)*ds
    xs = px + ss*ux; ys = py + ss*uy
    in_pix = (xs >= -0.5) & (xs < nx - 0.5) & (ys >= -0.5) & (ys < ny - 0.5)
    xi = np.clip(np.rint(xs).astype(int), 0, nx - 1)
    yi = np.clip(np.rint(ys).astype(int), 0, ny - 1)
    on = in_pix & valid_arr[yi, xi]
    valid_length = float(on.sum()*ds)
    if not on.any():
        return dict(in_frame=True, angle=angle, rho=rho, m=m_val, c=c_val,
                    frame_center=f_center, frame_length=frame_length, center=f_center,
                    span_length=0.0, valid_length=0.0, endpoints=f_ends)
    idx = np.flatnonzero(on)
    sv_lo = float(ss[idx[0]] - 0.5*ds)
    sv_hi = float(ss[idx[-1]] + 0.5*ds)
    span_length = float(sv_hi - sv_lo)
    sv_mid = 0.5*(sv_lo + sv_hi)
    v_center = (float(px + sv_mid*ux), float(py + sv_mid*uy))
    v_ends = ((float(px + sv_lo*ux), float(py + sv_lo*uy)),
              (float(px + sv_hi*ux), float(py + sv_hi*uy)))
    return dict(in_frame=True, angle=angle, rho=rho, m=m_val, c=c_val,
                frame_center=f_center, frame_length=frame_length, center=v_center,
                span_length=span_length, valid_length=valid_length, endpoints=v_ends)


def streak_length(valid, m=None, c=None, step=0.25, angle=None, rho=None):
    """
    Length in pixels of a streak line that lies on valid pixels.

    Accepts either ``(m, c)`` for ``y = m x + c`` or Hesse ``(angle, rho)``.
    Returns ``(length on valid pixels, length inside the image frame)``; the
    first, times the pixel scale and divided by the object's angular rate, is
    the time it spent in the field.
    """
    info = clip_line_to_field(valid.shape, angle=angle, rho=rho, m=m, c=c, valid=valid, step=step)
    return info['valid_length'], info['frame_length']


def streak_coefficients(streaks):
    """(n, 2) array of [slope, intercept] as used by ``sat_killer``."""
    if len(streaks) == 0:
        return np.zeros((0, 2))
    return np.array([[s['m'], s['c']] for s in streaks])

"""
Background offsets between MUSE detector segments.

MUSE splits its 1 arcmin field into 24 channels (IFUs) of 2.5" x 60". Each
channel is cut by an image slicer into 48 slices of 15" x 0.2", arranged as
four stacks of 12 slices side by side along the 60" length. Every channel has
its own spectrograph and detector, so imperfect flat fielding and sky
subtraction leave small background offsets between channels, stacks and
slices that change with wavelength. In a single-exposure cube they appear as
a regular grid of blocks.

This module finds that grid in a cube, measures the offset of every block in
wavelength bins (the same idea as the MUSE pipeline's slice autocalibration,
which does it on the pixel table where the segment identities are known), and
removes it. The block map can also be handed to the PSF photometry so each
block under a source gets its own background term.
"""
import numpy as np
from scipy.ndimage import binary_dilation

N_IFU = 24            # channels across the field
N_STACK = 4           # slicer stacks along each channel
IFU_WIDTH = 2.5       # arcsec
STACK_LENGTH = 15.0   # arcsec
SLICE_WIDTH = 0.2     # arcsec


def _nanmedian0(block):
    """
    ``np.nanmedian(block, axis=0)`` for a stack of images, much faster.

    NumPy falls back to a slow masked-array sort whenever a stack this short
    contains NaNs. In a cube nearly every pixel is either valid in all slices
    or in none, so the plain median handles those and only the few mixed
    pixels need the slow path.
    """
    block = np.asarray(block)
    flat = block.reshape(len(block), -1)
    nan = np.isnan(flat)
    nbad = nan.sum(axis=0)
    out = np.full(flat.shape[1], np.nan)
    full = nbad == 0
    if full.any():
        out[full] = np.median(flat[:, full], axis=0)
    mixed = (nbad > 0) & (nbad < len(flat))
    if mixed.any():
        out[mixed] = np.nanmedian(flat[:, mixed], axis=0)
    return out.reshape(block.shape[1:])


def source_mask(image, sigma=2.5, grow=4, extra=None):
    """
    Mask of pixels that should not be used to measure the background.

    Parameters
    ----------
    image : 2d array
        White-light image.
    sigma : float
        Pixels brighter than the median by this many (robust) standard
        deviations are masked.
    grow : int
        Number of pixels the mask is grown by.
    extra : 2d bool array, optional
        Additional pixels to mask, e.g. a satellite streak.

    Returns
    -------
    mask : 2d bool array
        True where a pixel is a source or invalid.
    """
    finite = np.isfinite(image)
    med = np.nanmedian(image)
    std = 1.4826*np.nanmedian(np.abs(image[finite] - med))
    for _ in range(3):
        keep = finite & (image < med + sigma*std)
        med = np.median(image[keep])
        std = 1.4826*np.median(np.abs(image[keep] - med))
    mask = finite & (image > med + sigma*std)
    if extra is not None:
        mask = mask | (np.asarray(extra) > 0)
    if grow > 0:
        mask = binary_dilation(mask, iterations=grow)
    return mask | ~finite


def _grid_coords(shape, theta):
    """Pixel coordinates across (p) and along (q) the channels."""
    ny, nx = shape
    yy, xx = np.indices(shape) + 0.5
    t = np.radians(theta)
    p = (xx - nx/2)*np.cos(t) + (yy - ny/2)*np.sin(t)
    q = -(xx - nx/2)*np.sin(t) + (yy - ny/2)*np.cos(t)
    return p, q


def _labels(shape, theta, p0, p_pitch, q0, q_pitch, level='stack', slice_width=1.0):
    """Label image for a grid at angle ``theta`` (degrees) from the x axis."""
    p, q = _grid_coords(shape, theta)
    ifu = np.floor((p - p0)/p_pitch).astype(int)
    stack = np.floor((q - q0)/q_pitch).astype(int)
    ifu -= ifu.min(); stack -= stack.min()
    if level == 'ifu':
        return ifu
    lab = ifu*(stack.max() + 1) + stack
    if level == 'stack':
        return lab
    if level == 'slice':
        # slices are narrow strips across each channel, one per stack
        sl = np.floor((p - p0)/slice_width).astype(int)
        sl -= sl.min()
        return sl*(stack.max() + 1) + stack
    raise ValueError("level must be 'ifu', 'stack' or 'slice'")


def _explained(image, good, lab):
    """Fraction of the background variance removed by per-block medians."""
    v = image[good]; l = lab[good]
    order = np.argsort(l, kind='stable')
    v = v[order]; l = l[order]
    edges = np.flatnonzero(np.diff(l)) + 1
    resid = np.concatenate([g - np.median(g) for g in np.split(v, edges)])
    total = np.var(v - np.median(v))
    return 1 - np.var(resid)/total if total > 0 else 0.0


def _step_contrast(image, good, theta, p0, p_pitch, width=6, gap=1):
    """
    Strength of a background step at every position along the channels.

    The image is averaged across each channel to give one profile per
    channel along its length. At each position the mean of the ``width``
    pixels above is compared with the mean of those below, squared, and
    summed over channels. A slowly varying baseline (gradients of real
    emission) is removed, leaving peaks at the stack boundaries.
    """
    from scipy.ndimage import median_filter
    p, q = _grid_coords(image.shape, theta)
    ifu = np.floor((p - p0)/p_pitch).astype(int)
    ifu -= ifu.min()
    qmin = np.floor(q.min())
    row = np.floor(q - qmin).astype(int)
    n_i = ifu.max() + 1; n_r = row.max() + 1
    idx = (ifu*n_r + row)[good]
    tot = np.bincount(idx, weights=image[good], minlength=n_i*n_r).reshape(n_i, n_r)
    cnt = np.bincount(idx, minlength=n_i*n_r).reshape(n_i, n_r).astype(float)
    csum = np.concatenate([np.zeros((n_i, 1)), np.cumsum(tot, axis=1)], axis=1)
    ccnt = np.concatenate([np.zeros((n_i, 1)), np.cumsum(cnt, axis=1)], axis=1)
    contrast = np.zeros(n_r)
    for r in range(width + gap, n_r - width - gap):
        lo = slice(r - gap - width, r - gap); hi = slice(r + gap, r + gap + width)
        n_lo = ccnt[:, lo.stop] - ccnt[:, lo.start]; n_hi = ccnt[:, hi.stop] - ccnt[:, hi.start]
        ok = (n_lo > 2*width) & (n_hi > 2*width)
        if ok.sum() < 3:
            continue
        step = (csum[ok, hi.stop] - csum[ok, hi.start])/n_hi[ok] - (csum[ok, lo.stop] - csum[ok, lo.start])/n_lo[ok]
        step = step - np.median(step)          # a gradient shifts every channel alike
        contrast[r] = np.mean(step**2)
    contrast = contrast - median_filter(contrast, size=4*width + 1)
    return contrast, qmin


def find_blocks(image, mask=None, posang=0.0, pixscale=0.2, level='stack', fit=True):
    """
    Locate the MUSE channel/stack grid in a white-light image.

    The grid has the design dimensions (24 channels of 2.5", four stacks of
    15"). Its orientation is taken from the rotator position angle, trying
    both that angle and the perpendicular one, and its position and pitch are
    refined by maximising the background variance explained by per-block
    medians.

    Parameters
    ----------
    image : 2d array
        White-light image of the cube.
    mask : 2d bool array, optional
        True for pixels to ignore (sources). Built with ``source_mask`` if
        not given.
    posang : float
        Rotator position angle in degrees (``ESO INS DROT POSANG``).
    pixscale : float
        Pixel scale in arcsec.
    level : {'stack', 'ifu', 'slice'}
        Granularity of the returned labels. 'stack' gives 24 x 4 blocks,
        'ifu' 24 strips, 'slice' one strip per 0.2" slice per stack.
    fit : bool
        Refine the grid position and pitch on the data.

    Returns
    -------
    labels : 2d int array
        Block index of each pixel.
    info : dict
        Grid parameters and ``explained``, the fraction of background
        variance the stack-level grid accounts for. A value near zero means
        the cube has no such pattern (e.g. a combination of rotated or
        dithered exposures) and the correction should not be used.
    """
    image = np.asarray(image, dtype=float)
    if mask is None:
        mask = source_mask(image)
    good = ~mask & np.isfinite(image)
    p_pitch = IFU_WIDTH/pixscale
    q_pitch = STACK_LENGTH/pixscale
    best = None
    for theta in [posang % 180, (posang + 90) % 180]:
        par = dict(theta=theta, p0=-N_IFU/2*p_pitch, p_pitch=p_pitch,
                   q0=-N_STACK/2*q_pitch, q_pitch=q_pitch)
        if fit:
            # channels first: they carry most of the pattern
            trials = []
            for pitch in p_pitch*np.linspace(0.97, 1.03, 13):
                for off in np.arange(-0.5, 0.5, 0.04)*p_pitch:
                    lab = _labels(image.shape, theta, -N_IFU/2*pitch + off, pitch, -1e6, 1e7, 'ifu')
                    trials.append((_explained(image, good, lab), pitch, -N_IFU/2*pitch + off))
            _, par['p_pitch'], par['p0'] = max(trials)
            # stacks: block medians are easily pulled by extended emission
            # here, so look for the positions of the steps themselves
            contrast, qmin = _step_contrast(image, good, theta, par['p0'], par['p_pitch'])
            trials = []
            for pitch in q_pitch*np.linspace(0.96, 1.04, 17):
                for off in np.arange(-0.5, 0.5, 0.5/q_pitch)*q_pitch:
                    q0 = -N_STACK/2*pitch + off
                    # include the two outer edges of the field: they are the
                    # strongest steps and anchor the grid
                    rows = np.round(q0 + pitch*np.arange(0, N_STACK + 1) - qmin).astype(int)
                    rows = rows[(rows > 0) & (rows < len(contrast))]
                    if len(rows) >= N_STACK:
                        trials.append((contrast[rows].sum(), pitch, q0))
            if len(trials) and (max(trials)[0] > 0):
                _, par['q_pitch'], par['q0'] = max(trials)
        score = _explained(image, good, _labels(image.shape, level='stack', **par))
        if (best is None) or (score > best[0]):
            best = (score, par)
    score, par = best
    labels = _labels(image.shape, level=level, slice_width=SLICE_WIDTH/pixscale, **par)
    info = dict(par, explained=score, level=level)
    return labels, info


def block_offsets(cube, labels, mask, n_wave_bins=20, min_pixels=30):
    """
    Background offset of every block in wavelength bins.

    Parameters
    ----------
    cube : 3d array, shape (n_wave, ny, nx)
    labels : 2d int array
        Block map from ``find_blocks``.
    mask : 2d bool array
        True for pixels to ignore.
    n_wave_bins : int
        Number of wavelength bins. Offsets are measured on the median image
        of each bin, which keeps them insensitive to sky-line residuals.
    min_pixels : int
        Blocks with fewer unmasked pixels than this get a zero offset.

    Returns
    -------
    offsets : 2d array, shape (n_wave_bins, n_blocks)
        Block median minus the field median, per wavelength bin.
    centres : 1d array
        Central slice index of each bin.
    """
    n = len(cube)
    n_wave_bins = int(min(n_wave_bins, n))
    edges = np.linspace(0, n, n_wave_bins + 1).astype(int)
    nlab = int(labels.max()) + 1
    good = ~mask
    lab = labels[good]
    order = np.argsort(lab, kind='stable')
    lab_sorted = lab[order]
    starts = np.flatnonzero(np.r_[True, np.diff(lab_sorted) > 0])
    ids = lab_sorted[starts]
    offsets = np.zeros((n_wave_bins, nlab))
    for b in range(n_wave_bins):
        im = _nanmedian0(cube[edges[b]:edges[b+1]])
        v = im[good][order]
        ref = np.nanmedian(v)
        for g, i in zip(np.split(v, starts[1:]), ids):
            g = g[np.isfinite(g)]
            if len(g) >= min_pixels:
                offsets[b, i] = np.median(g) - ref
    centres = 0.5*(edges[:-1] + edges[1:] - 1)
    return offsets, centres



def _boundaries(shape, grid, mask, width, gap=0.0):
    """
    Pixels either side of every boundary between adjacent stack-level blocks.

    Returns a list of (label_a, label_b, index_a, dist_a, index_b, dist_b)
    where the indices address the flattened image and the distances are
    measured from the boundary.
    """
    p, q = _grid_coords(shape, grid['theta'])
    fi = (p - grid['p0'])/grid['p_pitch']
    fs = (q - grid['q0'])/grid['q_pitch']
    ifu = np.floor(fi).astype(int); stack = np.floor(fs).astype(int)
    i0 = ifu.min(); s0 = stack.min(); ns = stack.max() - s0 + 1
    lab = ((ifu - i0)*ns + (stack - s0)).ravel()
    good = ~mask.ravel()
    ifu = ifu.ravel(); stack = stack.ravel()
    out = []
    # distance in pixels to the lower and upper boundary of each block
    for frac, pitch, w in [((fi - np.floor(fi)).ravel(), grid['p_pitch'], min(width, grid['p_pitch']/2)),
                           ((fs - np.floor(fs)).ravel(), grid['q_pitch'], min(width, grid['q_pitch']/2))]:
        across = pitch is grid['p_pitch']
        lo = frac*pitch; hi = (1 - frac)*pitch
        near_hi = good & (hi <= w) & (hi > gap)     # side a: just below a boundary
        near_lo = good & (lo < w) & (lo >= gap)     # side b: just above it
        step = ns if across else 1
        ia_all = np.flatnonzero(near_hi); ib_all = np.flatnonzero(near_lo)
        for la in np.unique(lab[ia_all]):
            lb = la + step
            if (not across) and ((la % ns) == ns - 1):
                continue                # top stack has no neighbour above
            ia = ia_all[lab[ia_all] == la]; ib = ib_all[lab[ib_all] == lb]
            if (len(ia) < 20) or (len(ib) < 20):
                continue
            out.append((la, lb, ia, -hi[ia], ib, lo[ib]))
    return out, lab.reshape(shape)


def _side_level(d, v, slope=True):
    """Level at the boundary (d=0) from a clipped linear fit, with its variance."""
    ok = np.isfinite(v)
    d = d[ok]; v = v[ok]
    if len(v) < 20:
        return np.nan, np.inf
    for _ in range(2):
        if slope and (np.ptp(d) > 1):
            c = np.polyfit(d, v, 1)
        else:
            c = np.array([0.0, np.mean(v)])
        r = v - np.polyval(c, d)
        sig = 1.4826*np.median(np.abs(r - np.median(r)))
        keep = np.abs(r) < 3*sig if sig > 0 else np.ones(len(r), bool)
        if keep.all() or keep.sum() < 20:
            break
        d = d[keep]; v = v[keep]
    n = len(v)
    dm = d.mean(); sdd = np.sum((d - dm)**2)
    var = np.var(r[keep] if keep.sum() >= 20 else r)*(1/n + (dm**2/sdd if (slope and sdd > 0) else 0))
    return c[1], var


def edge_offsets(images, grid, mask, width=6, detrend=(3, 1), gap=1.0, slope=False):
    """
    Block offsets from the steps at block boundaries.

    Real emission, however extended, is continuous across a slicer boundary,
    while the detector pattern jumps there. For every pair of adjacent blocks
    the step is the difference between the mean background in a narrow strip
    on each side of the boundary, so only pixels within ``width`` of a
    boundary are compared and a source filling a block cannot shift that
    block's offset as a whole. The steps are then solved for one offset per
    block. A gradient in real emission adds the same small amount to
    neighbouring steps, which builds up into a smooth trend of the offsets
    across the field; a low-order polynomial is therefore removed from the
    solution and left in the data. Sharply peaked emission (the inner coma
    of a comet) is not fully removed this way and should be masked.

    Parameters
    ----------
    images : 3d array, shape (n, ny, nx)
        Images (wavelength bins) to measure.
    grid : dict
        Grid parameters from ``find_blocks``.
    mask : 2d bool array
        True for pixels to ignore.
    width : float
        Width in pixels of the strips used on each side of a boundary.
    detrend : tuple of int
        Polynomial order removed from the offsets across and along the
        channels.
    gap : float
        Pixels next to the boundary that are skipped, because resampling
        onto the cube grid blurs the step.
    slope : bool
        Extrapolate a fitted slope to the boundary instead of comparing
        strip means. Removes gradients locally but is several times noisier,
        which in practice outweighs the benefit.

    Returns
    -------
    offsets : 2d array, shape (n, n_blocks)
    labels : 2d int array
        Stack-level block map the offsets refer to.
    """
    shape = images.shape[1:]
    pairs, labels = _boundaries(shape, grid, mask, width, gap)
    nlab = int(labels.max()) + 1
    counts = np.bincount(labels[~mask], minlength=nlab).astype(float)
    # block centres for the trend removal
    p, q = _grid_coords(shape, grid['theta'])
    pc = np.bincount(labels.ravel(), weights=p.ravel(), minlength=nlab)/np.maximum(np.bincount(labels.ravel(), minlength=nlab), 1)
    qc = np.bincount(labels.ravel(), weights=q.ravel(), minlength=nlab)/np.maximum(np.bincount(labels.ravel(), minlength=nlab), 1)
    pn = pc/max(np.abs(pc).max(), 1); qn = qc/max(np.abs(qc).max(), 1)
    T = np.array([pn**i*qn**j for i in range(detrend[0]+1) for j in range(detrend[1]+1)]).T
    offsets = np.zeros((len(images), nlab))
    for k, im in enumerate(images):
        flat = im.ravel()
        rows = []; rhs = []
        for la, lb, ia, da, ib, db_ in pairs:
            a, va = _side_level(da, flat[ia], slope)
            b, vb = _side_level(db_, flat[ib], slope)
            if not np.isfinite(a + b):
                continue
            row = np.zeros(nlab); row[lb] = 1; row[la] = -1
            rows.append(row); rhs.append([b - a, va + vb])
        if len(rows) == 0:
            continue
        A = np.array(rows); y, var = np.array(rhs).T
        # floor the variances so a noiseless boundary cannot dominate
        w = 1/np.sqrt(np.maximum(var, 1e-4*max(np.median(var), 1e-30)) + 1e-30)
        A = A*w[:, None]; y = y*w
        used = np.abs(A).sum(axis=0) > 0
        # a weak pull to zero fixes the overall level and any unconnected block
        eps = 1e-3*np.median(np.abs(A[A != 0]))
        A2 = np.vstack([A[:, used], eps*np.eye(used.sum())])
        sol = np.linalg.lstsq(A2, np.append(y, np.zeros(used.sum())), rcond=None)[0]
        wts = np.sqrt(counts[used])
        if used.sum() > T.shape[1] + 2:
            coef = np.linalg.lstsq(T[used]*wts[:, None], sol*wts, rcond=None)[0]
            sol = sol - T[used] @ coef
        else:
            sol = sol - np.average(sol, weights=np.maximum(counts[used], 1))
        offsets[k, used] = sol
    return offsets, labels


def offset_image(offsets, centres, labels, index):
    """Offset image for one wavelength slice, interpolated between the bins."""
    if len(centres) == 1:
        row = offsets[0]
    else:
        j = np.clip(np.searchsorted(centres, index) - 1, 0, len(centres) - 2)
        f = np.clip((index - centres[j])/(centres[j+1] - centres[j]), 0, 1)
        row = (1 - f)*offsets[j] + f*offsets[j+1]
    return row[labels]


def correct_cube(cube, image=None, mask=None, posang=0.0, pixscale=0.2,
                 level='stack', method='edges', n_wave_bins=20, min_explained=0.02,
                 edge_width=6, inplace=False):
    """
    Remove the detector block background pattern from a MUSE cube.

    Parameters
    ----------
    cube : 3d array, shape (n_wave, ny, nx)
    image : 2d array, optional
        White-light image used to find sources and the grid. Defaults to the
        mean of the cube.
    mask : 2d bool array, optional
        True for pixels to ignore when measuring the background. Sources are
        always added to it.
    posang : float
        Rotator position angle in degrees.
    pixscale : float
        Pixel scale in arcsec.
    level : {'stack', 'ifu', 'slice'}
        Granularity of the correction ('median' method only; 'edges' always
        works on the 24 x 4 stack-level blocks).
    method : {'edges', 'median'}
        'edges' measures the steps at block boundaries, so emission that is
        continuous across them (a coma, a galaxy, sky gradients) is left
        untouched even when it fills whole slices. 'median' uses the median
        level of each block; it has lower noise but subtracts any extended
        emission that fills a block, so use it only on fields that are
        mostly blank sky.
    n_wave_bins : int
        Number of wavelength bins the offsets are measured in.
    min_explained : float
        If the grid explains less than this fraction of the background
        variance the cube is returned unchanged.
    edge_width : float
        Strip width in pixels used on each side of a boundary ('edges').
    inplace : bool
        Modify ``cube`` instead of returning a corrected copy.

    Returns
    -------
    cube : 3d array
        Corrected cube.
    info : dict
        Grid parameters, ``labels``, ``offsets``, ``centres`` and
        ``applied``.
    """
    if image is None:
        image = np.nanmean(cube, axis=0)
    if method == 'edges':
        level = 'stack'
    elif method != 'median':
        raise ValueError("method must be 'edges' or 'median'")
    smask = source_mask(image, extra=mask)
    labels, info = find_blocks(image, smask, posang=posang, pixscale=pixscale, level=level)
    grid = {k: info[k] for k in ['theta', 'p0', 'p_pitch', 'q0', 'q_pitch']}
    info['labels'] = labels
    info['mask'] = smask
    info['method'] = method
    if info['explained'] < min_explained:
        info['applied'] = False
        return cube, info

    def measure(images, m):
        if method == 'edges':
            return edge_offsets(images, grid, m, width=edge_width)[0]
        return block_offsets(images, labels, m, n_wave_bins=len(images))[0]

    # a strong pattern can push whole blocks over the source threshold, so
    # flatten the white image once and rebuild the source mask from that
    white_off = measure(image[np.newaxis], smask)[0]
    smask = source_mask(image - white_off[labels], extra=mask)
    info['mask'] = smask

    n = len(cube)
    n_wave_bins = int(min(n_wave_bins, n))
    edges = np.linspace(0, n, n_wave_bins + 1).astype(int)
    binned = np.array([_nanmedian0(cube[edges[b]:edges[b+1]]) for b in range(n_wave_bins)])
    offsets = measure(binned, smask)
    if (method == 'edges') and (n_wave_bins >= 3):
        # the pattern changes slowly with wavelength, so share signal between
        # neighbouring bins to beat down the noise of the step measurements
        padded = np.vstack([offsets[:1], offsets, offsets[-1:]])
        offsets = 0.25*padded[:-2] + 0.5*padded[1:-1] + 0.25*padded[2:]
    centres = 0.5*(edges[:-1] + edges[1:] - 1)
    out = cube if inplace else np.array(cube, dtype=np.result_type(cube.dtype, np.float32))
    for i in range(len(out)):
        out[i] -= offset_image(offsets, centres, labels, i)
    info.update(offsets=offsets, centres=centres, applied=True)
    return out, info

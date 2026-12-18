"""
Trail PSF modelling for moving sources.

Provides the ``create_psf`` class, which builds and fits a trailed
point-spread function (Gaussian or Moffat profile convolved with a
motion line) suitable for both sidereal and non-sidereal tracked
exposures.  Also exposes the ``downSample2d`` helper.
"""
import numpy as np
import warnings
import matplotlib.pyplot as plt
from scipy.optimize import minimize, least_squares
from scipy import signal
from skimage.util.shape import view_as_windows
from copy import deepcopy
from astropy.modeling.functional_models import Gaussian2D
from scipy.ndimage import shift
from scipy.interpolate import griddata

def downSample2d(arr,sf):
    """
    Downsample an array by a factor of sf.

    Parameters
    ----------
    arr : 2d numpy array
        Input array to be downsampled.
    sf : int
        Downsample factor.

    Returns
    -------
    arr_ds : 2d numpy array
        Downsampled array.
    """
    isf2 = 1.0/(sf*sf)
    (A,B) = arr.shape
    windows = view_as_windows(arr, (sf,sf), step = sf)
    return windows.sum(3).sum(2)*isf2

class create_psf():
    def __init__(self,x,y,angle,length,alpha=3.8,beta=4.765,stddev=2,
                 repFact=10,verbose=False,psf_profile='gaussian'):
        """
        Create a PSF object that can be used for both non-siderial and sidrial tracking.
        This class is built from the TRIPPY package.

        Parameters
        ----------
        x : int or 1d numpy array
            x dimension of the PSF
        y : int or 1d numpy array
            y dimension of the PSF
        angle : float
            Angle of motion of the object in degrees.
        length : float
            Length of the exposure in the same units as the rate.
        alpha : float
            Alpha parameter of the moffat profile.
        beta : float
            Beta parameter of the moffat profile.
        stddev : float
            Standard deviation of the gaussian profile.
        repFact : int
            Replication factor for the PSF. PSF will be downsampled by this factor.
        verbose : bool
            Verbose output.
        psf_profile : str
            Profile of the PSF. Options are 'gaussian' or 'moffat'.

        Returns
        -------
        psf : object
            PSF object.

        Examples
        --------
        >>> psf = create_psf(100,100,angle=10,length=10,repFact=10)
        >>> psf.fit_psf(image)
        >>> psf.psf_fig()
        """
        self.A=None
        self.alpha=alpha
        self.beta=beta
        self.stddev = stddev
        self.chi=None
        self.rate = None
        self.angle = deepcopy(angle)
        self.angle_o = deepcopy(angle)
        self.length = deepcopy(length)
        self.length_o = deepcopy(length)
        self.wander_nodes = None
        self.wander_offsets = None
        self.source_x = 0
        self.source_y = 0
        self.trail_nodes = None
        self.trail_weights = None
        self.defocus_radius = 0.0
        self.obscuration = 0.14
        self._set_psf_profile(psf_profile)

        if type(x)!=type(np.ones(1)):
            self.x=np.arange(x)+0.5
            self.y=np.arange(y)+0.5
        elif len(x)==1:
            self.x=np.arange(x)+0.5
            self.y=np.arange(y)+0.5
        else:
            self.x=x*1.0+0.5
            self.y=y*1.0+0.5
        self.cent=np.array([len(self.y)/2.,len(self.x)/2.])
        self.centx=self.cent[1]
        self.centy=self.cent[0]
        self.repFact=repFact

        self.psf=np.ones([len(self.y),len(self.x)]).astype('float')

        self.inds=np.zeros((len(self.y),len(self.x),2)).astype('int')
        for ii in range(len(self.y)):
            self.inds[ii,:,1]=np.arange(len(self.x))
        for ii in range(len(self.x)):
            self.inds[:,ii,0]=np.arange(len(self.y))

        self.coords=self.inds+np.array([0.5,0.5])
        self.r=np.sqrt(np.sum((self.coords-self.cent)**2,axis=2))


        self.X=np.arange(len(self.x)*self.repFact)/float(self.repFact)+0.5/self.repFact
        self.Y=np.arange(len(self.y)*self.repFact)/float(self.repFact)+0.5/self.repFact
        self.XX, self.YY = np.meshgrid(self.X-self.centx,self.Y-self.centy)
        self.Inds=np.zeros((len(self.y)*self.repFact,len(self.x)*self.repFact,2)).astype('int')
        for ii in range(len(self.y)*self.repFact):
            self.Inds[ii,:,1]=np.arange(len(self.x)*self.repFact)
        for ii in range(len(self.x)*self.repFact):
            self.Inds[:,ii,0]=np.arange(len(self.y)*self.repFact)
        self.Coords=(self.Inds+np.array([0.5,0.5]))/float(self.repFact)

        self.R=np.sqrt(np.sum((self.Coords-self.cent)**2,axis=2))


        self.PSF=self.moffat(self.R)
        self.PSF/=np.sum(self.PSF)
        self.psf=downSample2d(self.PSF,self.repFact)

        self.fullPSF=None
        self.fullpsf=None


        self.shape=self.psf.shape

        self.aperCorrFunc=None
        self.aperCorrs=None
        self.aperCorrRadii=None
        self.lineAperCorrFunc=None
        self.lineAperCorrs=None
        self.lineAperCorrRadii=None

        self.verbose=verbose
        self.fitted=False

        self.lookupTable=None
        self.lookupF=None
        self.lookupR=None
        #self.rDist=None
        #self.fDist=None

        self.line2d=None
        #self.longPSF=None
        #self.longpsf=None

        self.bgNoise=None


        #from fitting a psf to a source
        self.model=None
        self.residual=None

        self.psfStars=None


    def _set_psf_profile(self,prof):
        """
        Set the PSF profile.

        Parameters
        ----------
        prof : str
            Profile of the PSF. Options are 'gaussian' or 'moffat'.

        """
        options = ['gaussian','moffat','defocus','empirical']
        if any(o in prof.lower() for o in options):
            self.psf_profile = prof
        else:
            m = f'{prof} is not an accepted option. Please choose from: {options}'
            raise ValueError(m)

    def moffat(self,rad):
        """
        Return a moffat profile evaluated at the radii in the input numpy array.

        Parameters
        ----------
        rad : 1d numpy array
            Radii at which to evaluate the moffat profile.

        Returns
        -------
        moffat : 1d numpy array
            Moffat profile evaluated at the input radii.
        """

        #normalized flux profile return 1.-(1.+(rad/self.alpha)**2)**(1.-self.beta)
        a2=self.alpha*self.alpha
        return (self.beta-1)/(np.pi*a2)*(1.+(rad/self.alpha)**2)**(-self.beta)
    
    # def moffat_sat(self, rad):
    #     #normalized flux profile return 1.-(1.+(rad/self.alpha)**2)**(1.-self.beta)
    #     a2=self.alpha*self.alpha
    #     return self.amp*(1.+(rad/self.alpha)**2)**(-self.beta)

    def gauss2d(self,x,y):
        """
        Return a 2d gaussian profile evaluated at the input x and y coordinates.

        Parameters
        ----------
        x : 2d numpy array
            x coordinates at which to evaluate the gaussian profile.
        y : 2d numpy array
            y coordinates at which to evaluate the gaussian profile.

        Returns
        -------
        g : 2d numpy array
            2d gaussian profile evaluated at the input coordinates.
        """
        g2d = Gaussian2D(x_stddev=self.stddev,y_stddev=self.stddev)
        g = g2d(x,y)
        return g


    def generate_line_psf(self,angle=None,length=None,shiftx=0,shifty=0, verbose=False):
        """
        Generate a PSF for a given angle and length.

        Parameters
        ----------
        angle : float
            Angle of the object relative to the x axis
        length : float
            Length of trail.
        shiftx : float
            Shift in the x direction.
        shifty : float
            Shift in the y direction.
        verbose : bool
            Verbose output.
        """

        if angle is not None:
            self.angle=angle
        if length is not None:
            self.length=length
        angr = self.angle*np.pi/180.


        self.line2d=self.PSF*0.0
        X, Y, wgt = self._line_samples(shiftx, shifty)
        np.add.at(self.line2d, (Y, X), wgt)

        self._make_profile()

        self.longPSF = signal.fftconvolve(self.profile,self.line2d,mode='same')
        self.longPSF *= np.sum(self.profile)/np.sum(self.longPSF)
        self.longPSF /= np.nansum(self.longPSF)
        self.longpsf = downSample2d(self.longPSF,self.repFact)
        self.longpsf /= np.nansum(self.longpsf)
        self._linepsf = downSample2d(self.line2d,self.repFact)

    def _line_samples(self, shiftx=0, shifty=0, weights=None):
        """
        Sample the motion line on the oversampled grid.

        The line is parameterised by distance along the trail rather than by
        x, so every angle (including vertical and >90 degree trails) is
        sampled uniformly. If ``trail_weights`` is set the samples carry the
        along-trail brightness profile, otherwise the trail is uniform.

        Returns
        -------
        X, Y : 1d int arrays
            Oversampled-grid indices of the in-bounds line samples.
        wgt : 1d float array
            Weight of each sample.
        """
        angr = self.angle*np.pi/180.
        n = int(np.ceil(abs(self.length)*self.repFact*2))
        if n < 2:
            s = np.zeros(1); u = np.full(1, 0.5)
        else:
            u = (np.arange(n)+0.5)/n
            s = (u-0.5)*self.length
        x = self.centx + shiftx + s*np.cos(angr)
        y = self.centy + shifty + s*np.sin(angr)
        if getattr(self,'wander_offsets',None) is not None:
            # centre line displaced perpendicular to the trail
            perp = np.interp(u, self.wander_nodes, self.wander_offsets)
            x = x - perp*np.sin(angr); y = y + perp*np.cos(angr)
        if weights is None:
            if self.trail_weights is not None:
                weights = np.interp(u, self.trail_nodes, self.trail_weights)
            else:
                weights = np.ones_like(u)
        X = np.floor(x*self.repFact).astype(int)
        Y = np.floor(y*self.repFact).astype(int)
        ny, nx = self.PSF.shape
        ind = (X >= 0) & (X < nx) & (Y >= 0) & (Y < ny)
        return X[ind], Y[ind], weights[ind]

    def _make_profile(self):
        """Evaluate the stationary (untrailed) profile on the oversampled grid."""
        if 'gaussian' in self.psf_profile:
            self.profile = self.gauss2d(self.XX,self.YY)
        elif 'moffat' in self.psf_profile:
            self.profile = self.moffat(self.R-np.min(self.R))
        elif 'defocus' in self.psf_profile:
            self.profile = self._defocus2d()
        elif 'empirical' in self.psf_profile:
            # round PSF measured from the streak: a sum of concentric Gaussians
            xv = self.XX[0]**2; yv = self.YY[:,0]**2
            if not (np.allclose(self.XX, self.XX[0][None,:]) and np.allclose(self.YY, self.YY[:,0][:,None])):
                r2 = self.XX**2 + self.YY**2
                self.profile = sum(a/(2*np.pi*sg**2)*np.exp(-r2/(2*sg**2))
                                   for a, sg in zip(self.psf_amps, self.psf_sigmas))
            else:
                # each Gaussian is a product of a function of x and one of y
                self.profile = sum(a/(2*np.pi*sg**2)*np.outer(np.exp(-yv/(2*sg**2)), np.exp(-xv/(2*sg**2)))
                                   for a, sg in zip(self.psf_amps, self.psf_sigmas))
        return self.profile

    def _defocus2d(self):
        """
        Out-of-focus point source: the telescope pupil (an annulus of outer
        radius ``defocus_radius`` pixels and inner radius ``obscuration``
        times that) blurred by Gaussian seeing of width ``stddev``.
        """
        from scipy.ndimage import gaussian_filter
        rep = self.repFact
        ny, nx = self.XX.shape
        h = int(np.ceil((self.defocus_radius + 5*self.stddev + 1)*rep))
        hy = min(h, ny//2); hx = min(h, nx//2)
        sl = (slice(ny//2-hy, ny//2+hy), slice(nx//2-hx, nx//2+hx))
        r = np.hypot(self.XX[sl], self.YY[sl])
        pupil = ((r <= self.defocus_radius) & (r >= self.obscuration*self.defocus_radius)).astype(float)
        if pupil.sum() == 0:
            pupil[np.unravel_index(np.argmin(r), r.shape)] = 1.0
        profile = np.zeros((ny, nx))
        profile[sl] = gaussian_filter(pupil, self.stddev*rep, mode='constant')
        return profile

    def fwhm(self):
        """Full width at half maximum of the stationary profile in pixels."""
        if 'moffat' in self.psf_profile:
            return 2*self.alpha*np.sqrt(2**(1/self.beta)-1)
        if 'defocus' in self.psf_profile:
            return max(2*self.defocus_radius, 2.3548*self.stddev)
        if 'empirical' in self.psf_profile:
            r = np.linspace(0, 6*np.max(self.psf_sigmas), 4000)
            p = sum(a/sg**2*np.exp(-r**2/(2*sg**2)) for a, sg in zip(self.psf_amps, self.psf_sigmas))
            return float(2*r[np.argmax(p < 0.5*p[0])])
        return 2.3548*self.stddev

    def _trail_basis(self, nodes, shiftx=0, shifty=0, kernel_radius=None, boxes=False):
        """
        Pixel-level images of the trail for a unit weight at each node.

        The along-trail brightness is piecewise linear between ``nodes``, so
        the trailed PSF for weights ``w`` is ``sum_j w[j]*basis[j]``. Each
        image is built with the same sampling and convolution conventions as
        ``generate_line_psf`` but convolved only in a box around its segment,
        so the cost does not grow with the stamp area.

        Parameters
        ----------
        nodes : 1d array
            Node positions as a fraction (0-1) of the trail length.
        kernel_radius : float, optional
            Radius in pixels at which the profile is truncated. Defaults to
            5 sigma (gaussian) or 6 FWHM (moffat), capped by the stamp size.

        Returns
        -------
        basis : array, shape (len(nodes), ny, nx)
        """
        rep = self.repFact
        profile = self._make_profile()
        ny, nx = profile.shape
        cy = (ny-1)//2; cx = (nx-1)//2
        if kernel_radius is None:
            if 'moffat' in self.psf_profile:
                kernel_radius = 6*self.fwhm()
            elif 'defocus' in self.psf_profile:
                kernel_radius = self.defocus_radius + 5*self.stddev + 1
            elif 'empirical' in self.psf_profile:
                big = np.max(self.psf_sigmas[self.psf_amps > 0.005]) if np.any(self.psf_amps > 0.005) else np.max(self.psf_sigmas)
                kernel_radius = 4*big + 1
            else:
                kernel_radius = 5*self.stddev + 1
        R = int(min(np.ceil(kernel_radius*rep), cy, cx))
        kern = profile[cy-R:cy+R+1, cx-R:cx+R+1]

        nodes = np.asarray(nodes, dtype=float)
        K = len(nodes)-1 if boxes else len(nodes)
        n = int(np.ceil(abs(self.length)*self.repFact*2))
        u = (np.arange(max(n,1))+0.5)/max(n,1)
        basis = np.zeros((K, len(self.y), len(self.x)))
        eye = np.eye(K)
        for j in range(K):
            if boxes:
                # uniform section between two edges instead of a hat at a node
                hat = ((u >= nodes[j]) & (u < nodes[j+1])).astype(float)
            else:
                hat = np.interp(u, nodes, eye[j])
            X, Y, w = self._line_samples(shiftx, shifty, weights=hat)
            keep = w > 0
            if not np.any(keep):
                continue
            X = X[keep]; Y = Y[keep]; w = w[keep]
            x0 = max(((X.min()-R)//rep)*rep, 0); x1 = min(-((-(X.max()+R+1))//rep)*rep, nx)
            y0 = max(((Y.min()-R)//rep)*rep, 0); y1 = min(-((-(Y.max()+R+1))//rep)*rep, ny)
            local = np.zeros((y1-y0, x1-x0))
            np.add.at(local, (Y-y0, X-x0), w)
            conv = signal.fftconvolve(local, kern, mode='same')
            basis[j, y0//rep:y1//rep, x0//rep:x1//rep] = downSample2d(conv, rep)
        return basis

    def fit_cross_profile(self, image, half_width=15, obscuration=None, min_delta_aic=10,
                          angle_bound=3.0):
        """
        Fit the cross-track profile of a long streak from the streak itself.

        A satellite is close enough to be out of focus when the telescope is
        focused at infinity, so its streak is wider and flatter than the
        stellar PSF. The cross-section of the streak is modelled as the
        projection of a defocused pupil (annulus) blurred by Gaussian seeing,
        and compared with a plain Gaussian. The defocused model is adopted
        only when it lowers the AIC by more than ``min_delta_aic``; otherwise
        the Gaussian width is updated and the profile stays Gaussian. The
        perpendicular offset of the streak from the stamp centre and a
        correction to its angle are fitted too; the offset is stored in
        ``source_x``/``source_y`` and ``angle`` is updated.

        Parameters
        ----------
        image : 2d array
            Stamp containing the streak, matching the PSF stamp shape.
        half_width : float
            Half-width in pixels of the band around the streak that is fitted.
        obscuration : float, optional
            Central obscuration of the telescope as a fraction of the
            aperture. Defaults to ``self.obscuration``.
        min_delta_aic : float
            AIC improvement needed to prefer the defocused profile.
        angle_bound : float
            Largest correction to the streak angle in degrees. 0 keeps the
            angle fixed.

        Returns
        -------
        result : dict
            Fitted parameters and AIC of both models.
        """
        if obscuration is not None:
            self.obscuration = obscuration
        eps = self.obscuration
        image = np.asarray(image, dtype=float)
        yy, xx = np.indices(image.shape)
        angr = np.radians(self.angle)
        dx = xx + 0.5 - self.centx; dy = yy + 0.5 - self.centy
        u = dx*np.cos(angr) + dy*np.sin(angr)
        v = -dx*np.sin(angr) + dy*np.cos(angr)
        sel = (np.abs(u) < abs(self.length)/2) & (np.abs(v) < half_width) & np.isfinite(image)
        if sel.sum() < 50:
            raise ValueError('Too few pixels along the streak to fit a cross profile')
        u = u[sel]; v = v[sel]; d = image[sel]
        dx = dx[sel]; dy = dy[sel]
        # the brightness along the streak is solved per bin inside the fit, so
        # the cross profile is not smeared by it
        edge = np.abs(v) > 0.7*half_width
        b0 = np.median(d[edge]) if edge.sum() > 10 else np.median(d)
        nbin = max(int(abs(self.length)//8), 1)
        ubin = np.clip(((u/abs(self.length) + 0.5)*nbin).astype(int), 0, nbin-1)

        def lsf(vv, radius, sig):
            """Projected annulus convolved with a Gaussian, unit area."""
            if radius < 0.05:
                return np.exp(-0.5*(vv/sig)**2)/(sig*np.sqrt(2*np.pi))
            step = min(sig, radius)/8
            n = int(np.ceil((radius + 6*sig)/step))
            g = np.arange(-n, n+1)*step
            chord = 2*np.sqrt(np.clip(radius**2 - g**2, 0, None)) \
                    - 2*np.sqrt(np.clip((eps*radius)**2 - g**2, 0, None))
            chord /= chord.sum()*step
            k = np.exp(-0.5*(g/sig)**2); k /= k.sum()
            return np.interp(vv, g, np.convolve(chord, k, mode='same'), left=0, right=0)

        wand = 0.0
        if getattr(self,'wander_offsets',None) is not None:
            wand = np.interp(u/self.length + 0.5, self.wander_nodes, self.wander_offsets)

        def resid(par, use_radius):
            radius = par[4] if use_radius else 0.0
            ang = angr + par[3]
            vv = -dx*np.sin(ang) + dy*np.cos(ang) - wand
            g = lsf(vv - par[1], radius, par[0])
            amp = np.bincount(ubin, weights=(d - par[2])*g, minlength=nbin) \
                  / np.maximum(np.bincount(ubin, weights=g*g, minlength=nbin), 1e-300)
            return d - (np.clip(amp, 0, None)[ubin]*g + par[2])

        sig0 = float(np.clip(self.stddev, 0.5, half_width/3))
        ab = max(np.radians(angle_bound), 1e-9)
        lo = [0.3, -half_width/2, -np.inf, -ab]; hi = [half_width/2, half_width/2, np.inf, ab]
        # angles are tiny in radians, so tell the solver their natural step
        xs = [1, 1, max(abs(b0), 1e-6), 1/max(abs(self.length), 1)]
        gfit = least_squares(resid, [sig0, 0, b0, 0], bounds=(lo, hi),
                             x_scale=xs, args=(False,))
        best = None
        for r0 in [1.0, half_width/4, half_width/2]:
            start = [min(sig0, 1.5), gfit.x[1], gfit.x[2], gfit.x[3], r0]
            f = least_squares(resid, start, bounds=(lo+[0.0], hi+[half_width]),
                              x_scale=xs+[1], args=(True,))
            if (best is None) or (f.cost < best.cost):
                best = f
        n = len(d)
        aic_g = n*np.log(2*gfit.cost/n) + 2*(4+nbin)
        aic_d = n*np.log(2*best.cost/n) + 2*(5+nbin)
        use_defocus = (aic_g - aic_d) > min_delta_aic
        fit = best if use_defocus else gfit
        # the fit sees pixel-averaged data; a unit pixel projected onto any
        # direction adds 1/12 px^2 of variance, which the renderer adds back
        self.stddev = float(np.sqrt(max(fit.x[0]**2 - 1/12, 0.09)))
        self.seeing_stddev = self.stddev
        if use_defocus:
            self.defocus_radius = float(fit.x[4])
            self.psf_profile = 'defocus'
        else:
            self.defocus_radius = 0.0
            if 'defocus' in self.psf_profile:
                self.psf_profile = 'gaussian'
        v0 = float(fit.x[1])
        dang = float(np.degrees(fit.x[3]))
        self.angle = self.angle + dang
        angr = np.radians(self.angle)
        self.source_x = -v0*np.sin(angr); self.source_y = v0*np.cos(angr)
        self.cross_fit = dict(profile=self.psf_profile, stddev=self.stddev,
                              defocus_radius=self.defocus_radius, offset=v0,
                              angle=self.angle, angle_correction=dang,
                              aic_gaussian=aic_g, aic_defocus=aic_d,
                              gaussian_sigma=float(gfit.x[0]))
        self.generate_line_psf()
        return self.cross_fit

    def fit_empirical_psf(self, image, half_width=None, n_components=7, n_iter=8):
        """
        Measure the PSF from the streak itself.

        A streak is the PSF added to the image at every position the source
        passed through, so its profile across the track is the PSF summed
        along the direction of motion. That profile is measured here from
        all the pixels of the streak (the brightness along the track is
        solved alongside it, so variations in brightness do not smear it) and
        written as a sum of Gaussians of fixed widths with non-negative
        amplitudes. The same amplitudes and widths describe a round 2D PSF
        exactly, because the sum of a round Gaussian along a line is a
        Gaussian of the same width. No functional form is assumed beyond the
        PSF being round.

        Sets the profile to 'empirical' and returns a dict with the
        component ``sigmas`` and ``amps`` and the measured profile.
        """
        from scipy.optimize import nnls
        image = np.asarray(image, dtype=float)
        s0 = float(self.fwhm()/2.3548)
        if half_width is None:
            half_width = max(15.0, 6*s0)
        yy, xx = np.indices(image.shape)
        angr = np.radians(self.angle)
        dx = xx + 0.5 - self.centx - self.source_x; dy = yy + 0.5 - self.centy - self.source_y
        u = dx*np.cos(angr) + dy*np.sin(angr)
        v = -dx*np.sin(angr) + dy*np.cos(angr)
        if getattr(self, 'wander_offsets', None) is not None:
            v = v - np.interp(u/abs(self.length) + 0.5, self.wander_nodes, self.wander_offsets)
        sel = (np.abs(u) < abs(self.length)/2) & (np.abs(v) < half_width) & np.isfinite(image)
        if sel.sum() < 200:
            raise ValueError('Too few pixels along the streak to measure a PSF')
        u = u[sel]; v = v[sel]; d = image[sel]
        nbin = max(int(abs(self.length)//8), 1)
        ubin = np.clip(((u/abs(self.length) + 0.5)*nbin).astype(int), 0, nbin-1)
        sig = s0*np.geomspace(0.4, 5.0, n_components)
        sig = sig[sig < half_width/2.5]
        # what a pixel records is the profile averaged over its own width
        G = np.array([np.exp(-v**2/(2*(sg**2 + 1/12.0)))/np.sqrt(2*np.pi*(sg**2 + 1/12.0)) for sg in sig]).T
        amps = np.exp(-0.5*(np.log(sig/s0)/0.5)**2); amps /= amps.sum()
        edge = np.abs(v) > 0.75*half_width
        b = float(np.median(d[edge])) if edge.sum() > 10 else float(np.median(d))
        A = np.ones(nbin)
        for _ in range(n_iter):
            prof = G @ amps
            # brightness of each stretch of track, and the background, given the profile
            num = np.bincount(ubin, weights=prof*(d - b), minlength=nbin)
            den = np.bincount(ubin, weights=prof*prof, minlength=nbin)
            A = np.where(den > 0, num/np.maximum(den, 1e-300), 0.0)
            A = np.clip(A, 0, None)
            # profile and background, given the brightness
            M = np.column_stack([G*A[ubin][:, None], np.ones(len(d))])
            scale = np.abs(d).max() if np.abs(d).max() > 0 else 1.0
            sol_p, _ = nnls(np.column_stack([M[:, :-1], np.ones(len(d)), -np.ones(len(d))])/1.0, d)
            amps = sol_p[:len(sig)]; b = sol_p[len(sig)] - sol_p[len(sig)+1]
            tot = amps.sum()
            if tot <= 0:
                raise ValueError('Could not measure a PSF from the streak')
            amps = amps/tot
        self.psf_sigmas = sig; self.psf_amps = amps
        self.psf_profile = 'empirical'
        self.stddev = float(np.sqrt(np.sum(amps*sig**2)))
        model = (G @ amps)*A[ubin] + b
        self.empirical_fit = dict(sigmas=sig, amps=amps, background=b, v=v,
                                  data=np.where(A[ubin] > 0, (d - b)/np.maximum(A[ubin], 1e-300), np.nan),
                                  model=G @ amps, rms=float(np.std(d - model)), fwhm=self.fwhm())
        self.generate_line_psf()
        return self.empirical_fit

    def fit_wander(self, image, node_spacing=None, half_width=None, n_iter=12):
        """
        Fit departures of the streak centre from a straight line.

        Atmospheric image motion (the tip-tilt part of the same turbulence
        that causes scintillation) displaces the image as the source crosses
        the field, so a long streak wiggles about its fitted line by a pixel
        or so. The cross-track centre is measured in bins along the streak
        with a matched Gaussian-weighted centroid, and a penalised smoother
        weighted by the centroid errors is drawn through the bins, so a faint
        streak whose centroids are consistent with a line stays straight.
        The result is stored in ``wander_nodes``/``wander_offsets`` (pixels,
        perpendicular to the trail, on top of ``source_x``/``source_y``) and
        is used whenever the trailed PSF is rendered.

        Parameters
        ----------
        image : 2d array
            Stamp containing the streak. NaN pixels are ignored.
        node_spacing : float, optional
            Bin length along the streak in pixels. Defaults to 2 FWHM, at
            least 8 px.
        half_width : float, optional
            Half-width of the band around the streak that is used.

        Returns
        -------
        offsets : 1d array or None
            Perpendicular offset at each node, None if the streak is too
            short to fit.
        """
        self.wander_nodes = None; self.wander_offsets = None
        image = np.asarray(image, dtype=float)
        yy, xx = np.indices(image.shape)
        angr = np.radians(self.angle)
        dx = xx + 0.5 - self.centx - self.source_x; dy = yy + 0.5 - self.centy - self.source_y
        u = dx*np.cos(angr) + dy*np.sin(angr)
        v = -dx*np.sin(angr) + dy*np.cos(angr)
        L = abs(self.length)
        sig = float(np.sqrt(self.stddev**2 + (self.defocus_radius/2)**2 + 1/12))
        if half_width is None:
            half_width = max(5*sig, 8.0)
        if node_spacing is None:
            node_spacing = max(2*2.355*sig, 8.0)
        K = int(L//node_spacing)
        sel = (np.abs(u) < L/2) & (np.abs(v) < half_width) & np.isfinite(image)
        if (K < 5) | (sel.sum() < 50):
            self.generate_line_psf()
            return None
        u = u[sel]; v = v[sel]; d = image[sel]
        edge = np.abs(v) > 0.7*half_width
        b = np.median(d[edge]) if edge.sum() > 10 else np.median(d)
        noise = 1.4826*np.median(np.abs(d[edge] - b)) if edge.sum() > 10 else np.std(d)
        d = d - b
        kb = np.clip(((u/self.length + 0.5)*K).astype(int), 0, K-1)
        c = np.zeros(K)
        for it in range(n_iter):
            dv = v - c[kb]
            w = np.exp(-0.5*(dv/sig)**2)
            den = np.bincount(kb, weights=w*d, minlength=K)
            num = np.bincount(kb, weights=w*d*dv, minlength=K)
            good = den > 0
            # a matched Gaussian window halves the measured offset
            c[good] = np.clip(c[good] + 2*num[good]/den[good], -half_width/2, half_width/2)
        dv = v - c[kb]; w = np.exp(-0.5*(dv/sig)**2)
        den = np.bincount(kb, weights=w*d, minlength=K)
        err = 2*max(noise, 1e-300)*np.sqrt(np.bincount(kb, weights=(w*dv)**2, minlength=K))
        npx = np.bincount(kb, minlength=K)
        # a bin with part of its profile masked has a lopsided centroid
        good = (den > 0) & (npx > 0.9*np.median(npx))
        err = np.where(good, err/np.where(good, den, 1.0), np.inf)
        err = np.clip(err, 0.02, None)  # centroids are not better than this
        if good.sum() < 5:
            self.generate_line_psf()
            return None
        centres = (np.arange(K) + 0.5)/K
        # penalised smoother: the stiffest curve that still fits the centroids
        # to within their errors. Unmeasured bins are bridged linearly.
        wt = np.where(good, 1/err**2, 0.0)
        D2 = np.diff(np.eye(K), n=2, axis=0)
        P = D2.T @ D2
        z = None
        for lam in np.logspace(8, -2, 21)*np.median(wt[good]):
            z = np.linalg.solve(np.diag(wt) + lam*P + 1e-12*np.eye(K), wt*c)
            if np.sum(wt*(c - z)**2) <= good.sum():
                break
        z = np.clip(z, c[good].min(), c[good].max())
        nodes = np.concatenate([[0.0], centres, [1.0]])
        self.wander_nodes = nodes
        self.wander_offsets = np.concatenate([[z[0]], z, [z[-1]]])
        self.wander_raw = (centres, np.where(good, c, np.nan), err)
        self.generate_line_psf()
        return self.wander_offsets

    def fit_trail_weights(self, cutouts, node_spacing=None, prior='uniform',
                          scint_sigma=None, offsets=None, fit_pos=True,
                          n_iter=15, kernel_radius=None):
        """
        Fit the along-trail brightness profile of the trailed PSF.

        A uniform line assumes the source had constant brightness while it
        moved across the detector. Scintillation, transparency and seeing
        changes (and, for satellites, glints and tumbling) modulate the flux
        in time, which maps onto position along the trail. Here the trail
        brightness is a piecewise-linear function of position whose node
        values are solved by regularised linear least squares, jointly over
        all the supplied sources (the modulation is common mode across a
        narrow field), with each source keeping its own flux and background.

        The amplitude of the modulation is treated as a Gaussian prior on the
        node values. ``scint_sigma`` fixes it (e.g. from
        ``scintillation_sigma``); if None it is estimated from the data, so
        that a trail with no detectable modulation shrinks back to uniform.

        Parameters
        ----------
        cutouts : array, shape (ny, nx) or (n_sources, ny, nx)
            Image stamps centred on trailed sources, matching the PSF stamp.
        node_spacing : float, optional
            Node separation along the trail in pixels. Defaults to the FWHM,
            the finest scale the PSF leaves well constrained.
        prior : {'uniform', 'smooth'}
            'uniform' shrinks node values towards a constant trail, which
            suits white modulation such as scintillation on stars. 'smooth'
            penalises curvature instead, which suits slowly varying sources
            such as satellites.
        scint_sigma : float, optional
            Fractional rms of the modulation per node ('uniform' prior only).
        offsets : array, shape (n_sources, 2), optional
            Known (x, y) sub-pixel offsets of each source.
        fit_pos : bool
            Fit each source position first when ``offsets`` is not given.
        n_iter : int
            Number of alternating iterations.

        Returns
        -------
        weights : 1d array
            Node values, normalised to a mean of 1.
        """
        from scipy.optimize import lsq_linear
        cuts = np.array(cutouts, dtype=float)
        if cuts.ndim == 2:
            cuts = cuts[np.newaxis]
        S = len(cuts)
        if node_spacing is None:
            node_spacing = self.fwhm()
        K = int(round(abs(self.length)/node_spacing)) + 1
        if K < 3:
            # trail is unresolved, nothing to fit
            self.trail_nodes = None; self.trail_weights = None
            self.generate_line_psf()
            return None
        nodes = np.linspace(0, 1, K)

        self.trail_nodes = None; self.trail_weights = None
        if offsets is None:
            offsets = np.zeros((S,2))
            if fit_pos:
                self.source_x = 0; self.source_y = 0
                for i in range(S):
                    self.fit_pos(cuts[i] - np.nanmedian(cuts[i]), data=False)
                    offsets[i] = [self.source_x, self.source_y]
                self.source_x = 0; self.source_y = 0
        offsets = np.atleast_2d(offsets)

        good = np.isfinite(cuts)
        npix = good.reshape(S,-1).sum(axis=1).astype(float)
        d = np.where(good, cuts, 0.0).reshape(S,-1)
        B = np.zeros((S, K, d.shape[1]))
        full = np.zeros(K); seen = np.zeros(K)
        for i in range(S):
            b = self._trail_basis(nodes, offsets[i,0], offsets[i,1], kernel_radius)
            full += b.reshape(K,-1).sum(axis=1)
            B[i] = b.reshape(K,-1) * good[i].ravel()
            seen += B[i].sum(axis=1)
        norm = B.sum(axis=(1,2)).mean() / K
        B /= norm  # uniform weights of 1 give a unit-sum PSF

        # a node mostly hidden by masked pixels or the edge of the data is not
        # measured: tie it to the measured nodes around it instead of fitting it
        typical = np.median(full[full > 0]) if np.any(full > 0) else 1.0
        hidden = seen < 0.5*np.maximum(full, 0.5*typical)
        nodes_all = nodes; tie = None
        if hidden.any() and (~hidden).sum() >= 3:
            vis = np.where(~hidden)[0]
            tie = np.array([np.interp(nodes, nodes[vis], e) for e in np.eye(len(vis))]).T
            B = np.einsum('kf,ikp->ifp', tie, B)
            K = len(vis)
        self.trail_hidden = hidden

        if prior == 'smooth':
            D2 = np.diff(np.eye(K), n=2, axis=0)
            P = D2.T @ D2
            rank = K - 2
        elif prior == 'uniform':
            P = np.eye(K)
            rank = K
        else:
            raise ValueError("prior must be 'uniform' or 'smooth'")

        w = np.ones(K)
        flux = np.zeros(S); bkg = np.zeros(S); var = np.ones(S)
        fixed = (scint_sigma is not None) and (prior == 'uniform')
        tau = 1/scint_sigma**2 if fixed else 1.0  # prior precision
        BtB = np.einsum('ikp,ilp->ikl', B, B)
        Bt1 = B.sum(axis=2)
        Btd = np.einsum('ikp,ip->ik', B, d)
        sd = d.sum(axis=1)
        m0 = np.ones(K) if prior == 'uniform' else np.zeros(K)
        for it in range(n_iter):
            # flux and background of each source for the current profile
            for i in range(S):
                p = w @ B[i]
                A = np.array([[p @ p, p.sum()],[p.sum(), npix[i]]])
                try:
                    flux[i], bkg[i] = np.linalg.solve(A, [p @ d[i], sd[i]])
                except np.linalg.LinAlgError:
                    flux[i], bkg[i] = 0.0, 0.0
                r = (d[i] - flux[i]*p - bkg[i]) * good[i].ravel()
                var[i] = max((r @ r)/max(npix[i]-K-2, 1), 1e-300)
            # profile and backgrounds for the current fluxes
            H = np.zeros((K+S, K+S)); g = np.zeros(K+S)
            fv = flux/var
            H[:K,:K] = np.einsum('i,ikl->kl', flux*fv, BtB) + tau*P
            H[:K,K:] = (Bt1 * fv[:,np.newaxis]).T
            H[K:,:K] = H[:K,K:].T
            H[K:,K:] = np.diag(npix/var)
            g[:K] = np.einsum('i,ik->k', fv, Btd) + tau*(P @ m0)
            g[K:] = sd/var
            H[np.diag_indices(K+S)] += 1e-12*np.trace(H)/(K+S)
            L = np.linalg.cholesky(H)
            lb = np.append(np.zeros(K), np.full(S,-np.inf))
            sol = lsq_linear(L.T, np.linalg.solve(L, g), bounds=(lb, np.inf))
            w = sol.x[:K]
            C = np.linalg.inv(H)[:K,:K]
            scale = w.mean()
            if scale <= 0:
                w = np.ones(K); break
            w = w/scale; C = C/scale**2
            # update the prior strength from the scatter of the node values
            if not fixed:
                dw = w - m0
                tau = rank / max(dw @ P @ dw + np.trace(C @ P), 1e-12)

        err = np.sqrt(np.diag(C))
        if tie is not None:
            w = tie @ w
            err = np.sqrt(np.diag(tie @ C @ tie.T))
            err = err/w.mean(); w = w/w.mean()
        self.trail_nodes = nodes_all
        self.trail_weights = w
        self.trail_weight_err = err
        self.trail_prior_sigma = 1/np.sqrt(tau)
        self.trail_fluxes = flux*scale
        self.trail_offsets = offsets
        self.generate_line_psf()
        return w

    def clear_trail_weights(self):
        """Return to a uniform trail."""
        self.trail_nodes = None
        self.trail_weights = None
        self.generate_line_psf()

    def psf_fig(self):
        """
        Plot the PSF.
        """
        plt.figure()
        plt.imshow(self.longpsf,origin='lower')
        plt.colorbar()

    def minimizer(self,coeff,image):
        """
        Minimizer function for fitting a PSF to an image.

        Parameters
        ----------
        coeff : 1d numpy array
            Parameters for the minimizer.
        image : 2d numpy array
            Image to fit the PSF to.

        Returns
        -------
        residual : float
            Residual of the minimizer.
        """
        #print(coeff)
        if  'moffat' in self.psf_profile:
            self.alpha = coeff[0]
            self.beta = coeff[1]
            self.length = coeff[2]
            self.angle = coeff[3]
            self.source_x = coeff[4]
            self.source_y = coeff[5]
            floor = coeff[6]
        elif 'gaussian' in self.psf_profile:
            self.stddev = coeff[0]
            self.length = coeff[1]
            self.angle = coeff[2]
            self.source_x = coeff[3]
            self.source_y = coeff[4]
            floor = coeff[5]
        self.generate_line_psf(shiftx = self.source_x, shifty = self.source_y)
        psf = self.longpsf / np.nansum(self.longpsf) # type: ignore
        
        diff = abs(image - (psf + floor)) #// *add floor
        residual = np.nansum(diff)
        #self.residual = residual
        return np.exp(residual)


    def fit_psf(self,image,limx=10,limy=10):  #TODO add stars T/F param
        """
        Fit a PSF profile to the input image.

        Parameters
        ----------
        image : numpy array
            image of target to fit the PSF to 
        limx : float
            limit for fitting in the x shift 
        limy : float
            limit for fitting in the y shift 
        """
        

        image -= np.nanmedian(image)
        normimage = image / np.nansum(image)
        # anglebs = [self.angle_o*0.6,self.angle_o*1.4] #* Stars might want this
        # anglebs = [self.angle+np.radians(5), self.angle-np.radians(5)] #! This self.angle is actually in degrees!!! So this is a very tight bound. 
        anglebs = [self.angle+2, self.angle-2] #* slightly smaller bound than 5 degrees, but might be enough to fix angle issues. 

        if self.psf_profile == 'moffat':
            coeff = [self.alpha,self.beta,self.length,self.angle,0,0, 0]
            lims = [[0.1,100],[1,100],[self.length_o*0.5,self.length_o*1.5],
                    [np.min(anglebs),np.max(anglebs)],[-limx,limx],[-limy,limy], (-np.inf, np.inf)]
        elif self.psf_profile == 'gaussian':
            coeff = [self.stddev,self.length,self.angle,0,0,0]
            # lims = [[0.1,5],[self.length_o*0.6,self.length_o*1.4],
            #         [np.min(anglebs),np.max(anglebs)],[-limx,limx],[-limy,limy], (-np.inf, np.inf)]
            lims = [[1,5], #* up the min psf width.  
                    [self.length_o*0.6,self.length_o*1.4], 
                    [np.min(anglebs),np.max(anglebs)],[-limx,limx],[-limy,limy], (-np.inf, np.inf)]
        else:
            m = 'Incorrect psf_profile, please select from moffat or gaussian.'
            raise ValueError(m)
        #lims = [[-100,100],[-100,100],[5,20],[-80,80],[-limx,limx],[-limy,limy]]
        #res = least_squares(self.minimizer,coeff,args=normimage,method='trf',x_scale=0.1)
        res = minimize(self.minimizer, coeff, args=normimage, method='Powell',bounds=lims)
                        #jac = '2-point',options={'finite_diff_rel_step':0.1})
        self.psf_fit = res

    def sat_psf_from_opt_params(self, optParams):
        """optParams should be the right lenght for the psf profile chosen"""
        if self.psf_profile == 'moffat': #beta index
            self.alpha = optParams[0]
            self.beta = optParams[1]
            # self.length = optParams[2]
            # self.angle = optParams[3]
            # self.source_x = optParams[4]
            # self.source_y = optParams[5]
            self.generate_line_psf()
        elif self.psf_profile == 'gaussian':
            self.stddev = optParams[0]
            # self.length = optParams[1]
            # self.angle = optParams[2]
            # self.source_x = optParams[3]
            # self.source_y = optParams[4]
            self.generate_line_psf()
        # elif self.psf_profile == 'moffat_sat':
        #     self.alpha = optParams[0]
        #     self.beta = optParams[1]
        #     self.amp = optParams[2]
        #     # self.length = optParams[2]
        #     # self.angle = optParams[3]
        #     # self.source_x = optParams[4]
        #     # self.source_y = optParams[5]
        #     self.generate_line_psf()


    def make_data_psf(self,data_cuts):
        """
        Create a PSF using the calibration stars. This does a better job for longer exposures with scintilation.

        Parameters
        ----------
        data_cuts : numpy array 
            cuts of the image that contain the target stars PSF
        """
        psf_mask = (self.longpsf > 1e-6) * 1
        data_cuts *= psf_mask[np.newaxis,:,:]
        data_cuts[np.isnan(data_cuts)] = 0.0
        medcuts = data_cuts / np.nanmax(data_cuts,axis=(1,2))[:,np.newaxis,np.newaxis]
        sm = np.zeros_like(medcuts)
        for i in range(len(medcuts)):
            self.fit_pos(medcuts[i],data=False)
            sm[i] = shift(medcuts[i],[-self.source_y,-self.source_x],mode='nearest')
        data_psf = np.nanmedian(sm,axis=0)    
        self.data_psf = data_psf / np.nansum(data_psf)
        self.data_psf[self.data_psf < 1e-6] = 0

        x = np.arange(0,self.data_psf.shape[1])
        y = np.arange(0,self.data_psf.shape[0])
        xx, yy = np.meshgrid(x, y)
        XX, YY = np.meshgrid(self.X-0.5,self.Y-0.5)

        estimate = griddata((xx.ravel(), yy.ravel()), self.data_psf.ravel(),
                            (XX.ravel(),YY.ravel()),method='linear',fill_value=0)

        estimate = estimate.reshape(len(self.Y),len(self.X))
        estimate[estimate < 1e-5] = 0
        self.data_PSF = estimate
        self.source_x = 0; self.source_y = 0
        self.generate_line_psf()




    def minimize_pos(self,coeff,image,data=True):
        """
        Minimizer function for fitting the position of the source to an image.

        Parameters
        ----------
        coeff : 1d numpy array
            Parameters for the minimizer.
        image : 2d numpy array
            Image to fit the position of the source to.

        Returns
        -------
        residual : float
            Residual of the minimizer.
        """

        if ('data' in self.psf_profile) & data:
            if self.data_psf is not None:
                self.longpsf = shift(self.data_psf,[coeff[1],coeff[0]],mode='nearest')
            else:
                raise ValueError('No data psf defined! Use the make_data_psf function first.')
        else:
            self.generate_line_psf(shiftx = coeff[0], shifty = coeff[1])

        psf = self.longpsf / np.nansum(self.longpsf)
        diff = abs(image - psf)
        residual = np.nansum(diff)
        return np.exp(residual)
        
    def fit_pos(self,image,range=5,data=True):
        """
        Fit the position of the source to the input image.

        Parameters
        ----------
        image : 2d numpy array
            Image to fit the position of the source to.
        range : float
            Range to fit the position of the source over.
        data : bool
            Option to use the data PSF

        Returns
        -------
        source_x : float
            Source x position.
        source_y : float
            Source y position.
        
        """
        normimage = image / np.nansum(image)
        coeff = [0,0]
        lims = [[-range,range],[-range,range]]
        res = minimize(self.minimize_pos,coeff, args=(normimage,data), method='Powell',bounds=lims)
        self.source_x = res.x[0]
        self.source_y = res.x[1]
        if ('data' in self.psf_profile) & data:
            self.longpsf = self.data_psf
        else:
            self.generate_line_psf(shiftx = 0, shifty = 0)

    
        
    def minimize_psf_flux(self,coeff,image):
        """
        Minimizer function for fitting the flux of the PSF to an image.

        Parameters
        ----------
        coeff : 1d numpy array
            Parameters for the minimizer.
        image : 2d numpy array
            Image to fit the PSF to.

        Returns
        -------
        residual : float
            Residual of the minimizer.
        """ 
        res = np.nansum(abs(image - (self.longpsf*coeff[0] + coeff[1])))
        return res

    def psf_flux(self,image,method='analytic'):
        """
        Fit the flux of the PSF to the input image.

        Parameters
        ----------
        image : 2d numpy array
            Image to fit the PSF to.
        method : str, optional
            Fitting method. ``'analytic'`` (default) solves the 2-parameter
            least-squares problem directly via a 2x2 linear system, which is
            orders of magnitude faster than iterative optimisation.
            ``'minimize'`` uses the original Nelder-Mead minimiser.

        Returns
        -------
        flux : float
            Flux of the PSF.
        image_residual : 2d numpy array
            Residual image after subtracting the PSF from the input image.
        """
        if self.longpsf is None:
            self.generate_line_psf()
        if 'data' in self.psf_profile:
            if self.data_psf is not None:
                self.longpsf = shift(self.data_psf,[self.source_y,self.source_x],mode='nearest')
            else:
                raise ValueError('No data psf defined! Use the make_data_psf function first.')
        else:
            self.generate_line_psf(shiftx=self.source_x,shifty=self.source_y)

        if method == 'analytic':
            # Solve image ≈ psf*flux + bkg analytically via a 2x2 normal equation
            p = self.longpsf.ravel()
            d = image.ravel()
            finite = np.isfinite(d)
            pf = p[finite]; df = d[finite]
            N = len(df)
            pp = np.dot(pf, pf)
            sp = pf.sum()
            A = np.array([[pp, sp], [sp, float(N)]])
            b_vec = np.array([np.dot(pf, df), df.sum()])
            try:
                coeff = np.linalg.solve(A, b_vec)
            except np.linalg.LinAlgError:
                coeff = np.array([0.0, 0.0])
            self.flux = float(coeff[0])
            self.background = float(coeff[1])
        else:
            mask = np.zeros_like(self.longpsf)
            mask[self.longpsf > np.nanpercentile(self.longpsf,70)] = 1 # type: ignore
            f0 = np.nansum(image*mask)
            bkg = np.nanmedian(image[~mask.astype(bool)])
            f0 = np.append(f0,bkg)
            res = minimize(self.minimize_psf_flux,f0,args=(image),method='Nelder-Mead')
            self.flux = res.x[0]
            self.background = res.x[1]

        self.image_residual = image - self.longpsf * self.flux

        if 'data' in self.psf_profile:
            self.longpsf = self.data_psf
        else:
            self.generate_line_psf(shiftx=0,shifty=0)

        return self.flux, self.image_residual





    def _scale_width(self, scale):
        """Multiply the seeing width of the profile by ``scale``; returns the values to restore."""
        saved = (self.stddev, self.alpha, getattr(self, 'psf_sigmas', None), getattr(self, 'seeing_stddev', None))
        self.stddev = self.stddev*scale
        self.alpha = self.alpha*scale
        if saved[2] is not None:
            sig0 = np.asarray(saved[2], dtype=float)
            if getattr(self, 'defocus_radius', 0.0) > 0.0:
                s_see = float(saved[3] if saved[3] is not None else saved[0])
                self.psf_sigmas = np.sqrt(np.maximum(sig0**2 + (scale**2 - 1.0)*s_see**2, 0.09))
            else:
                self.psf_sigmas = sig0*scale
        return saved

    def _restore_width(self, saved):
        self.stddev, self.alpha = saved[0], saved[1]
        if saved[2] is not None:
            self.psf_sigmas = saved[2]
        if len(saved) > 3 and saved[3] is not None:
            self.seeing_stddev = saved[3]

    def fit_width_trend(self, cube, wavelength=None, n_bands=8, scales=None, max_power=0.6,
                        labels=None, min_block_pixels=20):
        """
        Measure how the PSF width changes with wavelength along a cube.

        Seeing is sharper in the red, so a streak is narrower there. Fitting
        every slice with the one width measured in white light then counts
        too much flux in the red and too little in the blue (several percent
        across the MUSE range). Here the cube is cut into ``n_bands``
        wavelength bands, the width scale that best fits each band image is
        found, and a power law in wavelength is fitted through them.

        Parameters
        ----------
        cube : 3d array (n, ny, nx)
        wavelength : 1d array, optional
            Wavelength of each slice. Without it the slice index (from 1) is
            used, which still follows a smooth trend.
        n_bands : int
            Number of wavelength bands the trend is measured in.
        scales : 1d array, optional
            Width scales tried. Default 0.75 to 1.3.
        max_power : float
            Largest size of the power-law index allowed (seeing theory gives
            -0.2); outside it the trend is taken to be unmeasured.
        labels : 2d int array, optional
            Detector block map of the stamp; fits per-block backgrounds.

        Returns
        -------
        width_scale : 1d array (n,)
            Factor on the PSF width for each slice, for ``psf_flux_cube``.
            Also stored as ``self.width_scale``, with the band measurements
            in ``self.width_trend``. All ones if the trend cannot be measured.
        """
        cube = np.asarray(cube, dtype=float)
        n = len(cube)
        lam = np.arange(1, n+1, dtype=float) if wavelength is None else np.asarray(wavelength, dtype=float)
        ones = np.ones(n)
        self.width_scale = ones; self.width_trend = None
        if n < 2*n_bands or 'data' in self.psf_profile:
            return ones
        scales = np.linspace(0.75, 1.3, 12) if scales is None else np.asarray(scales, dtype=float)
        psfs = []
        for sc in scales:
            saved = self._scale_width(sc)
            try:
                self.generate_line_psf(shiftx=self.source_x, shifty=self.source_y)
                psfs.append(self.longpsf.ravel().copy())
            finally:
                self._restore_width(saved)
        self.generate_line_psf(shiftx=0, shifty=0)
        psfs = np.array(psfs)
        # kept so psf_flux_cube can interpolate between them instead of rendering again
        self._width_cache = dict(scales=scales.copy(), psfs=psfs, shift=(self.source_x, self.source_y),
                                 shape=self.longpsf.shape)
        lab_flat = np.asarray(labels).ravel() if labels is not None else None
        edges = np.linspace(0, n, n_bands+1).astype(int)
        best = np.full(n_bands, np.nan); blam = np.full(n_bands, np.nan)
        for b in range(n_bands):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                img = np.nanmedian(cube[edges[b]:edges[b+1]], axis=0).ravel()
            ok = np.isfinite(img)
            if lab_flat is not None:
                ok &= lab_flat >= 0
                ids, counts = np.unique(lab_flat[ok], return_counts=True)
                ids = ids[counts >= min_block_pixels]
                ok &= np.isin(lab_flat, ids)
                if len(ids) == 0:
                    continue
                B_cols = np.zeros((ok.sum(), len(ids)))
                B_cols[np.arange(ok.sum()), np.searchsorted(ids, lab_flat[ok])] = 1.0
            else:
                B_cols = np.ones((ok.sum(), 1))
            if ok.sum() < 50:
                continue
            chi = np.full(len(scales), np.nan)
            for k in range(len(scales)):
                M = np.column_stack([psfs[k][ok], B_cols])
                coef, *_ = np.linalg.lstsq(M, img[ok], rcond=None)
                chi[k] = np.sum((img[ok] - M @ coef)**2)
            k = int(np.argmin(chi))
            if k == 0 or k == len(scales)-1:
                continue
            # parabola through the minimum and its neighbours
            a, b0, c = chi[k-1], chi[k], chi[k+1]
            den = a - 2*b0 + c
            shift_ = 0.5*(a - c)/den if den > 0 else 0.0
            best[b] = scales[k] + shift_*(scales[1] - scales[0])
            blam[b] = np.mean(lam[edges[b]:edges[b+1]])
        good = np.isfinite(best)
        if good.sum() < 4:
            return ones
        power, lognorm = np.polyfit(np.log(blam[good]), np.log(best[good]), 1)
        if abs(power) > max_power:
            return ones
        scale = np.exp(lognorm)*lam**power
        self.width_trend = dict(wavelength=blam, scale=best, power=float(power))
        self.width_scale = scale
        return scale

    def width_basis(self, width_scale=None, n_widths=15, shiftx=None, shifty=None):
        """
        Render the unique chromatic width-scaled 2D PSFs and slice-to-level map.

        Returns ``(models, which)`` where ``models`` has shape
        ``(n_levels, ny, nx)`` and ``which`` is an integer array of length
        ``n_slices`` indexing ``models``, matching ``psf_flux_cube``.
        """
        sx = self.source_x if shiftx is None else shiftx
        sy = self.source_y if shifty is None else shifty
        ws = getattr(self, 'width_scale', None) if width_scale is None else width_scale
        if ws is None or np.allclose(ws, 1.0) or 'data' in self.psf_profile:
            if 'data' in self.psf_profile:
                m0 = shift(self.data_psf, [sy, sx], mode='nearest')
            else:
                self.generate_line_psf(shiftx=sx, shifty=sy)
                m0 = self.longpsf.copy()
                self.generate_line_psf(shiftx=0, shifty=0)
            n = 1 if ws is None else len(ws)
            return m0[np.newaxis], np.zeros(n, dtype=int)
        ws = np.asarray(ws, dtype=float)
        levels = np.linspace(ws.min(), ws.max(), max(int(n_widths), 2))
        raw_which = np.argmin(np.abs(ws[:, None] - levels[None, :]), axis=1)
        uniq, inv = np.unique(raw_which, return_inverse=True)
        cache = getattr(self, '_width_cache', None)
        models = []
        for k in uniq:
            if (cache is not None and cache['shift'] == (sx, sy)
                    and cache['scales'][0] <= levels[k] <= cache['scales'][-1]):
                j = int(np.clip(np.searchsorted(cache['scales'], levels[k]) - 1, 0, len(cache['scales']) - 2))
                w = (levels[k] - cache['scales'][j])/(cache['scales'][j+1] - cache['scales'][j])
                model = ((1 - w)*cache['psfs'][j] + w*cache['psfs'][j+1]).reshape(cache['shape'])
            else:
                saved = self._scale_width(levels[k])
                try:
                    self.generate_line_psf(shiftx=sx, shifty=sy)
                    model = self.longpsf.copy()
                finally:
                    self._restore_width(saved)
            models.append(model)
        if 'data' not in self.psf_profile:
            self.generate_line_psf(shiftx=0, shifty=0)
        return np.array(models), inv

    def psf_flux_cube(self,cube,labels=None,min_block_pixels=20,width_scale=None,n_widths=15,
                      return_residual=True):
        """
        Fit the PSF flux to every slice of a cube.

        With ``width_scale`` (from ``fit_width_trend``) the PSF width follows
        wavelength: slices are grouped into ``n_widths`` width levels and each
        group is fitted with the PSF rendered at its own width. Without it
        every slice uses the same PSF. See ``_psf_flux_cube_fixed`` for the
        other parameters and the returns.
        """
        if width_scale is None or np.allclose(width_scale, 1.0) or 'data' in self.psf_profile:
            return self._psf_flux_cube_fixed(cube, labels=labels, min_block_pixels=min_block_pixels,
                                             return_residual=return_residual)
        cube = np.asarray(cube)
        ws = np.asarray(width_scale, dtype=float)
        if len(ws) != len(cube):
            raise ValueError('width_scale needs one value per slice')
        models, which = self.width_basis(width_scale=ws, n_widths=n_widths)
        flux = np.zeros(len(cube)); flux_err = np.zeros(len(cube)); bkg = np.zeros(len(cube))
        resid = np.empty(cube.shape, dtype=cube.dtype) if return_residual else None
        all_ids = None; blocks = None
        if labels is not None:
            lab_all = np.asarray(labels).ravel()
            use_all = np.isfinite(cube.reshape(len(cube), -1)).any(axis=0) & (lab_all >= 0)
            u_ids, u_cnt = np.unique(lab_all[use_all], return_counts=True)
            all_ids = u_ids[u_cnt >= min_block_pixels]
            blocks = np.full((len(cube), len(all_ids)), np.nan)
        for m_idx in range(len(models)):
            sel = which == m_idx
            f, r = self._psf_flux_cube_fixed(cube[sel], labels=labels, min_block_pixels=min_block_pixels,
                                             psf=models[m_idx], return_residual=return_residual)
            flux[sel] = f; flux_err[sel] = self.flux_err; bkg[sel] = self.background
            if return_residual:
                resid[sel] = r
            if labels is not None and len(all_ids) > 0 and len(self.block_ids) > 0:
                cols = np.searchsorted(all_ids, self.block_ids)
                ok_c = (cols < len(all_ids)) & (all_ids[np.minimum(cols, len(all_ids) - 1)] == self.block_ids)
                blocks[np.ix_(np.flatnonzero(sel), cols[ok_c])] = self.block_background[:, ok_c]
        if blocks is not None:
            self.block_ids = all_ids
            self.block_background = blocks
        self.generate_line_psf(shiftx=0, shifty=0)
        self.flux = flux; self.flux_err = flux_err; self.background = bkg; self.image_residual = resid
        return self.flux, self.image_residual

    def _psf_flux_cube_fixed(self,cube,labels=None,min_block_pixels=20,psf=None,return_residual=True):
        """
        Fit one PSF's flux to every slice of a cube in one linear solve.

        Equivalent to calling ``psf_flux(image, method='analytic')`` on each
        slice, but the PSF is rendered once and all slices are solved
        together.

        Parameters
        ----------
        cube : 3d numpy array
            Stack of images, shape (n, ny, nx).
        labels : 2d int array, optional
            Detector block index of each stamp pixel (negative to ignore a
            pixel). When given, each block gets its own background level in
            every slice instead of one constant for the whole stamp, which
            accounts for offsets between detector segments under the source.
        min_block_pixels : int
            Blocks with fewer usable pixels than this are left out of the fit.
        return_residual : bool, optional
            If False, skip allocating the 3D residual cube and return None
            for ``residual``.

        Returns
        -------
        flux : 1d numpy array
            Flux of the PSF in each slice.
        residual : 3d numpy array or None
            Cube after subtracting the scaled PSF from each slice.
        """
        cube = np.asarray(cube)
        given = psf is not None
        if given:
            pass                      # already rendered at the source position
        elif 'data' in self.psf_profile:
            if self.data_psf is not None:
                self.longpsf = shift(self.data_psf,[self.source_y,self.source_x],mode='nearest')
            else:
                raise ValueError('No data psf defined! Use the make_data_psf function first.')
        else:
            self.generate_line_psf(shiftx=self.source_x,shifty=self.source_y)
        if not given:
            psf = self.longpsf
        p = psf.ravel()
        d = cube.reshape(len(cube),-1)
        finite = np.isfinite(d)
        d0 = np.where(finite, d, 0.0)
        if labels is None:
            n = finite.sum(axis=1).astype(float)
            pp = finite @ (p*p)
            sp = finite @ p
            pd_ = d0 @ p
            sd = d0.sum(axis=1)
            det = pp*n - sp*sp
            ok = np.abs(det) > 1e-14*np.abs(pp*n)
            det_safe = np.where(ok, det, 1.0)
            flux = np.where(ok, (n*pd_ - sp*sd)/det_safe, 0.0)
            bkg = np.where(ok, (pp*sd - sp*pd_)/det_safe, 0.0)
            fit_resid = np.where(finite, d - flux[:, None]*p[None, :] - bkg[:, None], 0.0)
            s2 = np.sum(fit_resid**2, axis=1)/np.maximum(n - 2.0, 1.0)
            flux_err = np.where(ok, np.sqrt(np.maximum(n/det_safe, 0.0)*s2), np.nan)
        else:
            # one design matrix for all slices: the PSF plus a constant per block
            lab = np.asarray(labels).ravel()
            use = (finite.mean(axis=0) > 0.5) & (lab >= 0)
            ids, counts = np.unique(lab[use], return_counts=True)
            ids = ids[counts >= min_block_pixels]
            use &= np.isin(lab, ids)
            M = np.zeros((use.sum(), 1+len(ids)))
            M[:,0] = p[use]
            if len(ids):
                M[np.arange(use.sum()), 1+np.searchsorted(ids, lab[use])] = 1.0
            coef = np.linalg.lstsq(M, d0[:,use].T, rcond=None)[0]
            flux = coef[0]
            self.block_ids = ids
            self.block_background = coef[1:].T
            bkg = self.block_background.mean(axis=1) if len(ids) else np.zeros(len(cube))
            fit_resid = d0[:, use].T - M @ coef
            dof = max(M.shape[0] - M.shape[1], 1)
            s2 = np.sum(fit_resid**2, axis=0)/dof
            c00 = float(np.linalg.pinv(M.T @ M)[0, 0])
            flux_err = np.sqrt(max(c00, 0.0)*s2)
        self.flux = flux
        self.flux_err = flux_err
        self.background = bkg
        if return_residual:
            self.image_residual = cube - psf[np.newaxis]*flux[:,np.newaxis,np.newaxis]
        else:
            self.image_residual = None

        if given:
            pass
        elif 'data' in self.psf_profile:
            self.longpsf = self.data_psf
        else:
            self.generate_line_psf(shiftx=0,shifty=0)
        return self.flux, self.image_residual


    def _segment_basis(self, edges, shiftx=0, shifty=0):
        """
        Images of the trail cut into sections between ``edges`` (fractions of
        the trail length), each uniformly bright. They are scaled so that
        their sum is the uniform trailed PSF, which makes the amplitude of a
        section the flux the whole streak would have at that brightness.
        """
        edges = np.asarray(edges, dtype=float)
        out = self._trail_basis(edges, shiftx=shiftx, shifty=shifty, boxes=True)
        keepw, keepn = self.trail_weights, self.trail_nodes
        self.trail_weights = None
        self.generate_line_psf(shiftx=shiftx, shifty=shifty)
        uniform = self.longpsf.copy()
        self.trail_weights, self.trail_nodes = keepw, keepn
        tot = out.sum()
        if tot > 0:
            out *= uniform.sum()/tot
        return out

    def psf_flux_series(self, cube, segment_length=20.0, n_segments=None, labels=None,
                        min_cover=0.5, min_block_pixels=20):
        """
        Spectrum of each section of the streak: the time series of the source.

        The source crosses the field during the exposure, so position along
        the streak is time. The streak is cut into sections, each with its
        own flux in every slice, and all sections are fitted together with
        the background, so light is shared correctly where the profiles of
        neighbouring sections overlap. The cross profile, angle, offset and
        wander come from the fits already made; the along-streak brightness
        weights are not used, since they are what this measures.

        Parameters
        ----------
        cube : 3d array (n, ny, nx)
        segment_length : float
            Length of a section in pixels along the streak.
        n_segments : int, optional
            Number of sections; overrides ``segment_length``.
        labels : 2d int array, optional
            Detector block of each pixel, as in ``psf_flux_cube``.
        min_cover : float
            Sections with less than this fraction of their light on usable
            pixels (off the image, or under a masked star) are returned as NaN.

        Returns
        -------
        series : dict
            ``flux`` (n_sections, n): flux the whole streak would have at the
            brightness of that section, directly comparable with the
            full-streak spectrum from ``psf_flux_cube``;
            ``flux_err`` : its 1-sigma uncertainty from the fit residuals;
            ``position`` : centre of each section along the streak in pixels
            from the centre of the stamp (positive towards increasing angle
            direction); ``x``, ``y`` : the same in stamp pixel coordinates;
            ``edges`` : section boundaries as a fraction of the trail;
            ``cover`` : fraction of each section on usable pixels.
        """
        cube = np.asarray(cube, dtype=float)
        if n_segments is None:
            n_segments = max(int(round(abs(self.length)/segment_length)), 1)
        edges = np.linspace(0, 1, n_segments+1)
        basis = self._segment_basis(edges, shiftx=self.source_x, shifty=self.source_y)
        K = len(basis)
        d = cube.reshape(len(cube), -1)
        finite = np.isfinite(d)
        use = finite.mean(axis=0) > 0.5
        lab = None
        if labels is not None:
            lab = np.asarray(labels).ravel()
            use &= lab >= 0
            ids, counts = np.unique(lab[use], return_counts=True)
            ids = ids[counts >= min_block_pixels]
            use &= np.isin(lab, ids)
        B = basis.reshape(K, -1)
        frac = np.diff(edges)
        full = B.sum(axis=1)/frac
        expect = np.nanmax(full) if np.any(full > 0) else 1.0
        cover = B[:, use].sum(axis=1)/(frac*expect)
        # every section with any light on the stamp is fitted, so that its light
        # is not handed to its neighbours; poorly covered ones are not reported
        good = cover > 0.02
        nbk = 1 if lab is None else len(ids)
        M = np.zeros((use.sum(), good.sum()+nbk))
        M[:, :good.sum()] = B[good][:, use].T
        if lab is None:
            M[:, -1] = 1.0
        else:
            M[np.arange(use.sum()), good.sum()+np.searchsorted(ids, lab[use])] = 1.0
        y = np.where(finite, d, 0.0)[:, use].T
        coef, _, rank, _ = np.linalg.lstsq(M, y, rcond=None)
        resid = y - M @ coef
        dof = max(M.shape[0]-M.shape[1], 1)
        s2 = (resid**2).sum(axis=0)/dof
        cov = np.linalg.pinv(M.T @ M)
        flux = np.full((K, len(cube)), np.nan); err = np.full((K, len(cube)), np.nan)
        ng = good.sum()
        flux[good] = coef[:ng]
        report = cover >= min_cover
        err[good] = np.sqrt(np.clip(np.diag(cov)[:ng], 0, None))[:, None]*np.sqrt(s2)[None]
        mid = 0.5*(edges[:-1]+edges[1:])
        pos = (mid-0.5)*self.length
        angr = np.radians(self.angle)
        px = self.centx + self.source_x + pos*np.cos(angr)
        py = self.centy + self.source_y + pos*np.sin(angr)
        if getattr(self, 'wander_offsets', None) is not None:
            perp = np.interp(mid, self.wander_nodes, self.wander_offsets)
            px = px - perp*np.sin(angr); py = py + perp*np.cos(angr)
        flux[~report] = np.nan; err[~report] = np.nan
        self.series = dict(flux=flux, flux_err=err, position=pos, x=px, y=py, edges=edges,
                           cover=cover, background=coef[ng:].T, model=basis)
        self.generate_line_psf(shiftx=0, shifty=0)
        return self.series


    def fit_light_curve(self, cube, node_spacing=None, labels=None, smooth=None,
                        min_cover=0.5, min_block_pixels=20, min_resolution=1.0, positive=False):
        """
        Light curve of the source from its streak, by forward modelling.

        The source moves along the track during the exposure, so the streak
        is its light curve laid out along the track and blurred by the PSF:
        every pixel collects light from the stretch of track within a PSF
        width of it. Here the light curve is a continuous (piecewise linear)
        function on closely spaced nodes; each node's contribution to the
        image is the PSF swept along its part of the track, and all node
        values are solved together against the pixels. This undoes the
        blurring to the extent the noise allows. Because neighbouring nodes
        are nearly interchangeable below the PSF width, the solution is
        stabilised with a penalty on its curvature whose strength is chosen
        from the data by generalised cross validation.

        Parameters
        ----------
        cube : 2d or 3d array
            Image, or stack of images (n, ny, nx), e.g. wavelength bins. The
            penalty is chosen on the mean image and scaled to each slice by
            its noise and flux, so every slice has the same resolution in
            the limit of equal signal to noise.
        node_spacing : float, optional
            Spacing of the light-curve nodes in pixels along the track.
            Defaults to a third of the PSF FWHM (at least 1 pixel).
        labels : 2d int array, optional
            Detector block of each pixel, as in ``psf_flux_cube``.
        smooth : float, optional
            Fix the curvature penalty instead of choosing it.
        positive : bool
            Solve with the only physical requirement that the source never
            has negative brightness, and no smoothness penalty. The trail is
            built by adding light, so a solution that needs negative light at
            some moment to cancel an excess at the next cannot have produced
            the pixels.
        min_resolution : float
            Finest resolution allowed, in units of the PSF FWHM. Cross
            validation assumes the PSF model is exact; on a bright real
            streak small errors in the model dominate the residuals and it
            would otherwise choose almost no smoothing and amplify them.
            Lower it only for a well-modelled PSF.
        min_cover : float
            Nodes with less than this fraction of their light on usable
            pixels are returned as NaN.

        Returns
        -------
        lc : dict
            ``flux`` (n, n_nodes): flux the whole streak would have at the
            brightness of each node (so its mean is the full-streak flux);
            ``flux_err``; ``position``: node positions along the track in
            pixels from the stamp centre; ``x``, ``y``: the same in stamp
            pixels; ``resolution``: FWHM in pixels of the response of the
            solution to a spike in the true light curve, i.e. the shortest
            feature that is resolved; ``smooth``: penalty used on the mean
            image; ``cover``; ``white``/``white_err``: the light curve of the
            mean image; ``residual_rms`` of the mean image; ``covariance`` of
            the mean-image light curve.
        """
        cube = np.asarray(cube, dtype=float)
        if cube.ndim == 2:
            cube = cube[np.newaxis]
        if node_spacing is None:
            node_spacing = max(self.fwhm()/3.0, 1.0)
        K = max(int(round(abs(self.length)/node_spacing)) + 1, 4)
        nodes = np.linspace(0, 1, K)
        hats = self._trail_basis(nodes, shiftx=self.source_x, shifty=self.source_y)
        keepw, keepn = self.trail_weights, self.trail_nodes
        self.trail_weights = None
        self.generate_line_psf(shiftx=self.source_x, shifty=self.source_y)
        uniform = self.longpsf.copy()
        self.trail_weights, self.trail_nodes = keepw, keepn
        tot = hats.sum()
        if tot > 0:
            hats *= uniform.sum()/tot

        d = cube.reshape(len(cube), -1)
        finite = np.isfinite(d)
        use = finite.mean(axis=0) > 0.5
        ids = np.array([0])
        if labels is not None:
            lab = np.asarray(labels).ravel()
            use &= lab >= 0
            ids, counts = np.unique(lab[use], return_counts=True)
            ids = ids[counts >= min_block_pixels]
            use &= np.isin(lab, ids)
        # only pixels near the track carry information; the rest would just be
        # carried through every solve
        from scipy.ndimage import binary_dilation
        near = binary_dilation(uniform > 1e-3*np.nanmax(uniform), iterations=int(max(6, 2*self.fwhm())))
        use &= near.ravel()
        B = hats.reshape(K, -1)
        allsum = B.sum(axis=1)
        expect = np.median(allsum[allsum > 0.5*allsum.max()]) if np.any(allsum > 0) else 1.0
        cover = B[:, use].sum(axis=1)/expect
        fit = cover > 0.02
        nk = int(fit.sum()); nb = len(ids)
        M = np.zeros((use.sum(), nk+nb))
        M[:, :nk] = B[fit][:, use].T
        if labels is None:
            M[:, nk] = 1.0
        else:
            M[np.arange(use.sum()), nk+np.searchsorted(ids, lab[use])] = 1.0
        y = np.where(finite, d, 0.0)[:, use].T
        A = M.T @ M
        # curvature penalty on the light-curve nodes only
        D = np.diff(np.eye(nk), n=2, axis=0)
        P = np.zeros_like(A); P[:nk, :nk] = D.T @ D
        scaleA = np.trace(A[:nk, :nk])/max(nk, 1)
        npix = M.shape[0]

        def solve(rhs, lam):
            C = np.linalg.inv(A + lam*scaleA*P + 1e-12*scaleA*np.eye(len(A)))
            return C @ rhs, C

        if positive:
            from scipy.optimize import nnls
            # brightness >= 0 at every node; the background may have either sign
            Mp = np.hstack([M, -M[:, nk:]])
            flux = np.full((len(cube), K), np.nan); err = np.full((len(cube), K), np.nan)
            stack = np.column_stack([y.mean(axis=1), y]) if len(cube) > 1 else y.mean(axis=1)[:, None]
            sols = []
            for i in range(stack.shape[1]):
                sol, _ = nnls(Mp, stack[:, i], maxiter=20*Mp.shape[1])
                a = sol[:nk]
                r = stack[:, i] - Mp @ sol
                # uncertainty from the nodes that are not pinned at zero
                act = np.concatenate([a > 0, np.ones(nb, dtype=bool)])
                Ma = M[:, act]
                cov = np.linalg.pinv(Ma.T @ Ma)*np.sum(r**2)/max(M.shape[0] - act.sum(), 1)
                e = np.zeros(nk); e[a > 0] = np.sqrt(np.clip(np.diag(cov)[:int((a > 0).sum())], 0, None))
                sols.append((a, e, r, sol))
            aw, ew, rw, solw = sols[0]
            per = sols[1:] if len(cube) > 1 else sols
            for i, (a, e, r, _) in enumerate(per):
                flux[i, fit] = a; err[i, fit] = e
            report = cover >= min_cover
            flux[:, ~report] = np.nan; err[:, ~report] = np.nan
            white = np.full(K, np.nan); white_err = np.full(K, np.nan)
            white[fit] = aw; white_err[fit] = ew
            white[~report] = np.nan; white_err[~report] = np.nan
            pos = (nodes-0.5)*self.length
            angr = np.radians(self.angle)
            px = self.centx + self.source_x + pos*np.cos(angr)
            py = self.centy + self.source_y + pos*np.sin(angr)
            if getattr(self, 'wander_offsets', None) is not None:
                perp = np.interp(nodes, self.wander_nodes, self.wander_offsets)
                px = px - perp*np.sin(angr); py = py + perp*np.cos(angr)
            model = np.full(d.shape[1], np.nan); model[use] = Mp @ solw
            self.light_curve = dict(flux=flux, flux_err=err, position=pos, x=px, y=py, nodes=nodes,
                                    cover=cover, resolution=abs(self.length)/(K-1), smooth=0.0,
                                    white=white, white_err=white_err,
                                    residual_rms=float(np.sqrt(np.mean(rw**2))), fitted=fit,
                                    model=model.reshape(cube.shape[1:]),
                                    residual=np.nanmean(cube, axis=0) - model.reshape(cube.shape[1:]))
            self.generate_line_psf(shiftx=0, shifty=0)
            return self.light_curve

        yw = y.mean(axis=1)
        bw = M.T @ yw
        dnode = abs(self.length)/(K-1)

        def res_of(C):
            row = (C @ A)[nk//2, :nk]
            above = np.where(row >= 0.5*row.max())[0]
            # width at half maximum, interpolated between nodes
            lo, hi = above.min(), above.max()
            w = float(hi - lo)
            if lo > 0:
                w += (row[lo] - 0.5*row.max())/max(row[lo] - row[lo-1], 1e-300)
            if hi < nk-1:
                w += (row[hi] - 0.5*row.max())/max(row[hi] - row[hi+1], 1e-300)
            return w*dnode

        floor = min_resolution*self.fwhm()
        lam_floor = None
        if smooth is None:
            best = None
            for lam in 10.0**np.arange(-4, 6.01, 0.25):
                a, C = solve(bw, lam)
                if res_of(C) < floor:
                    continue
                if lam_floor is None:
                    lam_floor = lam
                rss = np.sum((yw - M @ a)**2)
                edf = np.trace(C @ A)
                gcv = npix*rss/max(npix - edf, 1.0)**2
                if best is None or gcv < best[0]:
                    best = (gcv, lam)
            smooth = best[1] if best is not None else 1e6
        aw, Cw = solve(bw, smooth)
        resid = yw - M @ aw
        edf = np.trace(Cw @ A)
        s2w = np.sum(resid**2)/max(npix - edf, 1.0)
        covw = s2w*(Cw @ A @ Cw)
        resolution = res_of(Cw)

        flux = np.full((len(cube), K), np.nan); err = np.full((len(cube), K), np.nan)
        if len(cube) == 1:
            flux[0, fit] = aw[:nk]
            err[0, fit] = np.sqrt(np.clip(np.diag(covw)[:nk], 0, None))
            slice_smooth = np.array([smooth])
        else:
            # each slice gets the penalty its own signal to noise supports,
            # never weaker than the mean image's. All slices share the design
            # matrix, so every penalty on the grid is tried for all at once.
            Bm = M.T @ y
            yy = np.sum(y*y, axis=0)
            grid = smooth*10.0**np.arange(0, 4.01, 0.5)
            best_gcv = np.full(len(cube), np.inf)
            sol = np.zeros((len(A), len(cube))); var = np.zeros((len(A), len(cube)))
            slice_smooth = np.full(len(cube), smooth)
            for lam in grid:
                a, C = solve(Bm, lam)
                rss = np.clip(yy - 2*np.sum(a*Bm, axis=0) + np.sum(a*(A @ a), axis=0), 0, None)
                edf_ = np.trace(C @ A)
                gcv = npix*rss/max(npix - edf_, 1.0)**2
                better = gcv < best_gcv
                if np.any(better):
                    s2 = rss/max(npix - edf_, 1.0)
                    dv = np.clip(np.diag(C @ A @ C), 0, None)
                    sol[:, better] = a[:, better]
                    var[:, better] = dv[:, None]*s2[None, better]
                    best_gcv[better] = gcv[better]; slice_smooth[better] = lam
            flux[:, fit] = sol[:nk].T
            err[:, fit] = np.sqrt(var[:nk]).T
        report = cover >= min_cover
        flux[:, ~report] = np.nan; err[:, ~report] = np.nan
        white = np.full(K, np.nan); white_err = np.full(K, np.nan)
        white[fit] = aw[:nk]; white_err[fit] = np.sqrt(np.clip(np.diag(covw)[:nk], 0, None))
        white[~report] = np.nan; white_err[~report] = np.nan
        pos = (nodes-0.5)*self.length
        angr = np.radians(self.angle)
        px = self.centx + self.source_x + pos*np.cos(angr)
        py = self.centy + self.source_y + pos*np.sin(angr)
        if getattr(self, 'wander_offsets', None) is not None:
            perp = np.interp(nodes, self.wander_nodes, self.wander_offsets)
            px = px - perp*np.sin(angr); py = py + perp*np.cos(angr)
        model = np.full(d.shape[1], np.nan); model[use] = M @ aw
        self.light_curve = dict(flux=flux, flux_err=err, position=pos, x=px, y=py, nodes=nodes,
                                cover=cover, resolution=resolution, smooth=float(smooth), slice_smooth=slice_smooth,
                                white=white, white_err=white_err, residual_rms=float(np.sqrt(s2w)),
                                covariance=covw[:nk, :nk], fitted=fit,
                                model=model.reshape(cube.shape[1:]),
                                residual=np.nanmean(cube, axis=0) - model.reshape(cube.shape[1:]))
        self.generate_line_psf(shiftx=0, shifty=0)
        return self.light_curve


def scintillation_sigma(diameter,exptime,airmass=1.0,altitude=0.0,C_Y=1.5,
                        H=8000.0,wind_speed=20.0):
    """
    Fractional rms of scintillation noise from Young's approximation.

    sigma^2 = 1e-5 * C_Y^2 * D^(-4/3) * t^(-1) * airmass^3 * exp(-2*h/H)
    (Young 1967; Osborn et al. 2015). This holds when the exposure is longer
    than the time for the wind to cross the aperture. Shorter exposures do
    not keep gaining variance as 1/t, so ``exptime`` is floored at
    ``diameter/wind_speed``; treat the result as approximate in that regime.

    Parameters
    ----------
    diameter : float
        Telescope aperture in metres.
    exptime : float
        Integration time in seconds. For one trail node this is the time the
        source spends crossing the node spacing.
    airmass : float
    altitude : float
        Observatory altitude in metres.
    C_Y : float
        Empirical coefficient in m^(2/3) s^(1/2), about 1.5 at good sites.
    H : float
        Turbulence scale height in metres.
    wind_speed : float
        Wind speed in m/s setting the aperture crossing time.

    Returns
    -------
    sigma : float
        Fractional rms flux variation.
    """
    t = np.maximum(exptime, diameter/wind_speed)
    var = 1e-5 * C_Y**2 * diameter**(-4/3) / t * airmass**3 * np.exp(-2*altitude/H)
    return np.sqrt(var)

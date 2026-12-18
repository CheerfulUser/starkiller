"""
Satellite streak detection and spectral extraction for IFU datacubes.

Provides the ``sat_killer`` class, which identifies satellite trails in a
median-collapsed image of a datacube using morphological dilation, Canny edge
detection, and a Hough transform.  Detected streaks are validated, modelled
with a satellite PSF, and their spectra extracted along the trail.
"""
import os
import numpy as np
import cv2
from copy import deepcopy
from astropy.stats import sigma_clipped_stats
from .trail_psf import create_psf
from .helpers import *


import matplotlib.pyplot as plt
import pandas as pd
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.optimize import curve_fit


class sat_killer():
    def __init__(self,cube,psf,wavelength=None,sat_thickness=17,sat_sigma=3.0,
                 savename=None,y_close=5,angle_close=2,dist_close=10,num_cores=5,run=True,scint_psf=False,fit_profile=False,
                 block_labels=None,mask_sources=True,detector='radon',detect_sigma=6.0,grid_angle=None,
                 time_series=True,series_length=None,check_length=None,shared_floor=True,chromatic_psf=True,
                 plot=False):
        """
        Initialise the satellite detection pipeline and optionally run it immediately.

        Parameters
        ----------
        cube : array-like
            3-D spectral datacube (wavelength, y, x) to search for satellite streaks.
        psf : psf class
            PSF class instance containing the PSF fit to the datacube.
        wavelength : array-like, optional
            Wavelength array corresponding to the spectral axis of the cube.
            If None, integer indices are used.
        sat_thickness : int, optional
            Pixel thickness used when drawing the satellite mask. Default is 17.
        sat_sigma : float, optional
            Number of sigma above the image mean used as the detection threshold.
            Default is 3.0.
        savename : str or None, optional
            Base path for saving diagnostic plots.  If None, plots are saved to
            the current directory. Default is None.
        y_close : int, optional
            Proximity in y (pixels) used when matching candidate lines. Default is 5.
        angle_close : int, optional
            Angular proximity (degrees) used when matching candidate lines. Default is 2.
        dist_close : int, optional
            Distance proximity (pixels) used when matching candidate lines. Default is 10.
        num_cores : int, optional
            Number of parallel cores used for spectral fitting. Default is 5.
        run : bool, optional
            If True, the full detection pipeline runs automatically on construction.
            Default is True.
        scint_psf : bool, optional
            If True, fit the brightness profile along each streak instead of
            assuming a uniform streak. Default is False.
        fit_profile : bool, optional
            If True, fit the cross-track profile of each streak from the
            streak itself, allowing for the defocus of a nearby satellite,
            instead of using the width from ``opt_streak_params``.
            Default is False.
        detector : {'radon', 'hough'}, optional
            'radon' (default) searches every line through the white-light
            image with a Radon transform (``streak_detect``); it finds faint
            and multiple streaks and rejects detector seams, field edges and
            lines through galaxies. 'hough' is the original threshold, edge
            and Hough transform search.
        time_series : bool, optional
            Also extract the light curve of every streak at each wavelength
            (``self.sat_series``), in addition to the full-streak spectrum
            (``self.sat_fluxes``). Position along the streak is time; the
            light curve is solved through the PSF blurring along the track
            (``create_psf.fit_light_curve``).
        series_length : float, optional
            Spacing of the light-curve nodes in pixels (default a third of
            the PSF FWHM).
        check_length : float, optional
            Length in pixels of the sections used to check each streak for
            brightness and colour changes (``self.sat_variability``).
            Defaults to three PSF widths or 12.5 pixels, whichever is longer;
            12.5 pixels is one MUSE IFU channel, so the channel-to-channel
            calibration pattern averages out within a section.
        chromatic_psf : bool
            Let the streak PSF width follow wavelength when extracting the
            spectrum (measured from the streak itself). A single width biases
            the spectrum by several percent from blue to red, because seeing
            is sharper in the red. ``self.sat_width_trends`` holds the result.
        shared_floor : bool
            With three or more testable streaks in one cube, use the
            section-to-section scatter they share as the calibration floor of
            the variability check instead of the default 4% (2% in colour).
        grid_angle : float, optional
            Orientation of the detector segments in the image in degrees (for
            MUSE the rotator position angle), used by the 'radon' detector to
            recognise seams between segments.
        detect_sigma : float, optional
            Detection threshold for the 'radon' detector, in units of the
            noise on a line. Default 6.
        block_labels : 2d int array, optional
            Detector block map of the field (see ``detector_bkg.find_blocks``).
            If given, the streak photometry fits a separate background level
            for every block the streak crosses. Default is None.
        """
        self.scint_psf = scint_psf
        self.fit_profile = fit_profile
        self.block_labels = block_labels
        self.mask_sources = mask_sources
        self.detector = detector
        self.grid_angle = grid_angle
        self.time_series = time_series
        self.series_length = series_length
        self.check_length = check_length
        self.shared_floor = shared_floor
        self.chromatic_psf = chromatic_psf
        self.detect_sigma = detect_sigma
        self.plot = plot
        self.streak_info = []
        self.cube = cube
        self.star_psf = psf
        self.thickness = sat_thickness
        self.savename = savename
        self.y_close = y_close
        self.angle_close = angle_close
        self.dist_close = dist_close
        self.num_cores = num_cores
        self.wavelength = wavelength
        self.streak_coef = []
        self.rotPlot = False

        if run:
            minP = 1
            maxP = 98
            self._make_image(minPer=minP, maxPer=maxP)
            self.__detection_funcs(sat_sigma)

            if len(self.streak_coef) > 0:
                self.make_mask()
                self._detected()
                if self.sat_num > 0:
                    self.make_satellite_psf()
                    self._fit_spec()

    def _save_fig_path(self, filename):
        """Resolve a diagnostic figure path from ``self.savename``, or None if saving is disabled."""
        if self.savename is None:
            return None
        s = str(self.savename)
        if os.path.isdir(s) or s.endswith('/') or s.endswith(os.sep):
            return os.path.join(s, filename)
        low = s.lower()
        if low.endswith(('.png', '.pdf', '.jpg', '.jpeg', '.svg')):
            if filename == 'sat_lines.png':
                return s
            root, ext = os.path.splitext(s)
            stem = os.path.splitext(filename)[0]
            return f"{root}_{stem}{ext}"
        return f"{s}_{filename}"

    def _valid_footprint(self):
        """Boolean mask of valid in-field spaxels."""
        if self.cube is not None and np.ndim(self.cube) == 3:
            return np.isfinite(self.cube).any(axis=0)
        img = getattr(self, 'unaltered_image', getattr(self, 'image', None))
        if img is None:
            return None
        return np.isfinite(img) & (img != 0)

    def _make_image(self, minPer:float=2.0,maxPer:float=98.0):
        """
        Build a percentile-clipped quicklook image while keeping the raw median image in ``self.unaltered_image``.
        """
        image = np.nanmedian(self.cube, axis=0)
        self.unaltered_image = np.array(image, dtype=float, copy=True)

        work = np.array(image, dtype=float, copy=True)
        vmin = float(np.nanpercentile(work, minPer).round(2))
        vmax = float(np.nanpercentile(work, maxPer).round(2))
        work[work >= vmax] = vmax
        work[work <= vmin] = vmin

        denom = max(vmax - vmin, 1e-12)
        work = 255.0*(work - vmin)/denom
        work = np.where(np.isfinite(work), work, 0.0)
        self.image = work

        out = self._save_fig_path('sat_image.png')
        if self.plot or out is not None:
            fig, ax = plt.subplots()
            ax.imshow(work, origin='lower', cmap='gray')
            if out is not None:
                fig.savefig(out)


    
    def _set_threshold(self,sigma):
        """Set ``self.threshold`` to the sigma-clipped image mean plus ``sigma`` times the standard deviation."""
        mean, med, std = sigma_clipped_stats(self.image)
        self.threshold = mean + sigma*std

    def _detected(self):
        """Set ``self.satellite`` and ``self.sat_num`` based on whether any streaks were found in ``self.streak_coef``."""
        if len(self.streak_coef) > 0:
            self.satellite = True
        else:
            self.satellite = False
        self.sat_num = len(self.streak_coef)

    def _dilate(self):
        """Threshold ``self.image``, morphologically dilate the result, and store an 8-bit binary image in ``self.gray``."""
        # set all values below the threshold to zero
        arr = deepcopy(self.image)
        arr[arr < self.threshold] = 0

        # create a structuring element for morphological dilation
        kernel = np.ones((9, 9))

        # dilate the array
        dilated = cv2.dilate(arr, kernel, iterations=1)
        dilated[dilated<10]  = 0
        # set all non-zero values in the dilated array that are not connected to other non-zero values to zero
        arr[(arr != 0) & (dilated == 0)] = 0

        d = (dilated > 0) * 1
        self.gray = (d*255/np.max(d)).astype('uint8')
        
    def _edges(self):
        """Apply Canny edge detection to ``self.gray`` and store the result in ``self.edges``."""
        low_threshold = 50
        high_threshold = 150
        self.edges = cv2.Canny(self.gray, low_threshold, high_threshold)

    def _lines(self):
        """Run a probabilistic Hough transform on ``self.edges`` and store detected line segments and their polynomial coefficients in ``self.lines`` and ``self.streak_coef``."""
        lines = cv2.HoughLinesP(self.edges, # Input edge image
                                1, # Distance resolution in pixels
                                np.pi/180, # Angle resolution in radians
                                threshold=100, # Min number of votes for valid line
                                minLineLength=100, # Min allowed length of line
                                maxLineGap=50 # Max allowed gap between line for joining them
                                )
        if lines is not None:
            good = []
            for i in range(len(lines)):
                line = lines[i]
                x1, y1, x2, y2 = line[0]
                if x1 == x2:
                    x2 += 0.1
                # calculate the angle of the line
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                #if abs(angle) < 85:
                good += [i]
            good = np.array(good,dtype=int)

            self.lines = lines[good]
            coefs = []
            for line in self.lines:
                x1, y1, x2, y2 = line[0]
                coefs += [np.polyfit([x1,x2], [y1,y2], 1)]

            self.streak_coef = np.array(coefs)
        else:
            self.lines = []
    
    def _match_lines(self,close=30,minlines=1):
        """Merge candidate streak coefficients that lie within ``close`` pixels of each other and update ``self.streak_coef``."""
        x = np.arange(0,self.image.shape[1],0.5)
        yy = []
        for c in self.streak_coef:
            yy += [x*c[0]+c[1]]
        yy = np.array(yy)

        xx = np.zeros_like(yy)
        xx[:] = x
        
        
        ind = (yy<0) | (yy > self.image.shape[0])
        yy[ind] = np.nan
        
        d = np.sqrt((yy[:,np.newaxis,:,np.newaxis] - yy[np.newaxis,:,np.newaxis,:])**2 
                    + (xx[:,np.newaxis,:,np.newaxis] - xx[np.newaxis,:,np.newaxis,:])**2)
        d[d==0] = np.nan

        dmatrix = np.nanmean(np.nanmin(d,axis=2),axis=2)
        np.fill_diagonal(dmatrix,0)
        d_bool = dmatrix < close
        d_bool = np.unique(d_bool,axis=0)
        ind = np.sum(d_bool,axis=1) > minlines
        d_bool = d_bool[ind]

        n_coefs =[]
        for i in d_bool:
            n_coefs += [np.nanmean(self.streak_coef[i],axis=0)]
        ## Unsure if this is needed
        #ind = np.sum(d_bool,axis=1) <= minlines
        #for i in d_bool:
        #    n_coefs += [self.streak_coef[i]]
        n_coefs = np.array(n_coefs)
        self.streak_coef = n_coefs
        if len(n_coefs) > 0:
            self._find_center()

    def __match_lines(self,y_close=None,angle_close=None,dist_close=None):
        if len(self.lines ) > 1:
            if y_close is None:
                y_close = self.y_close
            if angle_close is None:
                angle_close = self.angle_close
            if dist_close is None:
                dist_close = self.dist_close
                
            coefs = []
            xs = []
            ys = []
            for line in self.lines:
                x1, y1, x2, y2 = line[0]
                xs += [[x1,x2]]
                ys += [[y1,y2]]
                coefs += [np.polyfit([x1,x2], [y1,y2], 1)]
            coefs = np.array(coefs)
            xs = np.array(xs); ys = np.array(ys)
            xx = np.arange(np.min(xs),np.max(xs),1)
            yy = []
            for c in coefs:
                yy += [xx*c[0]+c[1]]
            yy = np.array(yy)


            new_coefs = []

            used = np.zeros(len(yy))
            for i in range(len(yy)):
                if not used[i]:
                    diff = abs(yy[np.newaxis,i] - yy)
                    diff = np.nanmedian(diff,axis=1)
                    ind = diff < y_close
                    new_coefs += [np.nanmean(coefs[ind],axis=0)]
                    used[ind] = 1

            new_coefs = np.array(new_coefs)
            yy = []
            for c in new_coefs:
                yy += [xx*c[0]+c[1]]
            yy = np.array(yy)
            n_coefs = []
            distdiff = np.sqrt(((new_coefs[1][np.newaxis,:] * new_coefs[0][np.newaxis,:] - new_coefs[1][:,np.newaxis] * new_coefs[0][:,np.newaxis])/(new_coefs[0][:,np.newaxis]*new_coefs[0][np.newaxis,0]+1)))
            used = np.zeros(len(yy))
            angle = np.arctan(new_coefs[:,0])
            for i in range(len(yy)):
                if not used[i]:
                    diff = abs(angle[i] - angle)
                    distdiff = np.sqrt((yy[i]-yy)**2 + (xx,))
                    ind = (diff < angle_close) & (distdiff < dist_close)
                    n_coefs += [np.nanmean(new_coefs[ind],axis=0)]
                    used[ind] = 1
            n_coefs = np.array(n_coefs)

            self.streak_coef = n_coefs
            
            self._find_center()

    def __lc_variation_test(self,variation_frac=0.2):
        """
        Checks for variation along the streak, and requires it to be lower than ``variation_frac``.
        """
        good = []
        for c in self.streak_coef:
            xx = np.arange(0,self.image.shape[1],1)
            yy = xx*c[0] + c[1]
            yy = (yy+0.5).astype(int)
            ind = (yy > 0) & (yy < self.image.shape[0])
            lc = self.image[yy[ind],xx[ind]]
            lc = lc[np.where(lc>2.0)]
            if len(lc) == 0:
                good += [False]
                continue
            mean, med, std = sigma_clipped_stats(lc)
            if std == 0:
                std = 1
            if std > 30:
                std = 30
            var = abs(lc - med)
            frac = np.sum(var >= 3*std) / len(lc)
            good += [bool(frac < variation_frac)]
        self.streak_coef = self.streak_coef[good]

    def __lc_stars_vetting(self,sigma=2):
        """
        Checks for strings of stars: the streak median must exceed the image median plus ``sigma`` times the image std.
        """
        good = []
        for c in self.streak_coef:
            xx = np.arange(0,self.image.shape[1],1)
            yy = xx*c[0] + c[1]
            yy = (yy+0.5).astype(int)
            ind = (yy > 0) & (yy < self.image.shape[0])
            lc = self.image[yy[ind],xx[ind]]
            lc = lc[np.where(lc>2.0)]
            if len(lc) == 0:
                good += [False]
                continue
            mean, med, std = sigma_clipped_stats(lc)
            pmean, pmed, pstd = sigma_clipped_stats(self.image,maxiters=20)
            good += [bool(med > pmed + sigma*pstd)]
        self.streak_coef = self.streak_coef[good]

    def plot_lines(self):
        """
        Overlay detected streak trajectories on the quicklook image.
        """
        from .streak_detect import clip_line_to_field
        plt.figure()
        plt.imshow(self.image,origin='lower',cmap='gray',vmin=np.nanpercentile(self.image,16),vmax=np.nanpercentile(self.image,95))
        for k, c in enumerate(self.streak_coef):
            info = self._line_geometry(k, valid=None)
            (x0, y0), (x1, y1) = info['endpoints']
            plt.plot([x0, x1], [y0, y1], f'C{k+1}--', label=f'Sat {k+1}')
        plt.legend()
        plt.xlim(-0.5, self.image.shape[1]-0.5)
        plt.ylim(-0.5, self.image.shape[0]-0.5)

    def _line_geometry(self, idx, valid=None):
        """Analytic geometry of streak ``idx`` across the image and valid footprint."""
        from .streak_detect import clip_line_to_field
        c = self.streak_coef[idx]
        ang = None; rho = None
        hesse = getattr(self, '_streak_hesse', None)
        if hesse is not None and idx < len(hesse) and hesse[idx] is not None:
            ang, rho = hesse[idx]
        elif idx < len(self.streak_info):
            si = self.streak_info[idx]
            if ('angle' in si) and ('rho' in si) and np.allclose([si['m'], si['c']], c, rtol=1e-4, atol=1e-3):
                ang, rho = si['angle'], si['rho']
        return clip_line_to_field(self.image.shape, angle=ang, rho=rho, m=c[0], c=c[1], valid=valid)

    def _find_center(self):
        """Compute centres, angles, and in-field trail lengths of all detected streaks."""
        valid = self._valid_footprint()
        widths_det = np.atleast_1d(getattr(self, 'streak_widths', []))
        centers = []
        lengths = []
        valid_lengths = []
        frame_lengths = []
        angles = []
        rhos = []
        cut_dims = []
        keep_idx = []
        for k in range(len(self.streak_coef)):
            info = self._line_geometry(k, valid=valid)
            if (not info['in_frame']) or (info['span_length'] <= 0):
                continue
            keep_idx.append(k)
            xc, yc = info['center']
            w_k = float(widths_det[k]) if (k < len(widths_det) and np.isfinite(widths_det[k])) else 3.0
            end_pad = max(16.0, 4.0*w_k)
            margin = max(25.0, 6.0*w_k)
            model_len = info['span_length'] + 2.0*end_pad
            ar = np.radians(info['angle'])
            hx = 0.5*model_len*abs(np.cos(ar)) + margin
            hy = 0.5*model_len*abs(np.sin(ar)) + margin
            centers.append([xc, yc])
            lengths.append(model_len)
            valid_lengths.append(info['valid_length'])
            frame_lengths.append(info['frame_length'])
            angles.append(info['angle'])
            rhos.append(info['rho'])
            cut_dims.append([hx, hy])

        if len(keep_idx) < len(self.streak_coef):
            self.streak_coef = self.streak_coef[keep_idx]
            if len(self.streak_info) >= max(keep_idx, default=-1) + 1:
                self.streak_info = [self.streak_info[k] for k in keep_idx]
            if hasattr(self, 'optParams') and len(self.optParams) >= max(keep_idx, default=-1) + 1:
                self.optParams = [self.optParams[k] for k in keep_idx]
            if hasattr(self, 'streak_widths') and len(self.streak_widths) >= max(keep_idx, default=-1) + 1:
                self.streak_widths = [self.streak_widths[k] for k in keep_idx]
            if hasattr(self, '_streak_hesse') and self._streak_hesse is not None:
                self._streak_hesse = [self._streak_hesse[k] for k in keep_idx]

        if len(centers) == 0:
            self.centers = np.zeros((0, 2))
            self.lengths = np.zeros(0)
            self.valid_lengths = np.zeros(0)
            self.frame_lengths = np.zeros(0)
            self.angles = np.zeros(0)
            self.cut_dims = np.zeros((0, 2), dtype=int)
            self.satcat = pd.DataFrame(columns=['xint', 'yint', 'xcen', 'ycen', 'angle', 'rho', 'm', 'c',
                                                'model_length_px', 'valid_length_px', 'frame_length_px'])
            return

        self.centers = np.array(centers, dtype=float)
        self.lengths = np.array(lengths, dtype=float)
        self.valid_lengths = np.array(valid_lengths, dtype=float)
        self.frame_lengths = np.array(frame_lengths, dtype=float)
        self.angles = np.array(angles, dtype=float)
        self.cut_dims = np.ceil(np.array(cut_dims, dtype=float)).astype(int)
        widths = np.atleast_1d(getattr(self, 'streak_widths', []))
        min_half = int(max(30, 8*np.nanmax(widths))) if len(widths) > 0 and np.any(np.isfinite(widths)) else 30
        self.cut_dims = np.maximum(self.cut_dims, min_half)

        satcat = pd.DataFrame()
        satcat['xint'] = np.rint(self.centers[:, 0]).astype(int)
        satcat['yint'] = np.rint(self.centers[:, 1]).astype(int)
        satcat['xcen'] = self.centers[:, 0]
        satcat['ycen'] = self.centers[:, 1]
        satcat['angle'] = self.angles
        satcat['rho'] = np.array(rhos, dtype=float)
        satcat['m'] = self.streak_coef[:, 0]
        satcat['c'] = self.streak_coef[:, 1]
        satcat['model_length_px'] = self.lengths
        satcat['valid_length_px'] = self.valid_lengths
        satcat['frame_length_px'] = self.frame_lengths
        self.satcat = satcat

    def make_mask(self,thickness=None):
        """
        Build a binary pixel mask for each detected satellite streak.
        """
        if thickness is None:
            thickness = self.thickness
        valid = self._valid_footprint()
        sat_mask = []
        for k in range(len(self.streak_coef)):
            info = self._line_geometry(k, valid=valid)
            mask = np.zeros(self.image.shape, dtype=np.uint8)
            if info['in_frame'] and info['span_length'] > 0:
                (x0, y0), (x1, y1) = info['endpoints']
                tmp = cv2.line(mask, (int(round(x0)), int(round(y0))),
                               (int(round(x1)), int(round(y1))), 255, thickness=thickness)
                tmp[tmp > 0] = 1
                sat_mask.append(tmp)
            else:
                sat_mask.append(mask)

        if len(sat_mask) == 0:
            self.mask = np.zeros(self.image.shape, dtype=int)
            self.total_mask = np.zeros(self.image.shape, dtype=int)
            return

        self.mask = np.array(sat_mask, dtype=int)
        tmp = np.nansum(self.mask, axis=0)
        tmp[tmp > 0] = 1
        self.total_mask = tmp.astype(int)

    def make_satellite_psf(self):
        """
        Construct a trail PSF for each detected satellite streak.
        """
        self.sat_psfs = []
        prof = str(self.star_psf.psf_profile).lower()
        for i in range(self.sat_num):
            nx_s = int(self.cut_dims[i, 0]*2 + 1)
            ny_s = int(self.cut_dims[i, 1]*2 + 1)
            if 'moffat' in prof:
                self.sat_psfs.append(create_psf(nx_s, ny_s, angle=self.angles[i],
                                                length=self.lengths[i],
                                                alpha=self.star_psf.alpha,
                                                beta=self.star_psf.beta,
                                                psf_profile='moffat'))
            else:
                self.sat_psfs.append(create_psf(nx_s, ny_s, angle=self.angles[i],
                                                length=self.lengths[i],
                                                stddev=self.star_psf.stddev,
                                                psf_profile='gaussian'))

    def _streak_basis(self, i):
        """Full-frame chromatic width-level 2D basis ``(models, which)`` for streak ``i``."""
        psf = self.sat_psfs[i]
        ws = getattr(psf, 'width_scale', None)
        stamp_models, which = psf.width_basis(width_scale=ws)
        ny, nx = self.cube.shape[1:]
        hx = int(self.cut_dims[i, 0]); hy = int(self.cut_dims[i, 1])
        x0 = int(self.satcat['xint'].values[i]) - hx
        y0 = int(self.satcat['yint'].values[i]) - hy
        full = np.zeros((len(stamp_models), ny, nx), dtype=float)
        xa = max(x0, 0); xb = min(x0 + stamp_models.shape[2], nx)
        ya = max(y0, 0); yb = min(y0 + stamp_models.shape[1], ny)
        if (xb > xa) and (yb > ya):
            full[:, ya:yb, xa:xb] = stamp_models[:, ya - y0:yb - y0, xa - x0:xb - x0]
        return full, which

    def _streak_cube_model(self, i, flux):
        """Full-frame 3D chromatic model cube ``(n_lam, ny, nx)`` for streak ``i``."""
        full_models, which = self._streak_basis(i)
        flux_arr = np.asarray(flux, dtype=float)
        n_lam = len(flux_arr)
        if len(full_models) == 1:
            return full_models[0][np.newaxis]*flux_arr[:, np.newaxis, np.newaxis]
        W = np.zeros((len(full_models), n_lam), dtype=float)
        W[which, np.arange(n_lam)] = flux_arr
        return np.einsum('kyx,kl->lyx', full_models, W)

    def _subtract_streak_from_cutout(self, j, flux_j, target_i, cut):
        """Subtract streak ``j``'s chromatic model directly from streak ``target_i``'s cutout in place."""
        psf_j = self.sat_psfs[j]
        ws_j = getattr(psf_j, 'width_scale', None)
        models_j, which_j = psf_j.width_basis(width_scale=ws_j)
        hx_j, hy_j = int(self.cut_dims[j, 0]), int(self.cut_dims[j, 1])
        xj0 = int(self.satcat['xint'].values[j]) - hx_j
        yj0 = int(self.satcat['yint'].values[j]) - hy_j
        hx_i, hy_i = int(self.cut_dims[target_i, 0]), int(self.cut_dims[target_i, 1])
        xi0 = int(self.satcat['xint'].values[target_i]) - hx_i
        yi0 = int(self.satcat['yint'].values[target_i]) - hy_i
        ny, nx = self.cube.shape[1:]
        xa = max(xj0, xi0, 0); xb = min(xj0 + models_j.shape[2], xi0 + cut.shape[2], nx)
        ya = max(yj0, yi0, 0); yb = min(yj0 + models_j.shape[1], yi0 + cut.shape[1], ny)
        if (xb <= xa) or (yb <= ya):
            return
        sub_m = models_j[:, ya - yj0:yb - yj0, xa - xj0:xb - xj0]
        dst = cut[:, ya - yi0:yb - yi0, xa - xi0:xb - xi0]
        flux_arr = np.asarray(flux_j, dtype=cut.dtype)
        if len(sub_m) == 1:
            dst -= sub_m[0].astype(cut.dtype)[np.newaxis]*flux_arr[:, np.newaxis, np.newaxis]
        else:
            for k in range(len(sub_m)):
                sel = which_j == k
                if np.any(sel):
                    dst[sel] -= sub_m[k].astype(cut.dtype)[np.newaxis]*flux_arr[sel, np.newaxis, np.newaxis]

    def _streak_model(self, i):
        """Full-frame white-light image of streak ``i`` with unit flux, at its fitted position."""
        psf = self.sat_psfs[i]
        psf.generate_line_psf(shiftx=psf.source_x, shifty=psf.source_y)
        stamp = psf.longpsf.copy()
        psf.generate_line_psf()
        ny, nx = self.cube.shape[1:]
        hx = int(self.cut_dims[i, 0]); hy = int(self.cut_dims[i, 1])
        x0 = int(self.satcat['xint'].values[i]) - hx; y0 = int(self.satcat['yint'].values[i]) - hy
        model = np.zeros((ny, nx))
        xa = max(x0, 0); xb = min(x0 + stamp.shape[1], nx); ya = max(y0, 0); yb = min(y0 + stamp.shape[0], ny)
        if (xb > xa) and (yb > ya):
            model[ya:yb, xa:xb] = stamp[ya - y0:yb - y0, xa - x0:xb - x0]
        return model

    def _source_mask(self,white,psf,nsigma=5.0,max_frac=0.3,min_excess=0.25):
        """
        Flag compact sources (stars, galaxy cores, cosmic rays) in a streak
        stamp so they do not enter the streak fits.

        The streak is modelled without reference to the PSF as a running
        median of its brightness along the track times its median cross
        profile. Pixels well above that model, or above the sky away from the
        streak, are flagged and grown by the streak width. Slow changes in
        brightness along the streak follow the running median and are kept;
        anything as compact as a point source is flagged, which includes a
        flash shorter than a few FWHM.

        Returns a boolean image, True where a pixel should be ignored.
        """
        from scipy.ndimage import median_filter, binary_dilation
        white = np.asarray(white,dtype=float)
        yy,xx = np.indices(white.shape)
        angr = np.radians(psf.angle)
        dx = xx + 0.5 - psf.centx; dy = yy + 0.5 - psf.centy
        u = dx*np.cos(angr) + dy*np.sin(angr)
        v = -dx*np.sin(angr) + dy*np.cos(angr)
        sig = max(float(psf.stddev),1.0)
        hw = max(4*sig,8.0)
        fin = np.isfinite(white)
        on = (np.abs(v) <= hw) & fin
        off = (np.abs(v) > hw) & fin
        flag = np.zeros(white.shape,dtype=bool)
        if (on.sum() < 50) | (off.sum() < 50):
            return flag
        bkg = np.nanmedian(white[off])
        d = white - bkg
        ub = np.round(u - np.nanmin(u[on])).astype(int)
        nu = ub[on].max() + 1
        ub = np.clip(ub,0,nu-1)
        core = on & (np.abs(v) <= 2.5*sig + 1)
        cnt = np.bincount(ub[core],minlength=nu)
        T = np.bincount(ub[core],weights=d[core],minlength=nu)/np.maximum(cnt,1)
        ok = cnt > 0
        if ok.sum() < 10:
            return flag
        T = np.interp(np.arange(nu),np.arange(nu)[ok],T[ok])
        win = int(max(6*2.355*sig,25)) | 1
        Tm = median_filter(T,size=min(win,(nu//2)*2+1),mode='nearest')
        Tm = np.where(Tm > 0,Tm,np.nan)
        # median cross profile in half-pixel bins, interpolated between bins
        nv = int(4*hw) + 2
        vb = np.clip(np.round((v + hw)*2).astype(int),0,nv-1)
        ratio = d/Tm[ub]
        g = np.full(nv,np.nan)
        for k in np.unique(vb[on]):
            r = ratio[on & (vb == k)]
            if np.isfinite(r).sum() > 3:
                g[k] = np.nanmedian(r)
        okg = np.isfinite(g)
        if okg.sum() < 5:
            return flag
        gv = np.interp((v + hw)*2,np.arange(nv)[okg],g[okg])
        # compare with the brightest the streak gets nearby, so the places
        # where it enters and leaves the image are not flagged
        from scipy.ndimage import maximum_filter
        Tpk = maximum_filter(np.nan_to_num(Tm),size=win,mode='nearest')
        peak = Tpk[ub]*np.nanmax(g[okg])
        model = np.nan_to_num(Tm[ub]*gv)
        R = d - np.where(on,model,0.0)
        mad = lambda x: 1.4826*np.nanmedian(np.abs(x - np.nanmedian(x)))
        s_on = max(mad(R[on]),1e-300); s_off = max(mad(R[off]),1e-300)
        # on the streak the excess must also be a real fraction of the streak
        # itself, so imperfections of this simple model are not flagged
        flag = (on & (R > nsigma*s_on) & (R > min_excess*peak)) | (off & (R > nsigma*s_off))
        # where the streak is cut by the edge of the data its profile is incomplete
        partial = cnt < 0.7*np.median(cnt[ok])
        flag &= ~(on & partial[ub])
        flag = binary_dilation(flag,iterations=int(np.ceil(2*sig)))
        if flag[on].mean() > max_frac:
            # more than a point source or two: the model is not a good guide here
            print('!!! source mask covers %.0f%% of the streak, not applied !!!' % (100*flag[on].mean()))
            return np.zeros(white.shape,dtype=bool)
        return flag

    def _fit_spec(self):
        """
        Fit the satellite PSF to each wavelength slice of the datacube and store the resulting flux spectra in ``self.sat_fluxes``.

        With more than one streak the fit is repeated once with the other
        streaks' models subtracted, so streaks that overlap or run close
        together do not bias each other.
        """
        self.satcat['x'] = 0.0; self.satcat['y'] = 0.0
        self.satcat['xoff'] = 0.0; self.satcat['yoff'] = 0.0
        sat_fluxes = [None]*self.sat_num
        sat_flux_errs = [None]*self.sat_num
        sat_series = [None]*self.sat_num
        sat_sections = [None]*self.sat_num
        width_trends = [None]*self.sat_num
        self.source_masks = [None]*self.sat_num
        passes = 2 if self.sat_num > 1 else 1
        for n in range(passes):
            for i in range(self.sat_num):
                cut = cube_cutout(self.cube,self.satcat.iloc[i],self.cut_dims[i,0],self.cut_dims[i,1])[0]
                if n > 0:
                    cut = np.array(cut, copy=True)
                    for j in range(self.sat_num):
                        if j != i and sat_fluxes[j] is not None:
                            self._subtract_streak_from_cutout(j, sat_fluxes[j], i, cut)
                psf = self.sat_psfs[i]

                if n == 0:
                    psf.sat_psf_from_opt_params(self.optParams[i])
                if self.fit_profile or self.scint_psf:
                    psf.wander_nodes = None; psf.wander_offsets = None
                    psf.trail_nodes = None; psf.trail_weights = None
                if self.mask_sources:
                    # stars under or beside the streak would otherwise be taken
                    # as satellite light, so leave them out of every fit
                    smask = self._source_mask(np.nanmedian(cut,axis=0),psf)
                    self.source_masks[i] = smask
                    if smask.any():
                        cut = np.where(smask[np.newaxis],np.nan,cut)
                if self.fit_profile or self.scint_psf:
                    white = np.nanmedian(cut,axis=0)
                if self.fit_profile:
                    # satellites are out of focus, so take the cross profile from the streak
                    psf.fit_cross_profile(white)
                    # follow the streak where it wanders off a straight line,
                    # then refit the width, which the wander had inflated
                    if psf.fit_wander(white) is not None:
                        psf.fit_cross_profile(white,angle_bound=0)
                    # then take the PSF itself from the streak: its profile across
                    # the track is the PSF summed along the direction of motion
                    try:
                        psf.fit_empirical_psf(white)
                    except ValueError:
                        pass
                if self.scint_psf:
                    # satellites vary smoothly (range, phase, glints) so penalise curvature
                    off = [[psf.source_x,psf.source_y]]
                    psf.fit_trail_weights(white,prior='smooth',offsets=off)

                xoff = psf.source_x; yoff = psf.source_y

                labcut = None
                if self.block_labels is not None:
                    labcut = cube_cutout(self.block_labels[np.newaxis].astype(float),self.satcat.iloc[i],
                                         self.cut_dims[i,0],self.cut_dims[i,1])[0][0]
                    labcut = np.where(np.isfinite(labcut),labcut,-1).astype(int)
                wscale = None
                if self.chromatic_psf:
                    # seeing is sharper in the red: let the PSF width follow wavelength
                    psf.source_x = xoff; psf.source_y = yoff
                    wscale = psf.fit_width_trend(cut,self.wavelength,labels=labcut)
                    psf.source_x = xoff; psf.source_y = yoff
                    width_trends[i] = psf.width_trend
                else:
                    psf.width_scale = None
                flux,res = psf.psf_flux_cube(cut,labels=labcut,width_scale=wscale,return_residual=False)
                sat_fluxes[i] = np.array(flux)
                sat_flux_errs[i] = np.array(psf.flux_err)
                if self.time_series and (n == passes-1):
                    psf.source_x = xoff; psf.source_y = yoff
                    ser = dict(psf.fit_light_curve(cut,node_spacing=self.series_length,labels=labcut))
                    for key in ('model','residual'):
                        ser.pop(key,None)
                    # node positions in image pixel coordinates (pixel centres at integers)
                    ser['x'] = ser['x'] - 0.5 + int(self.satcat['xint'].values[i]) - int(self.cut_dims[i,0])
                    ser['y'] = ser['y'] - 0.5 + int(self.satcat['yint'].values[i]) - int(self.cut_dims[i,1])
                    sat_series[i] = ser
                    # sections a few PSF widths long, for the variability check
                    psf.source_x = xoff; psf.source_y = yoff
                    seclen = self.check_length if self.check_length is not None else max(3*psf.fwhm(),12.5)
                    sec = dict(psf.psf_flux_series(cut,segment_length=seclen,labels=labcut))
                    sec.pop('model',None)
                    sec['x'] = sec['x'] - 0.5 + int(self.satcat['xint'].values[i]) - int(self.cut_dims[i,0])
                    sec['y'] = sec['y'] - 0.5 + int(self.satcat['yint'].values[i]) - int(self.cut_dims[i,1])
                    sat_sections[i] = sec
                psf.source_x = xoff; psf.source_y = yoff

                xf = float(self.satcat['xint'].values[i] + xoff)
                yf = float(self.satcat['yint'].values[i] + yoff)
                self.angles[i] = float(psf.angle)
                self.satcat.loc[self.satcat.index[i],'x'] = xf
                self.satcat.loc[self.satcat.index[i],'y'] = yf
                self.satcat.loc[self.satcat.index[i],'xoff'] = xoff
                self.satcat.loc[self.satcat.index[i],'yoff'] = yoff
                self.satcat.loc[self.satcat.index[i],'angle'] = float(psf.angle)
                ar = np.radians(psf.angle)
                ny_im, nx_im = self.cube.shape[1:]
                rho_fit = float(-(xf - (nx_im - 1)/2.0)*np.sin(ar) + (yf - (ny_im - 1)/2.0)*np.cos(ar))
                self.satcat.loc[self.satcat.index[i],'rho'] = rho_fit
                if abs(np.cos(ar)) > 1e-8:
                    m_fit = float(np.tan(ar))
                    c_fit = float(yf - m_fit*xf)
                    self.streak_coef[i, 0] = m_fit
                    self.streak_coef[i, 1] = c_fit
                    self.satcat.loc[self.satcat.index[i],'m'] = m_fit
                    self.satcat.loc[self.satcat.index[i],'c'] = c_fit
        self.sat_fluxes = np.array(sat_fluxes)
        self.sat_flux_errs = np.array(sat_flux_errs)
        # time series: light curve of each streak at each wavelength
        self.sat_series = sat_series
        self.sat_sections = sat_sections
        self.sat_width_trends = width_trends
        # automatic check for brightness and colour changes along each streak
        from .streak_variability import check_variability, measure_floor, section_contamination
        white = np.nanmedian(self.cube,axis=0)
        noise = 1.4826*np.nanmedian(np.abs(white - np.nanmedian(white)))
        contrast = [None]*self.sat_num
        for i,sec in enumerate(sat_sections):
            if sec is not None and noise > 0:
                ok = np.isfinite(sec['x']) & np.isfinite(sec['y'])
                xi = np.clip(np.round(sec['x'][ok]).astype(int),0,white.shape[1]-1)
                yi = np.clip(np.round(sec['y'][ok]).astype(int),0,white.shape[0]-1)
                contrast[i] = float(np.nanmedian(white[yi,xi] - np.nanmedian(white))/noise)
        self.sat_contrast = contrast
        # light under each section that is not the streak (stars, galaxies)
        for sec in sat_sections:
            if sec is not None:
                sec['contamination'] = section_contamination(self.cube,sec['x'],sec['y'],sec['position'],self.wavelength)
        check = lambda **kw: [check_variability(sec,self.wavelength,contrast=contrast[i],**kw) if sec is not None else None
                              for i,sec in enumerate(sat_sections)]
        self.sat_variability = check()
        # with three or more testable streaks, the scatter they share is the instrument's
        self.variability_floor = measure_floor(self.sat_variability) if self.shared_floor else None
        if self.variability_floor is not None:
            self.sat_variability = check(floor=self.variability_floor[0],colour_floor=self.variability_floor[1])
        for i,v in enumerate(self.sat_variability):
            if v is not None:
                print('Streak %d: %s' % (i+1, v['summary']))

    def spatial_specs(self,spacing=2,plot=True):
        """
        Extract spatially resolved spectra along each detected satellite streak.

        Sample points are placed along each streak trajectory at intervals of
        ``spacing`` times the PSF FWHM.  A spectrum is fitted at each sample
        point and the results are stored as DataFrames in ``self.spatial_specs``.

        Parameters
        ----------
        spacing : float, optional
            Separation between sample points along the streak, in units of the
            PSF FWHM. Default is 2.
        plot : bool, optional
            If True, call ``self.plot_spatial_specs()`` after extraction to
            produce a diagnostic figure. Default is True.
        """
        if 'gaussian' in self.star_psf.psf_profile:
            fwhm = 2.355 * self.star_psf.stddev
            width = int(fwhm*2)
            psf = create_psf(width*2+1,width*2+1,angle=0,length=1,stddev=self.star_psf.stddev,psf_profile='gaussian')
        elif 'moffat' in self.star_psf.psf_profile:
            fwhm = 2*self.star_psf.alpha * np.sqrt(2**(1/self.star_psf.beta)-1)
            width = int(fwhm*4)
            psf = create_psf(width*2+1,width*2+1,angle=0,length=1,alpha=self.star_psf.alpha,beta=self.star_psf.beta,psf_profile='moffat')
        gap = fwhm * spacing
        self._fwhm = fwhm
        psf.generate_line_psf()

        spatial_specs = []
        for i in range(len(self.streak_coef)):
            c = self.streak_coef[i]
            xx = np.arange(0,self.image.shape[1],gap/(1+c[0]**2)**(1/2))
            
            yy = (xx*c[0] + c[1]) + self.satcat['yoff'].values[i]
            ind = (yy > 0) & (yy < self.image.shape[0]) 
            yy = yy[ind]; xx = xx[ind] + self.satcat['xoff'].values[i]

            linecat = pd.DataFrame([])
            linecat['y'] = yy; linecat['x'] = xx
            linecat['yint'] = (yy+.5).astype(int); linecat['xint'] = (xx+.5).astype(int)
            linecat['id'] = 'Sat: ' + str(i) #+ ' (' +linecat['xint'].values.astype(str)+',' + linecat['yint'].values.astype(str) + ')'
            if self.wavelength is None:
                lam = np.arange(0,len(self.cube)+1)
            else:
                lam = self.wavelength
            specs, residual, cat_off = get_specs(linecat,self.cube,width,width,
                                                 psf,lam,num_cores=self.num_cores,fitpos=False)
            linecat['spec'] = 0
            for i in range(len(specs)):
                linecat['spec'].iloc[i] = specs[i]
            spatial_specs += [linecat]

        self.spatial_specs = spatial_specs

        if plot:
            self.plot_spatial_specs()


    def streak_in_image_dims(self, reqLenIn:int=10):
        """
        Check that each detected streak intersects the image dimensions.
        """
        from .streak_detect import clip_line_to_field
        oldCoefs = self.streak_coef
        toDrop = []
        if len(oldCoefs) > 0:
            for i, coef in enumerate(oldCoefs):
                info = clip_line_to_field(self.image.shape, m=coef[0], c=coef[1])
                if (not info['in_frame']) or (info['frame_length'] < reqLenIn * 0.25):
                    toDrop.append(i)
        self.streak_coef = np.delete(oldCoefs, toDrop, axis=0)

    def scan_for_parallel_streaks(self, interestWidth:int,peakWidth:int = 1, plotting:bool=False, diagnosing:bool= False, saving:bool=False):
        """Rotate and scan perpendicular to Hough streaks for parallel trains."""

        oldStreakCoefs = self.streak_coef
        xLen = self.image.shape[1]
        if len(oldStreakCoefs) == 0:
            #don't need to scan if there is nothing there.
            return
        
        print(f"Scanning file {self.savename}")
        print(f"Old streak coefiecents are: \n     {oldStreakCoefs}")

       

        newStreakCoefs = []
        
        for sNum,streak_coef in enumerate(oldStreakCoefs):
            #basic streak properties
            m = streak_coef[0]
            c = streak_coef[1]
            theta = np.arctan(m) 
            
            #rotate image
            rotIm = ndimage.rotate(self.image, np.degrees(theta), cval=np.nan)
            rotIm = rotIm.astype(np.float64)
            rotIm[rotIm<=2] = np.nan
            
            #Project found streak to rotated axis
            offset = np.sin(theta)*xLen
            if theta <0:
                offset=0

            cPrime = int(round(c *np.cos(theta) +offset,0))
            
            #Scanning along rows
            medVals = np.nanmedian(np.where(rotIm>2, rotIm, np.nan), axis=1) #* now only taking values in field (2 is off-sky black in quicklooks.)

            # medVals /= np.nanstd(np.where(rotIm>2, rotIm, np.nan), axis=1)

            sigVals = np.nanstd(rotIm, axis=1)

            #Stats for whole axis
            mean, med, sig = sigma_clipped_stats(medVals)
        
            # #only looking close to streak
            # ofInterest = medVals[cPrime-interestWidth:cPrime+interestWidth] #!could be <0 or >len, so need to fix
            #*fix with min/max vals
            minVal = cPrime-interestWidth
            maxVal = cPrime +interestWidth

            if minVal<0:
                minVal=0
            if maxVal>= len(medVals):
                maxVal = len(medVals)-1

            #only looking close to streak
            medOfInterest = medVals[minVal:maxVal]
            sigOfInterest = sigVals[minVal:maxVal]
            sigOfInterest[~np.isfinite(sigOfInterest)] = -1

            #* uses peakWidth as FWHM of peaks 
            # pPrime , _ = find_peaks(medOfInterest, height=mean + 5*sig, distance=peakWidth) 
            pPrime , _ = find_peaks(medOfInterest, height=mean + 4*sig, distance=peakWidth) 

            minMed = np.nanmin(medOfInterest)
            sideshift = 10 #*Magic number
            oiLen = len(medOfInterest)
            toDrop = []
            # print("any to drop?")
            for i, p in enumerate(pPrime):  #! can go wrong, if Image is angled, and streak close to corner. Cause the med value of the nearby row will be at min, due to >1/2 of px being not part of the frame.  
            #* Sort of fixed with sig vals
            #! but lc variation drops them still. 
            #* Have now fixed the lc variation. A higher Variation fraction allow more satellites through (also more junk, but there was always going to have to be validation by eye)
                lowShift = p-sideshift
                highShift = p+sideshift
                if lowShift<0 or highShift >=oiLen:
                    # print(f"Should drop {p} at {i}, out of range")
                    toDrop.append(i) #as outside of the image 
                    continue
                
                downMed = medOfInterest[p-sideshift]
                downSig = round(sigOfInterest[p-sideshift],0)               

                upMed = medOfInterest[p+sideshift]
                upSig = round(sigOfInterest[p+sideshift])

                if np.isfinite(upMed) and np.isfinite(downMed):
                    #* This does still need doing, as strips can be wide enough
                    downMed = int(medOfInterest[p-sideshift])
                    downSig = int(round(sigOfInterest[p-sideshift],0))

                    upMed = int(medOfInterest[p+sideshift])
                    upSig = int(round(sigOfInterest[p+sideshift]))

                    if (downMed ==minMed and downSig == 0) or (upMed==minMed and upSig==0):
                        # print(f"Should drop {p} at {i}, too small")
                        toDrop.append(i)
                else:
                    toDrop.append(i)

            pPrime = np.delete(np.array(pPrime), toDrop)

            pPrime += minVal #gets into correct 0 for coords


            newIntercepts = ((pPrime-offset) / np.cos(theta))
            print(f"Streak {streak_coef} rotation and scan complete. \nFound {newIntercepts} as new Intercepts for the gradient {m}")
            
            for p in newIntercepts:
                newStreakCoefs.append([m,p])
            
            if plotting and diagnosing:

                fig2, ax2 = plt.subplots()
                ax2.imshow(rotIm, origin="lower")

                fig3, ax3 = plt.subplots(figsize=(12,6))
                ax3.plot(medVals)
                # ax2.set(xlim=(cPrime-60,cPrime +60))
                # ax3.axhline(mean + 5*sig, label=f"Detection lower limit, $\mu + 5\sigma$", ls=":", c="r")
                ax3.axhline(mean + 4*sig, label=r"Detection lower limit, $\mu + 4\sigma$", ls=":", c="r")
                ax3.vlines(np.round(oldStreakCoefs[:,1] *np.cos(theta) +offset,0).astype(int),0,np.nanmax(medVals)+10, label="Detected Satellites", colors="k")
                # ax3.vlines(pPrime,0,255)
                ax3.set(xlabel="Row", ylabel ="Median Intensity")
                ax3.legend()

                fig4, ax4 = plt.subplots(figsize=(12,6))
                ax4.plot(np.arange(len(medOfInterest))-cPrime+minVal, medOfInterest)
                ax4.vlines([pPrime-cPrime], 0,np.nanmax(medOfInterest)+10, colors="g", label="Found Peaks")
                ax4.axvline(0, c="k", label="Hough Transfrom Detection")
                ax4.set(xlabel="Rows From Detection", ylabel ="Median Intensity")
                ax4.legend()

                if saving and self.savename is not None:
                    # sName = fileName.split("/")[-1].split(".")[:-1]
                    # sName = ".".join(sName)
                    fig3.savefig(f"{self.savename}_MedVals{sNum}.png")
                    fig4.savefig(f"{self.savename}_MedPeakFound{sNum}.png")

        newStreakCoefs = np.array(newStreakCoefs)


        if len(newStreakCoefs.shape) >1: #So single streaks aren't indexed wrong.
            duplicates = []
            #* This gets some of the double ups from lines being not joined properly. 
            for i, c in enumerate(newStreakCoefs[:,1]):
                for j, c2 in enumerate(newStreakCoefs[:,1]):
                    if np.abs(c-c2) < peakWidth and i>j:
                        duplicates.append(i) 

            newStreakCoefs = np.delete(newStreakCoefs, duplicates, axis=0) #removes doubleups

        if plotting:
            fig, ax = plt.subplots(figsize=(10,10))
            ax.imshow(self.image, cmap="gray")
            xx = np.arange(xLen)
            
            for i, streak in enumerate(oldStreakCoefs):
                oldM= streak[0]
                oldC= streak[1]
                ax.plot(xx, oldM*xx + oldC, c=f"C{i+1}", ls="--",lw=5, label=f"Sat {i+1}")
            ax.set(ylim=(0,self.image.shape[0]))
            ax.legend()

            fig5, ax5 = plt.subplots(figsize=(10,10))
            ax5.imshow(self.image, cmap="gray")

            for i, streak in enumerate(newStreakCoefs):
                newC  = streak[1] 
                ax5.plot(xx, m*xx+newC,c=f"C{i+1}",ls="--",lw=5, label=f"New Sat {i+1}")

            ax5.set(ylim=(0,self.image.shape[0]))
            ax5.legend()

            if saving and self.savename is not None:
                # sName = fileName.split("/")[-1].split(".")[:-1]
                # sName = ".".join(sName)
                fig.savefig(f"{self.savename}_OldSats.png")
                fig5.savefig(f"{self.savename}_NewSats.png")

        print(f"\n The New Streak Coefs are \n {newStreakCoefs}\n")
        self.streak_coef = newStreakCoefs #* set class variable to what was found inside method, as is standard here
        
        self.streak_in_image_dims()

        if len(self.streak_coef) > 0:  
            #This was at the end of matchlines, when new coeffs were found, so doing it again here for consistency.
            #TODO Check if it needs to be done again.
            self._find_center() 

    def _cross_profile_bins(self, theta, rho):
        """
        Cross-track median and robust scatter profile across ``self.unaltered_image``
        for Hesse parameters ``(theta, rho)`` without mutating or zero-filling NaNs.
        """
        from .streak_detect import _group_median
        img = np.asarray(getattr(self, 'unaltered_image', self.image), dtype=float)
        ok = np.isfinite(img)
        ny, nx = img.shape
        half = int(np.ceil(np.hypot(ny, nx)/2.0)) + 2
        nbins = 2*half + 1
        if not ok.any():
            return np.zeros(nbins), np.ones(nbins), half
        yy, xx = np.indices(img.shape)
        x0 = (nx - 1)/2.0; y0 = (ny - 1)/2.0
        ar = np.radians(theta)
        v = -(xx[ok] - x0)*np.sin(ar) + (yy[ok] - y0)*np.cos(ar)
        b = np.clip(np.rint(v).astype(int) + half, 0, nbins - 1)
        med, cnt = _group_median(b, img[ok], nbins)
        # robust per-bin scatter via MAD
        resid = np.abs(img[ok] - np.where(np.isfinite(med[b]), med[b], 0.0))
        mad, _ = _group_median(b, resid, nbins)
        std = np.where(cnt >= 5, np.maximum(1.4826*mad, 1e-6), np.nan)
        med = np.where(cnt >= 5, med, np.nan)
        cPrime = int(np.clip(int(round(rho + half)), 0, nbins - 1))
        return med, std, cPrime, half

    def rotMax(self, coef):
        """Objective for cross-track peak refinement: ``coef = [theta_deg, rho_px]``."""
        theta, rho = coef
        medVals, stdVals, cPrime, half = self._cross_profile_bins(theta, rho)
        if self.rotPlot:
            if self.plot:
                fig, ax = plt.subplots()
                ax.plot(medVals)
                ax.axvline(cPrime)
            return medVals, stdVals, cPrime, half
        val = medVals[cPrime]
        return float(-val) if np.isfinite(val) else 0.0

    def gaussToOpt(self, xs, mu, sigma, a, k):
        return a*np.exp(-(xs-mu)**2/(2*sigma**2)) + k

    def moffat1dToOpt(self, xs, x0, alpha, beta, a, k):
        return a*((beta-1)/(np.pi*(alpha**2)))*(1+(((xs-x0)**2)/(alpha**2)))**(-beta) + k

    def opt_streak_params(self, degBound=2, cBound=4):
        from .streak_detect import clip_line_to_field
        self.optParams = []
        self.streakLens = []
        self.streak_widths = []
        self._streak_hesse = []
        prof = str(self.star_psf.psf_profile).lower()
        ny, nx = self.image.shape
        x0 = (nx - 1)/2.0; y0 = (ny - 1)/2.0

        for i in range(len(self.streak_coef)):
            info0 = self._line_geometry(i, valid=None)
            theta0 = info0['angle']
            rho0 = info0['rho']

            self.rotPlot = False
            res = minimize(
                self.rotMax,
                [theta0, rho0],
                bounds=[(theta0 - degBound, theta0 + degBound), (rho0 - cBound, rho0 + cBound)],
                method='Nelder-Mead',
            )
            theta_opt = float(((res.x[0] + 90.0) % 180.0) - 90.0)
            rho_opt = float(res.x[1])
            if abs(res.x[0] - theta_opt) > 90.0:
                rho_opt = -rho_opt

            self.rotPlot = True
            medVals, stdVals, cPrime, half = self.rotMax([theta_opt, rho_opt])
            self.rotPlot = False

            xVals = np.arange(medVals.shape[0], dtype=float)
            fitHWidth = 15
            lo = max(cPrime - fitHWidth, 0)
            hi = min(cPrime + fitHWidth + 1, len(xVals))
            rawX = xVals[lo:hi]
            rawM = medVals[lo:hi]
            rawS = stdVals[lo:hi]
            ok = np.isfinite(rawM) & np.isfinite(rawS) & (rawS > 0)
            if ok.sum() >= 6:
                fitXVals = rawX[ok]
                fitMedVals = rawM[ok]
                s_floor = max(float(np.nanmedian(rawS[ok]))*0.1, 1e-6)
                fitSigma = np.maximum(rawS[ok], s_floor)
                guessK = float(np.nanmedian(fitMedVals))
                peak = float(medVals[cPrime]) if np.isfinite(medVals[cPrime]) else float(np.nanmax(fitMedVals))
                guessAmp = max(peak - guessK, s_floor)

                guessGauss = [float(cPrime), 2.0, guessAmp, guessK]
                k_span = max(abs(guessK) + 3.0*guessAmp, 1.0)
                boundsGauss = (
                    [cPrime - 2.0, 0.5, 0.1*guessAmp, guessK - k_span],
                    [cPrime + 2.0, 15.0, 5.0*guessAmp + 1.0, guessK + k_span],
                )
                try:
                    popt, _ = curve_fit(self.gaussToOpt, fitXVals, fitMedVals, p0=guessGauss, sigma=fitSigma, bounds=boundsGauss)
                except (RuntimeError, ValueError):
                    popt = np.array(guessGauss, dtype=float)

                r = fitMedVals - self.gaussToOpt(fitXVals, *popt)
                chisq = float(np.sum((r/fitSigma)**2))
                p = len(popt); n = len(fitMedVals)
                aic = chisq + 2*p + (2*p*(p+1))/max(n - p - 1, 1)

                ampM0 = max(guessAmp*np.pi*4.0, s_floor)
                guessMoffat = [float(cPrime), 2.0, 2.5, ampM0, guessK]
                boundsMoffat = (
                    [cPrime - 2.0, 0.3, 1.05, 0.05*ampM0, guessK - k_span],
                    [cPrime + 2.0, 15.0, 10.0, 10.0*ampM0 + 1.0, guessK + k_span],
                )
                try:
                    poptM, _ = curve_fit(self.moffat1dToOpt, fitXVals, fitMedVals, p0=guessMoffat, sigma=fitSigma, bounds=boundsMoffat)
                except (RuntimeError, ValueError):
                    poptM = np.array(guessMoffat, dtype=float)

                rM = fitMedVals - self.moffat1dToOpt(fitXVals, *poptM)
                chisqM = float(np.sum((rM/fitSigma)**2))
                pM = len(poptM)
                aicM = chisqM + 2*pM + (2*pM*(pM+1))/max(n - pM - 1, 1)
            else:
                fitXVals = np.array([cPrime - 1.0, float(cPrime), cPrime + 1.0])
                fitMedVals = np.zeros(3); fitSigma = np.ones(3)
                popt = np.array([float(cPrime), float(getattr(self.star_psf, 'stddev', 2.0)), 1.0, 0.0])
                poptM = np.array([float(cPrime), float(getattr(self.star_psf, 'alpha', 2.5)),
                                  max(float(getattr(self.star_psf, 'beta', 2.5)), 1.1), 1.0, 0.0])
                aic = np.nan; aicM = np.nan

            if 'moffat' in prof:
                thisoptParams = [float(poptM[1]), float(poptM[2])]
                rho_final = float(poptM[0] - half)
            else:
                thisoptParams = [float(popt[1])]
                rho_final = float(popt[0] - half)

            upd = clip_line_to_field((ny, nx), angle=theta_opt, rho=rho_final)
            self._streak_hesse.append((upd['angle'], upd['rho']))
            self.streak_coef[i, 0] = upd['m']
            self.streak_coef[i, 1] = upd['c']
            self.optParams.append(thisoptParams)
            self.streak_widths.append(float(popt[1]))

            out_med = self._save_fig_path(f'psf_fit_medians_sat{i+1}.png')
            if self.plot or out_med is not None:
                fig2, ax2 = plt.subplots(figsize=(12, 6))
                modelPlotX = np.linspace(fitXVals[0], fitXVals[-1], 400)
                ax2.errorbar(fitXVals, fitMedVals, fitSigma, fmt='o', label='Medians')
                ax2.axvline(cPrime, ls=':', c='k', label="c'")
                ax2.plot(modelPlotX, self.gaussToOpt(modelPlotX, *popt), label=f'Gaussian AIC={aic:.1f}', c='royalblue')
                ax2.plot(modelPlotX, self.moffat1dToOpt(modelPlotX, *poptM), label=f'Moffat AIC={aicM:.1f}', c='seagreen')
                ax2.set(xlabel='Perpendicular bin (px)', ylabel='Median flux')
                ax2.legend()
                if out_med is not None:
                    fig2.savefig(out_med)

    def _init_opt_from_radon(self):
        """Initialise PSF parameters directly from Radon detections when ``fit_profile`` will refine them."""
        self.optParams = []
        self.streak_widths = []
        self._streak_hesse = []
        prof = str(self.star_psf.psf_profile).lower()
        for info in self.streak_info:
            sig = max(float(info.get('width', 3.5))/2.3548, 0.6)
            if 'moffat' in prof:
                beta = max(float(getattr(self.star_psf, 'beta', 2.5)), 1.2)
                alpha = max(sig/np.sqrt(max(2**(1.0/beta) - 1.0, 0.05)), 0.5)
                self.optParams.append([alpha, beta])
            else:
                self.optParams.append([sig])
            self.streak_widths.append(sig)
            self._streak_hesse.append((float(info['angle']), float(info['rho'])))

    def __detection_funcs(self,threshold:float):
        """
        Run the configured streak detector ('radon' or 'hough') and populate ``self.streak_coef``.
        """
        if self.detector == 'radon':
            from .streak_detect import find_streaks, streak_coefficients
            img = getattr(self, 'unaltered_image', self.image)
            cube = self.cube if (self.cube is not None and np.ndim(self.cube) == 3) else None
            self.streak_info = find_streaks(img, nsigma=self.detect_sigma, cube=cube, grid_angle=self.grid_angle)
            self.streak_coef = streak_coefficients(self.streak_info)
            self.lines = []
            if len(self.streak_coef) > 0:
                if self.fit_profile:
                    self._init_opt_from_radon()
                else:
                    self.opt_streak_params()
                self._find_center()
                if len(self.streak_coef) > 0:
                    self.make_mask()
                    out_lines = self._save_fig_path('sat_lines.png')
                    if self.plot or out_lines is not None:
                        self.plot_lines()
                        if out_lines is not None:
                            plt.savefig(out_lines)
            self._detected()
            return
        self._set_threshold(threshold)
        self._dilate()
        self._edges()
        self._lines()
        if len(self.lines) > 1:
            self._match_lines(close=5, minlines=0)
            self._match_lines(close=60, minlines=1)
        if len(self.streak_coef) > 0:
            self.scan_for_parallel_streaks(interestWidth=100, peakWidth=5, diagnosing=False, plotting=False, saving=False)
            self.__lc_variation_test(variation_frac=0.3)
            self.__lc_stars_vetting()
            self.opt_streak_params()
            self._find_center()
            if len(self.streak_coef) > 0:
                self.make_mask()
                out_lines = self._save_fig_path('sat_lines.png')
                if self.plot or out_lines is not None:
                    self.plot_lines()
                    if out_lines is not None:
                        plt.savefig(out_lines)
        self._detected()

    def quick_detection(self,image,threshold:float=3,savename:str|None=None):
        """
        Run satellite detection on a 2D image without a datacube.
        """
        self.image = np.array(image, dtype=float, copy=True)
        self.unaltered_image = np.array(image, dtype=float, copy=True)
        self.savename = savename
        self.__detection_funcs(threshold)
        if (threshold < 10) & (self.sat_num == 0):
            self.__detection_funcs(10)

        


    def plot_spatial_specs(self,bin_size=1):
        """
        Plot spatially resolved spectra extracted along each satellite streak.

        For each streak, a two-panel figure is produced: the left panel shows
        the sample-point positions overlaid on the quicklook image; the right
        panel shows the normalised spectra offset vertically by position.  The
        figure is saved to ``satellite_trail.png`` in the current directory.

        Parameters
        ----------
        bin_size : int, optional
            Number of wavelength channels to bin before plotting. Default is 1.
        """
        for linecat in self.spatial_specs:
            cmap = plt.get_cmap('viridis')
            norm = plt.Normalize(0, len(linecat))
            colours = cmap(norm(np.arange(0,len(linecat)+1)))
            plt.figure(figsize=(8,4))
            plt.subplot(121)
            vmin = np.nanpercentile(self.image,5)
            vmax = np.nanpercentile(self.image,99)
            plt.imshow(self.image,origin='lower',cmap='gray_r',alpha=0.4,vmin=vmin,vmax=vmax)
            plt.scatter(linecat['xint'].values,linecat['yint'].values,s=40, facecolors='none', edgecolors=colours)

            plt.subplot(122)
            for i in range(len(linecat)):
                spec = linecat['spec'].iloc[i]
                s = bin_spec(spec,bin_size)
                flux = s[1]; wave = s[0]
                nf = flux/np.nanmedian(flux)

                if np.nanstd(nf) < 1:
                    plt.plot(wave,flux/np.nanmedian(flux)+(i+1)*2,c=colours[i],alpha=0.6)#1-i/len(linecat))
            plt.ylabel('Normalised counts + offset',fontsize=12)
            plt.xlabel(r'Wavelength ($\rm \AA$)',fontsize=12)
            #col = plt.colorbar()
            #col.ax.set_ylabel('Sequence',fontsize=12)
            plt.tight_layout()
            plt.savefig('satellite_trail.png')


    def save_specs(self,savepath='.',spatial=False):
        """
        Save the extracted satellite spectra and trail geometry metadata to disk.

        Writes ``sat_N.npy`` (columns: wavelength, flux, flux_err when available,
        or 2-column ``(wavelength, flux)`` with ``sat_N_err.npy`` alongside for
        backward compatibility) and ``sat_summary.csv`` recording each streak's
        fitted position, angle, and modelled/valid lengths in pixels.
        """
        out_dir = savepath if savepath else '.'
        os.makedirs(out_dir, exist_ok=True)
        lam = np.arange(self.sat_fluxes.shape[1], dtype=float) if self.wavelength is None else np.asarray(self.wavelength, dtype=float)
        errs = getattr(self, 'sat_flux_errs', None)
        for i in range(len(self.sat_fluxes)):
            save = np.array([lam, self.sat_fluxes[i]]).T
            np.save(os.path.join(out_dir, f'sat_{i+1}'), save)
            if errs is not None and i < len(errs) and errs[i] is not None:
                np.save(os.path.join(out_dir, f'sat_{i+1}_err'), np.array([lam, errs[i]]).T)
            ser = getattr(self, 'sat_series', [None]*len(self.sat_fluxes))[i]
            if ser is not None:
                np.savez(os.path.join(out_dir, f'sat_{i+1}_series'), wavelength=lam, **ser)
        if hasattr(self, 'satcat') and self.satcat is not None and len(self.satcat) > 0:
            summary = self.satcat.copy()
            summary.insert(0, 'streak', np.arange(1, len(summary) + 1))
            summary.to_csv(os.path.join(out_dir, 'sat_summary.csv'), index=False)

"""
Satellite streak detection and spectral extraction for IFU datacubes.

Provides the ``sat_killer`` class, which identifies satellite trails in a
median-collapsed image of a datacube using morphological dilation, Canny edge
detection, and a Hough transform.  Detected streaks are validated, modelled
with a satellite PSF, and their spectra extracted along the trail.
"""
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
                 time_series=True,series_length=None,check_length=None,shared_floor=True,chromatic_psf=True):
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
        self.streak_info = []
        self.cube = cube
        self.star_psf = psf
        self.thickness = sat_thickness #TODO ble thinks this should be dynamically set. Maybe with the PSF thickness
        self.savename = savename
        #self.y_close = y_close
        #self.angle_close = angle_close
        self.num_cores = num_cores
        self.wavelength = wavelength
        self.streak_coef = []
        self.rotPlot = False

        if run:
            
            
            #* different bounds to iterate over 

            #! should really only do this if there is a known satellite
            #* the scaling wasn't the issue. 
            # mins = [1,2,5,10,16]
            # maxs = [99,98,95,90,84] 
            # for minP in mins:  
            #     if len(self.streak_coef) > 0:
            #             break #if it is here, a streak has been detected.   
            #     for maxP in maxs:
            #         self._make_image(minPer=minP, maxPer=maxP)
            #         self.__detection_funcs(sat_sigma)
            #         if len(self.streak_coef) > 0:
            #             print(f"The minP is {minP} and the maxP is {maxP}")
            #             break #if it is here, a streak has been detected. 
            #         else:
            #             print(f"This min/max pair did not work ({minP}, {maxP})")


            minP=1
            maxP=98

            self._make_image(minPer=minP, maxPer=maxP)
                                    # #* (ble) Looks like these are also done in __detection_funcs()
                                    # self._set_threshold(sat_sigma)
                                    # self._dilate()
                                    # self._edges()
                                    # self._lines()
                                    # #* ^ 
            self.__detection_funcs(sat_sigma)

            if len(self.streak_coef) > 0:
                self.make_mask()
                self._detected()
                if self.sat_num > 0:
                    self.make_satellite_psf()
                    self._fit_spec()

    def _make_image(self, minPer:float=2.0,maxPer:float=98.0):
        """
        Makes a 'quicklook like' image

        Parameters
        ----------

            minPer: float, optional
                The lower bound percentile cutoff. Default is 2.0

            maxPer
                The upper bound percentile cutoff. Default is 98.0
        """
        
        #* how rri did it, which was struggling to catch streaks
        # image = np.nanmedian(self.cube,axis=0)
        # self.image = image - np.nanmedian(image)

        #*ble, to make it more like a quicklook, which we know works for streak detection
        image = np.nanmedian(self.cube, axis = 0)

        self.unaltered_image = deepcopy(image)

        #*Sets `quicklook-like` bounds, and applies them to the image
        vmin = np.nanpercentile(image, minPer).round(2) 
        vmax = np.nanpercentile(image, maxPer).round(2)
        image[image>=vmax] = vmax
        image[image<=vmin] = vmin

        image = image-vmin #*should make lowest Val 0
        image = 255*(image/(vmax-vmin)) #*should make the range (0,255), like an 8-bit image
        image = np.where(np.isfinite(image), image, 0) #*turns any nans into 0s, to keep image finite everywhere

        self.image = image

        #*Check to make sure the image was made when a line could be seen. 
        fig,  ax = plt.subplots()
        ax.imshow(image, origin="lower", cmap="gray")
        if self.savename is not None:
            fig.savefig(f"{self.savename}sat_image.png")
        else:
            fig.savefig(f"./sat_image_{maxPer}_{minPer}.png")
        
        # fig1, ax1 = plt.subplots()
        # ax1.imshow(self.unaltered_image, origin="lower", cmap="gray")


    
    def _set_threshold(self,sigma):
        """Set ``self.threshold`` to the sigma-clipped image mean plus ``sigma`` times the standard deviation."""
        mean, med, std = sigma_clipped_stats(self.image)
        self.threshold = mean + sigma*std  #! This can easily be > max of image
        #! with default sat_sigma = 10, a std of ~20 can blow past the 255 upper bound with a modest mean around 50.
        #! If std is >25, it is going to zero the gray image out. 
        #! (ble) 
        #* Have changed default sat_sigma to 3.0, and added it as a optional input to starkiller as well 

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
        arr[(arr != 0) & (dilated == 0)] = 0 #? This is never used? (ble)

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
        Checks for variation along the streak, and requires it to be lower than a bound (variation_frac) (rri/ble)

        Parameters
        ----------
            variation_frac: float, optional
                The maximum allowed variation along a candiate streak. Should be 0<variation_frac<1, default 0.2

        Returns
        -------
            Nothing, but changes self.streak_coef based on the results of the check  
        """
        
        good = []
        for c in self.streak_coef:
            xx = np.arange(0,self.image.shape[1],1)
            yy = xx*c[0] + c[1]
            yy = (yy+0.5).astype(int)
            ind = (yy > 0) & (yy < self.image.shape[0])
            lc = self.image[yy[ind],xx[ind]] #! if image angled, the streak can be to short, and therefore the median is low, but a largeish fraction is still streak (ble) 

            # lc = lc[np.where(lc!=2)]  #*This should fix the above, as 2 is never (well, it shouldn't be) anywhere in frame (ble)
            lc = lc[np.where(lc>2.0)]

            mean, med, std = sigma_clipped_stats(lc)
            if std == 0:
                std = 1
            if std > 30:
                std = 30
            var = abs(lc - med)
            frac = np.sum(var >= 3*std) / len(lc)
            # print(f"frac is {frac}")  
            if frac < variation_frac:
                good += [True]
            else:
                good += [False]
        self.streak_coef = self.streak_coef[good]

    def __lc_stars_vetting(self,sigma=2):
        """
        Checks for strings of stars. The streaks median value must be more than the image median plus sigma* the image std. (rri/ble)

            Parameters
            ----------

            sigma: float, optional
                The number of standard deviations above the median the streak should satisfy. Default 2. 

            Returns
            -------
                Nothing, but modifies self.streak_coef
        """
        
        good = []
        for c in self.streak_coef:
            xx = np.arange(0,self.image.shape[1],1)
            yy = xx*c[0] + c[1]
            yy = (yy+0.5).astype(int)
            ind = (yy > 0) & (yy < self.image.shape[0])
            lc = self.image[yy[ind],xx[ind]]
            # lc = lc[np.where(lc!=2)] #* Same as in __lc_varitaion_test()  (ble)
            lc = lc[np.where(lc>2.0)]
            mean, med, std = sigma_clipped_stats(lc)
            pmean, pmed, pstd = sigma_clipped_stats(self.image,maxiters=20)
            cond = med > pmed + sigma*pstd
            if cond:
                good += [True]
            else:
                good += [False]
        self.streak_coef = self.streak_coef[good]
        


    def plot_lines(self):
        """
        Overlay detected streak trajectories on the quicklook image.

        Each streak stored in ``self.streak_coef`` is drawn as a dashed coloured
        line on a greyscale rendering of ``self.image``.  A legend labels each
        streak as 'Sat N'.
        """
        plt.figure()
        plt.imshow(self.image,origin='lower',cmap='gray',vmin=np.nanpercentile(self.image,16),vmax=np.nanpercentile(self.image,95))
        #for line in self.lines:
        #   x1, y1, x2, y2 = line[0]
        #   plt.plot([x1,x2],[y1,y2],'C1')
        counter = 1
        for c in self.streak_coef:
            xx = np.arange(0,self.image.shape[1],0.5)
            yy = xx*c[0] + c[1]
            plt.plot(xx,yy,f'C{counter}--',label=f'Sat {counter}')
            counter += 1
        plt.legend()
        plt.ylim(-0.5,self.image.shape[0]+0.5) #*y is 0 in shape (ble)
        
    def _find_center(self):
        """Finds the centers of the detected streaks (rri/ble)"""
        
        centers = []
        lengths = []
        angles = []
        cut_dims = []
        for c in self.streak_coef:
            # print("c:", c)
            xx = np.arange(0,self.image.shape[1],0.5)
            yy = xx*c[0] + c[1]
            ind = (yy >= 0) & (yy <= self.image.shape[0]) #*ble added = to inequality, so lines on edges were detected. They should get droped later. 
            yy = yy[ind]; xx = xx[ind]
            # print("xx,yy:",xx, yy)
            centers += [[np.nanmean(xx),np.nanmean(yy)]]
            lengths += [np.sqrt((xx[0]-xx[-1])**2 + (yy[0] - yy[-1])**2)]
            angles += [np.arctan2(yy[-1] - yy[0], xx[-1] - xx[0]) * 180 / np.pi]
            cut_dims += [[abs(xx[0] - xx[-1])/2,abs(yy[0]-yy[-1])/2]]
        self.centers = np.array(centers)
        self.lengths = np.array(lengths)
        self.angles = np.array(angles)
        self.cut_dims = (np.array(cut_dims) * 1.5).astype(int) #! divide by 2, multiply by 1.5??? (ble)
        # a near horizontal or vertical streak spans almost nothing in one
        # axis, so keep room for the full width of the streak and some sky
        widths = np.atleast_1d(getattr(self,'streak_widths',[]))
        min_half = int(max(30, 8*np.nanmax(widths))) if len(widths) > 0 else 30
        self.cut_dims = np.maximum(self.cut_dims, min_half)
        
        # print("centers:",self.centers)

        satcat = pd.DataFrame([])
        satcat['xint'] = self.centers[:,0].astype(int)
        satcat['yint'] = self.centers[:,1].astype(int)
        self.satcat = satcat
        
    
    def make_mask(self,thickness=None):
        """
        Build a binary pixel mask for each detected satellite streak.

        A thick line is drawn along each trajectory in ``self.streak_coef`` and
        the per-streak binary masks are stored in ``self.mask``.  The union of
        all masks is stored in ``self.total_mask``.

        Parameters
        ----------
        thickness : int or None, optional
            Width in pixels of the mask line drawn over each streak.  If None,
            ``self.thickness`` is used. Default is None.
        """
        if thickness is None:
            thickness = self.thickness
        # create a black image with the same size as the input image
        # loop through the consolidated lines
        sat_mask = []
        for c in self.streak_coef:
            xx = np.arange(0,self.image.shape[1],0.5)
            yy = xx*c[0] + c[1]
            ind = (yy > 0) & (yy < self.image.shape[0])
            yy = yy[ind]; xx = xx[ind]
            
            # a fresh array per streak, otherwise every mask is the union of them all
            mask = np.zeros(self.image.shape,dtype=np.uint8)
            tmp = cv2.line(mask, (int(xx[0]), int(yy[0])), (int(xx[-1]), int(yy[-1])), 255, thickness=thickness)
            tmp[tmp > 0] = 1
            sat_mask += [tmp]

        # The pixels that are covered by the line will have a value of 8 in the mask
        # You can use this mask to extract the pixels that belong to the lines
        sat_mask = np.array(sat_mask).astype(int)
        if len(sat_mask) == 0:
            sat_mask = np.zeros(self.image.shape,dtype=int)
        
        self.mask = sat_mask

        tmp = np.nansum(self.mask,axis=0)
        tmp[tmp > 0] = 1
        self.total_mask = tmp.astype(int)
        
    def make_satellite_psf(self):
        """
        Construct a trail PSF for each detected satellite streak.

        For every streak in ``self.streak_coef`` a PSF is created whose length,
        angle, and width are derived from the corresponding entry in
        ``self.cut_dims``, ``self.angles``, and ``self.lengths``, using the
        profile type (Gaussian or Moffat) and parameters from ``self.star_psf``.
        The resulting PSF objects are stored in ``self.sat_psfs``.
        """
        self.sat_psfs = []
        for i in range(self.sat_num):
            if 'gaussian' in self.star_psf.psf_profile:

                #TODO create first, then fit before adding to list. 

                thisPsf= create_psf(self.cut_dims[i,0]*2+1,self.cut_dims[i,1]*2+1,angle = self.angles[i],length = self.lengths[i],stddev=self.star_psf.stddev) #! another multiply by 2 of cutdims. Now we are at 1.5 times the original lenght??? (ble)
                
                # thisPsf.fit_psf(np.nanmedian(self.cube, axis=0))

                self.sat_psfs += [thisPsf]
            elif 'moffat' in self.star_psf.psf_profile:
                self.sat_psfs += [create_psf(self.cut_dims[i,0]*2+1,self.cut_dims[i,1]*2+1,angle = self.angles[i],
                                           length = self.lengths[i],alpha=self.star_psf.alpha,beta=self.star_psf.beta)]
            # elif "moffat_sat" in self.star_psf.psf_profile:
            #     self.sat_psfs += [[create_psf(self.cut_dims[i,0]*2+1,self.cut_dims[i,1]*2+1,angle = self.angles[i],
            #                                length = self.lengths[i],alpha=self.star_psf.alpha,beta=self.star_psf.beta)]]
        
            
            
    def _streak_model(self,i):
        """Full-frame image of streak ``i`` with unit flux, at its fitted position."""
        psf = self.sat_psfs[i]
        psf.generate_line_psf(shiftx=psf.source_x,shifty=psf.source_y)
        stamp = psf.longpsf.copy()
        psf.generate_line_psf()
        ny,nx = self.cube.shape[1:]
        hx = int(self.cut_dims[i,0]); hy = int(self.cut_dims[i,1])
        x0 = int(self.satcat['xint'].values[i]) - hx; y0 = int(self.satcat['yint'].values[i]) - hy
        model = np.zeros((ny,nx))
        xa = max(x0,0); xb = min(x0+stamp.shape[1],nx); ya = max(y0,0); yb = min(y0+stamp.shape[0],ny)
        model[ya:yb,xa:xb] = stamp[ya-y0:yb-y0,xa-x0:xb-x0]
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
        sat_series = [None]*self.sat_num
        sat_sections = [None]*self.sat_num
        width_trends = [None]*self.sat_num
        self.source_masks = [None]*self.sat_num
        models = [None]*self.sat_num
        passes = 2 if self.sat_num > 1 else 1
        for n in range(passes):
            for i in range(self.sat_num):
                cube = self.cube
                if n > 0:
                    # remove the other streaks as fitted so far
                    cube = self.cube - sum(models[j][np.newaxis]*sat_fluxes[j][:,np.newaxis,np.newaxis]
                                           for j in range(self.sat_num) if j != i)
                cut = cube_cutout(cube,self.satcat.iloc[i],self.cut_dims[i,0],self.cut_dims[i,1])[0]
                psf = self.sat_psfs[i]

                if n == 0:
                    psf.sat_psf_from_opt_params(self.optParams[i])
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
                if self.chromatic_psf and (n == passes-1):
                    # seeing is sharper in the red: let the PSF width follow wavelength
                    psf.source_x = xoff; psf.source_y = yoff
                    wscale = psf.fit_width_trend(cut,self.wavelength)
                    psf.source_x = xoff; psf.source_y = yoff
                    width_trends[i] = psf.width_trend
                flux,res = psf.psf_flux_cube(cut,labels=labcut,width_scale=wscale)
                sat_fluxes[i] = np.array(flux)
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
                if passes > 1:
                    models[i] = self._streak_model(i)

                self.satcat.loc[self.satcat.index[i],'x'] = self.satcat['xint'].values[i] + xoff
                self.satcat.loc[self.satcat.index[i],'y'] = self.satcat['yint'].values[i] + yoff
                self.satcat.loc[self.satcat.index[i],'xoff'] = xoff
                self.satcat.loc[self.satcat.index[i],'yoff'] = yoff
        self.sat_fluxes = np.array(sat_fluxes) #* 1e-20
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
        Checks to see if the streak in inside the the image dimensions (ble)

        Parameters
        ----------
            reqLenIn: int, optional
                The number of points of the streak inside the image, default 10. Its a magic number 
        """
        oldCoefs = self.streak_coef
        toDrop = []
        if len(oldCoefs)>0:
            for i, coef in enumerate(oldCoefs):
                shape = self.image.shape #! Had shapes the wrong way around. 1 is x, 0 is y. 
                xs = np.linspace(0,shape[1],4*shape[0])
                ys = coef[0]*xs +coef[1]
                
                inFrame = ys[np.nonzero((ys>=0) & (ys<=shape[0]))] #making sure that the line detected is actually in the image
                if len(inFrame)<reqLenIn: 
                    #TODO remove steak
                    toDrop.append(i)
                    print(f"Should remove {coef} as it isn't in the frame\n")
        
        newCoefs = np.delete(oldCoefs, toDrop, axis=0)
        self.streak_coef = newCoefs



    def scan_for_parallel_streaks(self, interestWidth:int,peakWidth:int = 1, plotting:bool=False, diagnosing:bool= False, saving:bool=False):
        """Rotates and Scans horizontally for streaks (ble)
        
        Parameters
        ----------
            interestWidth: int, required
            The search width around a Hough transform found peak to scan for other peaks. 

            peakWidth: int, optional
                The FWHM of the assumed Gaussian streaks. It is to be used to check the distance between peaks.
                Default 1, suggested to be ~5

            plotting: bool, optional
                Decide to plot the outputs by setting True. Default False. Some of the on image plots are made elsewhere, so should probably remain False.
            
            diagnosing: bool, optional
                Plot even more checks of the functionallity. Default False. These are not plots made elsewhere, but also not helpful when they are working as intended.
            
            saving: bool optional
                If the figures should be saved
        
        Returns
        -------
            Nothing, but changes self.streak_coef
        """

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
                ax3.axhline(mean + 4*sig, label=f"Detection lower limit, $\mu + 4\sigma$", ls=":", c="r")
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

    def rotMax(self, coef):

        """coef = [theta, c], with theta in *degrees* """

        theta,c = coef

        image = self.unaltered_image
        
        image[~np.isfinite(image)]=0

        rotIm = ndimage.rotate(image, theta, cval=np.nan)
        # rotIm = rotIm.astype(np.float64)
        # rotIm[rotIm<=2] = np.nan

        xLen = image.shape[1]
        offset = np.sin(np.radians(theta))*xLen
        if theta <0:
            offset=0

        cPrime = int(round(c *np.cos(np.radians(theta)) +offset,0)) 

        # medVals = np.nanmedian(np.where(rotIm>2, rotIm, np.nan), axis=1)

        rotIm[~np.isfinite(rotIm)]=0

        medVals = np.nanmedian(rotIm, axis=1)
        stdVals = np.nanstd(rotIm, axis=1)
        cv=stdVals/medVals

        if self.rotPlot: 

            fig, ax = plt.subplots()
            ax.plot(medVals)
            ax.axvline(cPrime)

            # fig2, ax2 = plt.subplots()
            # ax2.imshow(rotIm, origin="lower")

            return medVals, stdVals, cPrime, offset

        try:
            return -1 * medVals[cPrime]
        except (IndexError, TypeError):
            return 0


    def gaussToOpt(self, xs, mu, sigma, a, k):
        return a*np.exp(-(xs-mu)**2/(2*sigma**2)) +k #Gaussian profile +k for offset

    def moffat1dToOpt(self, xs, x0, alpha, beta, k):
        return ((beta-1)/(np.pi*(alpha**2)))*(1+(((xs-x0)**2)/(alpha**2)))**(-beta) +k #from astropy Moffat1D() +k for offset

    def opt_streak_params(self, degBound=2, cBound=4):
        self.optParams = []
        self.streakLens = []
        self.streak_widths = []
        for i in range(len(self.streak_coef)):
            m = self.streak_coef[i,0]
            c = self.streak_coef[i,1]

            guessParams = [np.degrees(np.arctan(m)), c]

            self.rotPlot = False

            res = minimize(self.rotMax, guessParams, bounds = [(guessParams[0]-degBound, guessParams[0]+degBound), (guessParams[1]-cBound, guessParams[1]+cBound)], method='nelder-mead')

            self.rotPlot = True
            medVals, stdVals, cPrime, offset = self.rotMax(res.x)

            xVals = np.arange(medVals.shape[0])

            fitHWidth = 15

            fitXVals = xVals[cPrime-fitHWidth: cPrime+fitHWidth]
            fitMedVals = medVals[cPrime-fitHWidth: cPrime+fitHWidth]
            fitSigma = stdVals[cPrime-fitHWidth: cPrime+fitHWidth]

            guessAmp = medVals[cPrime]
            guessK = np.nanmean(medVals[np.nonzero(medVals)])

            guessGauss = [cPrime, 2, guessAmp, guessK] #[mu, sigma, a, k]

            boundsGauss = ([cPrime-0.5,1,2*guessAmp/3,guessK-1],[cPrime+0.5,15,3*guessAmp/2 if guessAmp !=0 else 0.1,guessK+1]) #! conditional to try and stop 0 amp throwing error.

            try:
                popt, pcov = curve_fit(self.gaussToOpt, fitXVals, fitMedVals, p0=guessGauss, sigma=fitSigma, bounds=boundsGauss)
            except (RuntimeError, ValueError):
                popt = guessGauss
                pcov = np.zeros((4, 4))

            r = fitMedVals - self.gaussToOpt(fitXVals, *popt)
            chisq = np.sum((r/fitSigma)**2)
            p = len(popt)
            n = len(fitMedVals)
            aic = chisq + 2*p + (2*p*(p+1))/(n-p-1)

            guessMoffat = [cPrime, 2, 2, guessK]
            boundsMoffat = ([cPrime-0.5,0,0,guessK-1],[cPrime+0.5,5,5,guessK+1])
            try:
                poptM, pcovM = curve_fit(self.moffat1dToOpt, fitXVals, fitMedVals, p0=guessMoffat, sigma=fitSigma, bounds=boundsMoffat)
            except (RuntimeError, ValueError):
                poptM = guessMoffat
                pcovM = np.zeros((4, 4))

            rM = fitMedVals - self.moffat1dToOpt(fitXVals, *poptM)
            chisqM = np.sum((rM/fitSigma)**2)
            pM = len(poptM)
            aicM = chisqM + 2*pM + (2*pM*(pM+1))/(n-pM-1)


            fig, ax = plt.subplots()

            ax.imshow(self.unaltered_image, origin = "lower",cmap="gray")

            xs = np.arange(0,self.unaltered_image.shape[1]+1, dtype=int)

            ax.plot(xs, m*xs+c, ls="--")

            newCoef = [np.tan(np.radians(res.x[0])),res.x[1]]

            ys = newCoef[0]*xs+ newCoef[1]
            ys = (ys+0.5).astype(int)
            # print("Trying to find distance")

            # ind = (ys >= 0) & (ys <= self.image.shape[0])

            # xs=xs[ind]
            # ys=ys[ind]


            # lc = self.image[ys, xs] 
            # goodInds = np.where(lc>2.0)
            # lc = lc[goodInds]
            # xs=xs[goodInds]
            # ys=ys[goodInds]

            # #? distPx = lc.shape[0]
            # #coordStart = skycoord(xs[0], ys[0])
            # #coordEnd = skycoord(xs[-1], ys[-1])
            # #distRad = coordStart.seperation(coordEnd).rad


            # y2 = np.abs(ys[-1]-ys[0])**2 #squared len in px^2
            # x2 = np.abs(xs[-1]-xs[0])**2 #px^2

            # print(x2, y2)


            # xlenPx = self.image.shape[1] #px/arcmin as 1'x1' FOV #! this assumes pos angle of 0
            # ylenPx = self.image.shape[0] #px/arcmin

            # x2 /=xlenPx**2 #arcmin
            # y2 /=ylenPx**2 #arcmin

            # print(x2, y2)

            # distArcmin = np.sqrt(x2+y2)

            # distRad = distArcmin*(np.pi/(60*180))

            # print(f"Angle in image is {distRad} Radians")



            # self.streakLens.append(distRad)



            ax.plot(xs, ys,ls=":")

            ax.set(xlim=(0,self.image.shape[1]), ylim=(0,self.image.shape[0]))



            fig1, ax1 = plt.subplots()
            ax1.imshow(self.image, origin = "lower",cmap="gray")
            ax1.plot(xs, m*xs+c, ls="--", label="Old Streak")
            ax1.plot(xs, newCoef[0]*xs+ newCoef[1],ls=":",label="New Streak")
            ax1.set(xlim=(0,self.image.shape[1]), ylim=(0,self.image.shape[0]))
            ax1.legend()

            fig2, ax2 = plt.subplots(figsize=(12,6))

            modelPlotX = np.linspace(fitXVals[0], fitXVals[-1],1000)

            ax2.errorbar(xVals, medVals, stdVals, fmt="o", label="Medians")
            # ax2.plot(medVals)
            ax2.axvline(cPrime, ls=":",c="k", label=f"c\'")
            ax2.plot(modelPlotX, self.gaussToOpt(modelPlotX, *popt), label=f"Gaussian \n{[f'{val:.2e}' for val in popt]} \nAIC={aic:.2f}", c="tab:orange")

            ax2.plot(modelPlotX, self.moffat1dToOpt(modelPlotX, *poptM), label=f"Moffat \n{[f'{val:.2e}' for val in poptM]} \nAIC={aicM:.2f}", c="tab:green")

            ax2.set(xlim=(fitXVals[0]-1, fitXVals[-1]+1),ylim=(-1, np.max([1.3*medVals[cPrime],1])), xlabel=f"Row (Rotated to \' frame)", ylabel="Median Flux")

            ax2.legend()
            
            if self.savename is not None:
                fig2.savefig(f"{self.savename}psf_fit_medians_sat{i+1}.png")

            # kill


            # self.gaussParams = popt
            # self.moffatParams = poptM

            #TODO calculate these ones.
            #! might have to depend on profile, as x, y could be propto mu or x0
            # length = 1

            # inImageIndex = (ys>=0) & (ys<=self.image.shape[0]) 
            # xx = xs[inImageIndex]
            # yy = ys[inImageIndex]

            # lenght = np.sqrt((xx[0]-xx[-1])**2 + (yy[0] - yy[-1])**2)

            # x_source = 0
            # y_source = 0

            if self.star_psf.psf_profile == 'moffat_sat':
                thisoptParams = [poptM[1],poptM[2]]#, length, res.x[0],x_source,y_source] #right len for moffat [alpha, beta#, length, angle, x_source, y_source]
                newCoef[1] = (poptM[0]-offset)/np.cos(np.arctan(newCoef[0])) #change +c to be from what was found to be peak of distribution

            elif self.star_psf.psf_profile == 'gaussian':
                thisoptParams = [popt[1]]#, length, res.x[0],x_source,y_source] #right len for gaussian [stddev#, length, angle, x_source, y_source]
                newCoef[1] = (popt[0]-offset)/np.cos(np.arctan(newCoef[0]))

            self.streak_coef[i,0] = newCoef[0]
            self.streak_coef[i,1] = newCoef[1]
            self.optParams.append(thisoptParams)
            self.streak_widths.append(popt[1])
        # kill



    def __detection_funcs(self,threshold:float):
        """
        Calls the functions needed for satellite detection in order. The image thershold is set, then the image is dilated to this threshold. Edges and lines are detected with Canny detection and a Hough transform. These lines are then matched if there are multiple of them. If there have been streaks detected, the image is scanned for parallel streaks that have been grouped together as one, and these streaks are then validated for low variation and stellar strings. Streaks that survive these checks are then plotted onto the image. (rri/ble)
        
        Parameters
        ----------
            threshold: float, required 
                This value is used as the number of standard deviations (sigma) that is added to the mean of the image. This sum is then set as self.threshold 
        
        Returns
        -------
            Nothing, but sets many self. variable as it goes, importantly self.streak_coef (2,n ndarray[Floats]) and self.satellite (bool)
        """
        
        if self.detector == 'radon':
            # test every line through the image directly; far more sensitive
            # than thresholding pixels, and it separates parallel streaks itself
            from .streak_detect import find_streaks, streak_coefficients
            img = getattr(self,'unaltered_image',self.image)
            cube = self.cube if (self.cube is not None and np.ndim(self.cube) == 3) else None
            self.streak_info = find_streaks(img,nsigma=self.detect_sigma,cube=cube,grid_angle=self.grid_angle)
            self.streak_coef = streak_coefficients(self.streak_info)
            self.lines = []
            if len(self.streak_coef) > 0:
                self.opt_streak_params()
                self._find_center()
                if len(self.streak_coef) > 0:
                    self.make_mask()
                    self.plot_lines()
                    if self.savename is not None:
                        plt.savefig(self.savename)
            self._detected()
            return
        self._set_threshold(threshold)
        self._dilate()
        self._edges()
        self._lines()
        if len(self.lines) > 1:
            self._match_lines(close=5,minlines=0)            
            self._match_lines(close=60,minlines=1)
        if len(self.streak_coef) > 0:           
            self.scan_for_parallel_streaks(interestWidth=100, peakWidth=5, diagnosing=False, plotting=False, saving=False)  
            
            # print(f"after scan {self.streak_coef}")          
            self.__lc_variation_test(variation_frac=0.3) #* trial with higher frac was sucessful
            #* now consistent. No extra _tpl combined quicklooks without the same streak in a _pst single cube one
            # print(f"after variation{self.streak_coef}") 
            self.__lc_stars_vetting()  #! would throw out sats 
            # #*Had to change this too
            # print(f"after vetting {self.streak_coef}") 

            self.opt_streak_params()

            self._find_center() #! need to go here to update satcat after the vetting

            # kill

            if len(self.streak_coef) > 0:
                self.make_mask()
                self.plot_lines()
                if self.savename is not None:
                    plt.savefig(self.savename)
        self._detected()



    def quick_detection(self,image,threshold:float=3,savename:str|None=None):
        """
        Runs the satellite detection on just an image, without needing a full datacube. If no satellites are detected, it runs again at a higher threshold (rri)

        Parameters
        ----------
            image: Arraylike, required
                The image that is potentially contaminated with satellite streaks
            
            threshold: float, optional
                This value is used as the number of standard deviations (sigma) that is added to the mean of the image. This sum is then set as self.threshold. Default is 3 
            
            savename str | None, optional
                The path/to/file/name to save any plots made during the run. Default is None, needs to be given if saving figures is desired.
        
        Returns
        -------
            Nothing
        """
        self.image = image
        self.unaltered_image = image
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
        Save the extracted satellite spectra to disk as NumPy ``.npy`` files.

        Each spectrum is saved as a two-column array of (wavelength, flux) to
        ``<savepath>/sat_N.npy``, where N is the one-based satellite index.

        Parameters
        ----------
        savepath : str, optional
            Directory to save the spectrum files. Default is ``'.'``.
        spatial : bool, optional
            Reserved for future use; currently unused. Default is False.
        """
        for i in range(len(self.sat_fluxes)):
            save = np.array([self.wavelength,self.sat_fluxes[i]]).T
            # np.save(savepath + f'sat_{i+1}.png',save) #* Doesn't need the .png on the end
            np.save(savepath + f'sat_{i+1}',save) 
            ser = getattr(self,'sat_series',[None]*len(self.sat_fluxes))[i]
            if ser is not None:
                np.savez(savepath + f'sat_{i+1}_series',wavelength=self.wavelength,**ser)

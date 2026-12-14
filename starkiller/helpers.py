"""
Utility functions for the starkiller pipeline, including source catalogue queries,
coordinate transformations, PSF-based spectral extraction, spectral smoothing and
binning, stellar model matching with extinction fitting, redshift estimation, and
image background estimation.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import pysynphot as S
from extinction import fitzpatrick99, apply

from joblib import Parallel, delayed

import multiprocessing
from .trail_psf import create_psf
from .mangle import *

from scipy.optimize import minimize
from scipy.stats import pearsonr
from scipy.signal import savgol_filter
from glob import glob
import astropy.table as at
from astropy.coordinates import SkyCoord, Angle
from astropy.stats import sigma_clipped_stats

from scipy import signal
from scipy.interpolate import interp1d

from astroquery.vizier import Vizier
from tqdm.notebook import trange, tqdm

import os
package_directory = os.path.dirname(os.path.abspath(__file__)) + '/'

def get_gaia_region(ra,dec,size=0.4, magnitude_limit = 21, release='gaiadr4',
                    tap_url='https://gea.esac.esa.int/tap-server/tap/sync'):
    """
    Get the coordinates and mag of all Gaia sources in the field of view,
    queried directly from the ESA Gaia archive.

    Parameters:
    ----------
        ra : float
            RA of the search area in degrees
        dec : float 
            Dec of the search field in degrees
        size : float
            Radius of the cone search in arcsec
        magnitude_limit : float
            cutoff for Gaia sources
        release : str
            Gaia archive schema to query, e.g. 'gaiadr4' or 'gaiadr3'.
        tap_url : str
            Synchronous TAP endpoint of the Gaia archive.
    
    Returns:
    --------
    result : pandas dataframe
        Dataframe containing the results of the query. Positions are at the
        catalogue reference epoch (``ref_epoch``); proper motions are included
        but not applied.
    """
    import requests
    from io import StringIO
    ra = float(np.atleast_1d(ra)[0]); dec = float(np.atleast_1d(dec)[0])
    query = (f"SELECT source_id, ra, dec, ref_epoch, parallax, pmra, pmdec, "
             f"phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag "
             f"FROM {release}.gaia_source "
             f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},{size/3600})) "
             f"AND phot_g_mean_mag < {magnitude_limit}")
    response = requests.post(tap_url,data={'REQUEST':'doQuery','LANG':'ADQL',
                                           'FORMAT':'csv','QUERY':query},timeout=120)
    response.raise_for_status()
    result = pd.read_csv(StringIO(response.text))

    if len(result) == 0:
        raise ValueError('Either no sources were found in the query region '
                         'or the Gaia archive is unavailable')

    result = result.rename(columns={'phot_g_mean_mag':'G_mag','source_id':'id',
                                    'phot_bp_mean_mag':'BP_mag','phot_rp_mean_mag':'RP_mag'})
    result['G_filt'] = 'GAIA/GAIA3.G'
    result['G_mag'] += 0.118 # Correct Gaia G from Vega to AB magnitude system

    return result

def _get_skymapper(ra,dec,rad = 0.4,magnitude_limit=25,star_lim=0.8):
    """Query the SkyMapper cone-search service and return a cleaned source catalogue."""
    query = f'https://skymapper.anu.edu.au/sm-cone/public/query?RA={ra}&DEC={dec}&SR={rad}&RESPONSEFORMAT=CSV'
    sm = pd.read_csv(query)
    if len(sm) > 0:
        keep = ['object_id','raj2000','dej2000','u_psf', 'e_u_psf',
                'v_psf', 'e_v_psf','g_psf', 'e_g_psf','r_psf', 
                'e_r_psf','i_psf', 'e_i_psf','z_psf', 'e_z_psf','class_star']
        sm = sm[keep]
        sm = sm.rename(columns={'raj2000':'ra','dej2000':'dec','u_psf':'u_mag',
                                'v_psf':'v_mag','g_psf':'g_mag','r_psf':'r_mag',
                                'i_psf':'i_mag','z_psf':'z_mag',
                                'e_u_psf':'e_umag','e_v_psf':'e_vmag','e_g_psf':'e_gmag',
                                'e_r_psf':'e_rmag','e_i_psf':'e_imag','e_z_psf':'e_zmag'})
        sm['id'] = deepcopy(sm['object_id'].values)
        sm = sm.loc[sm.r_mag <= magnitude_limit]
        sm = sm.loc[sm.class_star >= star_lim]

        sm['r_filt'] = 'SkyMapper/SkyMapper.r'
        sm['g_filt'] = 'SkyMapper/SkyMapper.g'
        sm['i_filt'] = 'SkyMapper/SkyMapper.i'
        sm['z_filt'] = 'SkyMapper/SkyMapper.z'
    else:
        sm = None
    return sm


def min_dist(x1,y1,x2,y2):
    """
    Calculate the minimum distances between an 2 groups of points.

    Parameters
    ----------
    x1 : numpy ndarray
        x positions from group 1
    y1 : numpy ndarray
        y positions from group 1
    x2 : numpy ndarray
        x positions from group 2
    y2 : numpy ndarray
        y positions from group 2

    Returns
    -------
    md : numpy ndarray
        Array containing the smallest distances between the two groups for each entry.
    """
    dx = x1[:,np.newaxis] - x2[np.newaxis,:]
    dy = y1[:,np.newaxis] - y2[np.newaxis,:]
    d = np.sqrt(dx**2 + dy**2)
    md = np.nanmin(d,axis=1)
    return md

def minimize_dist(offset,x1,y1,x2,y2,image):
    """
    Minimizing function to find the minimum distance between 2 sets of xy coordinates.

    Parameters 
    ----------
    offset : offset : numpy ndarray, list
        Parameters used in the coordinate shift: [0] is the x shify; [1] is the y shift; [3] is the rotation
    x1 : numpy ndarray
        x positions from group 1
    y1 : numpy ndarray
        y positions from group 1
    x2 : numpy ndarray
        x positions from group 2
    y2 : numpy ndarray
        y positions from group 2
    image : numpy ndarray
        Target image, used to get the image dimensions correct.

    Returns
    -------
    mean_mdist : float
        Mean distance for between all sources in groups 1 and 2.


    """
    x,y = transform_coords(x1,y1,offset,image)

    ind = (x > 0) & (x < image.shape[1]) & (y > 0) & (y < image.shape[0])
    x = x[ind]; y = y[ind]
    mdist = min_dist(x2,y2,x,y)
    mean_mdist = np.nanmean(mdist)
    return mean_mdist

def basic_image(offset,x,y,image,kernel):
    """
    Create a simplistic catalog image from input positions and a convolution kernel. Sources are added to the array then convolved with the kernel.

    Parameters
    ----------
    offset : numpy ndarray, list
        Parameters used in the coordinate shift: [0] is the x shify; [1] is the y shift; [3] is the rotation
    x : numpy ndarray 
        x positions of the catalog sources 
    y : numpy ndarray 
        y positions of the catalog sources 
    image : numpy ndarray
        Target image, used to get the image dimensions correct.
    kernel : numpy ndarray
        Convolution kernel to create the simple image from the catalog sources.
    """
    x,y = transform_coords(x,y,offset,image)
    
    cut = (0<=x) & (x < image.shape[1]) & (0<=y) & (y < image.shape[0])
    x = x[cut]; y = y[cut]
    guess = np.zeros_like(image)
    guess[y.astype(int),x.astype(int)] = 1
    guess = (signal.fftconvolve(guess,kernel,mode='same') > 0.1) * 1.0
    return guess

def minimize_cats(offset,x,y,image,kernel):
    """
    Simplistic minimising function for finding an alignment between an image and a catalog by subtracting a convolved source image from the target image.

    Parameters
    ----------
    offset : numpy ndarray, list
        Parameters used in the coordinate shift: [0] is the x shify; [1] is the y shift; [3] is the rotation
    x : numpy ndarray
        x coordinates of the sources 
    y : numpy ndarray
        y coordinates of the sources 
    image : numpy ndarray 
        Boolean image to compare the catalog positions to.
    kernel : numpy ndarray 
        Basic kernel which is used to create a basic image from the x y catalog positions.

    Returns
    -------
    res : float
        Residual of the difference
    """
    guess = basic_image(offset,x,y,image,kernel)
    res = np.nansum(image - guess)
    return res



def transform_coords(x,y,param,image):
    """
    Transforms the input coordinates by x/y shifts and a rotation around the image center.

    Parameters
    ----------
    x : numpy ndarray
        x positions 
    y : numpy ndarray
        y positions 
    param : numpy ndarray, list 
        Parameters used in the coordinate shift: [0] is the x shify; [1] is the y shift; [3] is the rotation
    image : numpy ndarray
        Image that the coordinates are being applied to, this is only used to get the center of rotation.

    Returns
    -------
    xx : numpy ndarray
        new x positions 
    yy : numpy ndarray
        new y positions 
    """
    sx = x + param[0]
    sy = y + param[1]
    cx = image.shape[1]/2; cy = image.shape[0]/2
    xx = cx + ((sx-cx)*np.cos(param[2])-(sy-cy)*np.sin(param[2]))
    yy = cy + ((sx-cx)*np.sin(param[2])+(sy-cy)*np.cos(param[2]))
    ind = (xx > 0) & (xx < image.shape[1]) & (yy > 0) & (yy < image.shape[0])
    #xx = xx[ind]; yy = yy[ind]
    return xx, yy

def get_star_cuts(x_length,y_length,image,cat,norm=False):
    """
    Create image cutouts of sources based on xy positions from the input catalog.

    Parameters
    ----------
    x_length : int
        Length of the x dimension of the cutout
    y_length : int
        Length of the y dimension of the cutout 
    image : numpy ndarray 
        Image to make the cutout from 
    cat : pandas DataFrame 
        Catalog of sources containing the xy pixel position
    norm : Bool
        Option to normalise the cutouts.

    Returns
    -------
    star_cuts : numpy ndarray
        Cutouts of the sources defined in the catalog 
    good : numpy ndarray
        Array of boolean entries defining if sources are good or not. Bad sources are close to the edge.
    """
    pad = np.nanmax([y_length,x_length])*2
    image = np.pad(image,pad) 
    image[image==0] = np.nan
    try:
        x = cat['xint'].values + pad; y = cat['yint'].values + pad
    except:
        x = [cat['xint'] + pad]; y = [cat['yint'] + pad]
    star_cuts = []
    good = []
    
    for i in range(len(x)):
        c = image[int(y[i]-y_length):int(y[i]+y_length+1), int(x[i]-x_length):int(x[i]+x_length+1)]  #! could get here and them not be ints, unsure how... (ble)
        
        my,mx = np.where(np.nanmax(c) == c)
        star_cuts += [c]
        nancheck = np.sum(np.isnan(c))
        pixs = c.shape[0] * c.shape[1]
        if ((mx > 2) & (mx < c.shape[1]-2) & (my > 2) & (my < c.shape[0]-2)).any() & (nancheck/pixs<0.2):
            good += [True]
        else:
            good += [False]
    star_cuts = np.array(star_cuts)
    good = np.array(good)
    if norm:
        star_cuts = star_cuts / np.nansum(star_cuts,axis=(1,2))[:,np.newaxis,np.newaxis]
    return star_cuts, good
    
def replace_cut(x_length,y_length,image,cuts,cat):
    """
    Attempt to repace the source in the cutout (dont think this is used.)

    Parameters
    ----------
    x_length : int
        Length of the x dimension of the cutout
    y_length : int
        Length of the y dimension of the cutout 
    image : numpy ndarray 
        Image to make the cutout from 
    cuts : numpy ndarray 
        Array of cutouts in the image to be placed back in.
    cat : pandas DataFrame
        Catalog of sources containing their coordinates.

    Retrurns
    --------
    replace : numpy ndarray
        Image where the cutouts have been replaced into it.

    """
    pad = np.nanmax([y_length,x_length])*2
    image = np.pad(image,pad) 
    image[image==0] = np.nan
    x = cat['xint'].values + pad; y = cat['yint'].values + pad
    star_cuts = []
    good = []
    replace = deepcopy(image)
    for i in range(len(cat)):
        replace[y[i]-y_length:y[i]+y_length+1,x[i]-x_length:x[i]+x_length+1] = cuts[i]
    replace = replace[pad:-pad,pad:-pad]
    return replace

def replace_cube(cube,cut,x_length,y_length,cat):
    """
    Replace source cutouts back into every wavelength slice of a data cube.

    Parameters
    ----------
    cube : numpy ndarray
        3-D data cube of shape (n_wavelengths, ny, nx).
    cut : numpy ndarray
        Array of replacement cutouts with shape (n_wavelengths, ny_cut, nx_cut).
    x_length : int
        Half-width of the cutout in the x dimension.
    y_length : int
        Half-height of the cutout in the y dimension.
    cat : pandas DataFrame
        Source catalogue containing pixel coordinates of sources.

    Returns
    -------
    replace : numpy ndarray
        Data cube with the cutouts inserted at the source positions.
    """
    replace = deepcopy(cube)
    for i in range(len(cube)):
        replace[i] = replace_cut(x_length,y_length,cut[i],cat)
    return replace


def psf_spec(cube,psf,data_psf=None,fitpos=True,pos_bound=None):
    """
    Fit a PSF model to each wavelength slice of a cube and extract the source flux.

    Parameters
    ----------
    cube : numpy ndarray
        3-D data cube of shape (n_wavelengths, ny, nx) to extract flux from.
    psf : trail_psf.create_psf
        PSF object used to model and fit the source.
    data_psf : numpy ndarray, optional
        External PSF image to use in fitting. The default is None.
    fitpos : bool, optional
        If True, fit the source position before extracting flux. The default is True.
    pos_bound : float, optional
        Search radius in pixels for the position fit. If None, the radius is
        derived automatically from the PSF trail length.

    Returns
    -------
    flux : numpy ndarray
        Per-wavelength flux of the source.
    residual : numpy ndarray
        Per-wavelength residual images from the PSF fit.
    xoff : float
        Median x offset of the source from the PSF fit.
    yoff : float
        Median y offset of the source from the PSF fit.
    """
    #if data_psf is None:
    #   psf_tuning = '' 
    #else:
    #   psf_tuning = ' data'
    #if len(psf_param) > 3:
    #   psf = create_psf(x=cube.shape[2],y=cube.shape[1],alpha=psf_param[0],
    #             beta=psf_param[1],length=psf_param[2],angle=psf_param[3],
    #             psf_profile='moffat'+psf_tuning)
    #   l = psf_param[2]
    #else:
    #   psf = create_psf(x=cube.shape[2],y=cube.shape[1],stddev=psf_param[0],
    #             length=psf_param[1],angle=psf_param[2],
    #             psf_profile='gaussian'+psf_tuning)
       
    l = psf.length
    if pos_bound is None:
        if l < 2:
            r = 0.5
        else:
            r = 0.05 * l
            if r > 2:
                r = 2
            else:
                r = 1.5
    else:
        r = pos_bound

    if fitpos:
        psf.fit_pos(np.nanmean(cube,axis=0),range=r)
        xoff = psf.source_x; yoff = psf.source_y
    else:
        xoff = 0; yoff = 0
    
    
    #flux,res = zip(*Parallel(n_jobs=num_cores)(delayed(psf.psf_flux)(image) for image in cube))
    #psf.data_psf = data_psf
    # one PSF render and one linear solve for every wavelength slice
    flux, residual = psf.psf_flux_cube(cube)
    flux = np.array(flux)
    flux[flux<0] = 0
    xoff = np.nanmedian(np.array(xoff)); yoff = np.nanmedian(np.array(yoff))
    return flux,residual, xoff, yoff

def cube_cutout(cube,cat,x_length,y_length):
    """
    Extract per-source cutout sub-cubes from a data cube.

    Parameters
    ----------
    cube : numpy ndarray
        3-D data cube of shape (n_wavelengths, ny, nx).
    cat : pandas DataFrame
        Source catalogue containing pixel coordinates of sources.
    x_length : int
        Half-width of each cutout in the x dimension.
    y_length : int
        Half-height of each cutout in the y dimension.

    Returns
    -------
    cuts : numpy ndarray
        Array of shape (n_sources, n_wavelengths, 2*y_length+1, 2*x_length+1)
        containing the cutout sub-cubes for each source.
    """
    cube = np.asarray(cube)
    try:
        x = np.atleast_1d(cat['xint'].values).astype(int)
        y = np.atleast_1d(cat['yint'].values).astype(int)
    except AttributeError:
        x = np.array([int(cat['xint'])])
        y = np.array([int(cat['yint'])])
    x_length = int(x_length); y_length = int(y_length)
    nl, ny, nx = cube.shape
    dtype = cube.dtype if np.issubdtype(cube.dtype, np.floating) else float
    # Copy only the part of each stamp that overlaps the cube; the rest stays
    # NaN. Padding the whole cube first costs many times its size in memory
    # when the stamp is as large as the image, as it is for a satellite streak.
    cuts = np.full((len(x), nl, 2*y_length+1, 2*x_length+1), np.nan, dtype=dtype)
    for i in range(len(x)):
        y0 = y[i] - y_length; x0 = x[i] - x_length
        ya = max(y0, 0); yb = min(y0 + 2*y_length + 1, ny)
        xa = max(x0, 0); xb = min(x0 + 2*x_length + 1, nx)
        if (yb > ya) and (xb > xa):
            cuts[i, :, ya-y0:yb-y0, xa-x0:xb-x0] = cube[:, ya:yb, xa:xb]
    return cuts


def get_specs(cat,cube,x_length,y_length,psf,lam,num_cores,data_psf=None,fitpos=True):
    """
    Extract PSF-fitted spectra for all sources in the catalogue from a data cube.

    Parameters
    ----------
    cat : pandas DataFrame
        Catalogue of sources containing their pixel coordinates.
    cube : numpy ndarray
        3-D data cube of shape (n_wavelengths, ny, nx).
    x_length : int
        Half-width of each source cutout in the x dimension.
    y_length : int
        Half-height of each source cutout in the y dimension.
    psf : trail_psf.create_psf
        PSF object used to model and fit each source.
    lam : numpy ndarray
        Wavelength array corresponding to the cube slices.
    num_cores : int
        Number of parallel worker processes to use.
    data_psf : numpy ndarray, optional
        External PSF image for fitting. The default is None.
    fitpos : bool, optional
        If True, fit the source position before extracting flux. The default is True.

    Returns
    -------
    specs : list
        List of pysynphot ArraySpectrum objects, one per source.
    residual : numpy ndarray
        Per-wavelength residual images from the PSF fits.
    cat : pandas DataFrame
        Source catalogue updated with fitted x/y offsets.
    """
    cuts = cube_cutout(cube,cat,x_length,y_length)
    ind = np.arange(0,len(cuts)+1)
    #num_cores = multiprocessing.cpu_count() - 3
    specs = []
    residual = []
    flux, res, xoff, yoff = zip(*Parallel(n_jobs=num_cores,verbose=0)(delayed(psf_spec)(cut,psf,data_psf,fitpos) for cut in cuts))
    #flux = np.zeros(len(cuts)); res = np.zeros(len(cuts))
    #xoff = np.zeros(len(cuts)); yoff = np.zeros(len(cuts))
    #for i in range(len(cuts)):
    #   f, r, xo, yo = psf_spec(cuts[i],psf_params)
    #   flux[i] = f; res[i] = r; xoff[i] = xo; yoff[i] = yo

    residual = np.array(res)
    cat['x_offset'] = xoff
    cat['y_offset'] = yoff
    cat['x'] = cat['xint'].values + xoff
    cat['y'] = cat['yint'].values + yoff
    for i in range(len(cuts)):
        #flux, res, xoff, yoff = psf_spec(cuts[i],psf_params,num_cores=num_cores)
        spec = S.ArraySpectrum(lam,flux[i]*1e-20,fluxunits='flam',name=cat.iloc[i].id)
        specs += [spec]

    return specs, residual, cat


def psf_spec2(cube,psf,data_psf=None):
    """
    Create a PSF and fit it to the input cube. Then calculate the flux of the source in the image.

    Parameters
    ----------
    cube : numpy ndarray
        Image to calculate the flux of.
    psf_param : numpy ndarray
        Parameters used to create the PSF. [0] is the FWHM; [1] is the length of the PSF; [2] is the angle of the PSF.
    data_psf : numpy ndarray
        PSF to use in the fitting process. The default is None, which means a PSF will be created from the input image.

    Returns
    -------
    flux : float
        Flux of the source in the image.
    residual : numpy ndarray
        Residual of the PSF fit to the image.
    xoff : float
        X offset of the source from the PSF fit.
    yoff : float
        Y offset of the source from the PSF fit.
    """
    #if data_psf is None:
    #   psf_tuning = '' 
    #else:
    #   psf_tuning = ' data'
    #if len(psf_param) > 3:
    #   psf = create_psf(x=cube.shape[2],y=cube.shape[1],alpha=psf_param[0],
    #             beta=psf_param[1],length=psf_param[2],angle=psf_param[3],
    #             psf_profile='moffat'+psf_tuning)
    #   l = psf_param[2]
    #else:
    #   psf = create_psf(x=cube.shape[2],y=cube.shape[1],stddev=psf_param[0],
    #             length=psf_param[1],angle=psf_param[2],
    #             psf_profile='gaussian'+psf_tuning)
    l = psf.length
    if l < 5:
        r = 1
    else:
        r = 1
    psf.fit_pos(np.nanmean(cube,axis=0),range=r)
    xoff = psf.source_x; yoff = psf.source_y
    
    
    #flux,res = zip(*Parallel(n_jobs=num_cores)(delayed(psf.psf_flux)(image) for image in cube))
    flux = []
    res = []
    psf.data_psf = data_psf
    for image in cube:
        f,r = psf.psf_flux(image)
        flux += [f]
        res += [r]
    
    flux = np.array(flux)
    flux[flux<0] = 0
    residual = np.array(res)
    xoff = np.nanmedian(np.array(xoff)); yoff = np.nanmedian(np.array(yoff))
    return flux,residual, xoff, yoff

def _smooth_spec(spec,sigma=10,repeats=3,smooth_bin=51):
    """Iteratively mask sharp spectral features and return a Savitzky-Golay smoothed spectrum."""
    flux = deepcopy(spec.flux)
    y = deepcopy(spec.flux)
    med = np.nanmedian(y)
    if med > 0:
        for repeat in range(repeats):
            med = np.nanmedian(y)
            y /= med
            x = spec.wave
            dy_dx = np.abs(np.gradient(y, x))
            m, med, std = sigma_clipped_stats(dy_dx)

            # Define a threshold for the gradient (you may need to tune this)
            gradient_threshold = med + sigma * std
            # Identify where the gradient exceeds the threshold
            sharp_feature_mask = (dy_dx > gradient_threshold) | np.isnan(dy_dx)
            y[sharp_feature_mask] = np.nan
            finite = np.isfinite(y) & np.isfinite(x)

            x_valid = x[~sharp_feature_mask & finite]  # x values where sharp features are not present
            y_valid = flux[~sharp_feature_mask & finite]  # corresponding y values
            if len(x_valid) > 10:
                # Clip or smooth the spectrum at sharp features (using Gaussian smoothing as an example)
                interp_func = interp1d(x_valid, y_valid, kind='linear', fill_value="nan",bounds_error=False)
            else:
                print('bad')
                return S.ArraySpectrum(x,y * 0,fluxunits='flam',name=str(spec.name)+'_smooth')
        # Apply the interpolation to fill the masked sharp feature regions
        y_filled = flux.copy()
        y_filled[sharp_feature_mask | ~finite] = interp_func(x[sharp_feature_mask | ~finite])
        y_filled = y_filled

        y_smooth = savgol_filter(y_filled,smooth_bin,1)

        s = S.ArraySpectrum(x,y_smooth,fluxunits='flam',name=str(spec.name)+'_smooth')
    else:
        s = deepcopy(spec)
    return s
        
def downsample_spec(spec,target_lam):
    """
    Downsample a spectrum to a new wavelength grid.

    Parameters
    ----------
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum
    target_lam : numpy ndarray
        New wavelength grid to downsample to.

    Returns
    -------
    flux : numpy ndarray
        Downsampled spectrum.
    """
    diff = np.gradient(target_lam)
    step = np.min(diff)/10
    lam_grid = np.arange(target_lam[0],target_lam[-1]+step,step)
    int_f = spec.sample(lam_grid)

    lows = target_lam - diff * 2
    highs = target_lam + diff * 2
    lo_idx = np.searchsorted(lam_grid, lows, side='left')
    hi_idx = np.searchsorted(lam_grid, highs, side='right')

    flux = np.array([np.nanmedian(int_f[lo_idx[i]:hi_idx[i]])
                     if hi_idx[i] > lo_idx[i] else np.nan
                     for i in range(len(target_lam))])
    return flux

def _spec_compare(mod_files,lam,flux):
    """
    Compare a spectrum to a set of model spectra.

    Parameters
    ----------
    mod_files : list
        List of model spectra to compare to.
    lam : numpy ndarray
        Wavelength array of the input spectrum.
    flux : numpy ndarray
        Flux array of the input spectrum.

    Returns
    -------
    cors : numpy ndarray
        Array of correlation coefficients for each model spectrum.
    f : numpy ndarray
        Downsampled input spectrum.
    """
    cors = []
    for i in range(len(mod_files)):
        mod = at.Table.read(mod_files[i], format='ascii')
        mod_spec = S.ArraySpectrum(mod['wave'].value,mod['flux'].value,fluxunits='flam')
        f = downsample_spec(mod_spec,lam)
        ff = savgol_filter(f,101,1)
        corr = pearsonr(flux,ff)[0]
        cors += [corr]
    cors = np.array(cors)
    return cors, f

def _compare_catalog(model_files,lam,flux):
    """
    Compare an input spectrum to a set of model spectra.

    Parameters
    ----------
    model_files : list
        List of model spectra to compare to.
    lam : numpy ndarray
        Wavelength array of the input spectrum.
    flux : numpy ndarray
        Flux array of the input spectrum.

    Returns
    -------
    model : pysynphot.spectrum.ArraySpectrum
        Best fitting model spectrum.
    cor : float
        Correlation coefficient of the best fitting model spectrum.
    """
    model_files.sort()
    cors, flux = _spec_compare(model_files,lam,flux)
    ind = np.argmax(cors)
    name = model_files[ind].split('/')[-1].split('.dat')[0]
    model = at.Table.read(model_files[ind], format='ascii')
    if '_a' in name:
        name = name.split('_a')[0]
    model = S.ArraySpectrum(wave=model['wave'].value,#lam_vac2air(model['wave'].value),
                                flux=model['flux'].value,fluxunits='flam',name=name)
    return model, cors[ind]

def match_spec_to_model(specs,mags,pbs,catalog='ck+',num_cores=-1):
    """
    Match a set of observed spectra to the best-fitting stellar model spectra.

    Parameters
    ----------
    specs : list or numpy ndarray
        Observed spectra as pysynphot ArraySpectrum objects.
    mags : numpy ndarray
        Catalogue magnitudes used to normalise the model spectra.
    pbs : dict
        Photometric bandpass objects keyed by filter name, used for normalisation.
    catalog : str, optional
        Model spectral catalogue to search. Supported values are ``'ck+'``
        (Castelli-Kurucz with MARCS and OB-star extensions) and ``'eso'``.
        The default is ``'ck+'``.
    num_cores : int, optional
        Number of parallel worker processes to use. The default is -1 (all cores).

    Returns
    -------
    models : numpy ndarray
        Best-fitting normalised model spectra, one per input spectrum.
    cor : numpy ndarray
        Pearson correlation coefficients for each best-fitting model.
    redshift : list
        Estimated redshift for each observed spectrum.
    ebvs : numpy ndarray
        Best-fitting E(B-V) extinction values for each model.
    """
    specs = np.array(specs)
    #lam = spec.wave
    #flux = spec.flux
    #flux = savgol_filter(flux,101,1)
    if 'ck' in catalog.lower():
        path = f'{package_directory}data/ck04_stsci/*'
        #path = f'{package_directory}data/munari05/*'
        model_files = glob(path)
        #model, cor = _compare_catalog(model_files,lam,flux)
        models, cor, ebvs = _match_obs_to_model(specs,model_files,mags,pbs,num_cores=num_cores)

        if '+' in catalog:
            high_t = []
            low_t = []
            low_temps = []
            high_temps = []
            for i in range(len(models)):
                model = models[i]
                temp = int(model.name.split('_')[-2])
                if temp <= 7000:
                    low_t += [i]
                    low_temps += [temp]
                elif temp >= 15000:
                    high_t += [i]
                    high_temps += [temp]
            high_t = np.array(high_t)
            low_t = np.array(low_t)
            high_temps = np.array(high_temps)
            low_temps = np.array(low_temps)

            if len(low_t) > 0:
                path = f'{package_directory}data/marcs-t02/*'
                model_files = np.array(glob(path))
                temps = np.array([int(x.split('/')[-1][1:5]) for x in model_files])
                ul = np.max(low_temps) + 500; ll = np.min(low_temps) - 500
                if np.min(low_temps) <= 3600:
                    ll = 2500
                ind = (temps >= ll) & (temps <= ul)
                model_files = model_files[ind]
                model2, cor2, ebv = _match_obs_to_model(specs[low_t],model_files,mags[low_t],pbs,num_cores=num_cores)
                ind = cor2 > cor[low_t]
                #models[low_t][ind] = model2[ind]
                #cor[low_t][ind] = cor2[ind]
                #ebvs[low_t][ind] = ebv[ind]
                models[low_t] = model2
                cor[low_t] = cor2
                ebvs[low_t] = ebv

            if len(high_t) > 0:
                path = f'{package_directory}data/griddl-ob-i-line/*'
                model_files = np.array(glob(path))
                model2, cor2, ebv = _match_obs_to_model(specs[high_t],model_files,mags[high_t],pbs,num_cores=num_cores)
                ind = cor2 > cor[high_t]
                #models[high_t][ind] = model2[ind]
                #cor[high_t][ind] = cor2[ind]
                #ebvs[high_t][ind] = ebv[ind]
                models[high_t] = model2
                cor[high_t] = cor2
                ebvs[high_t] = ebv

    elif catalog.lower() == 'eso':
        path = f'{package_directory}data/eso_spec/*'
        model_files = glob(path)
        models, cor, ebvs = _match_obs_to_model(specs,model_files,mags,pbs,num_cores=num_cores)#_compare_catalog(path,lam,flux)
    else:
        m = '!! No valid model spectral catalog selected !!'
        raise ValueError(m)
    redshift = []
    for spec in specs:
        shift,zerr, _ = calc_redshift(spec)
        redshift += [shift]

    #redshift = 0
    #model = model.redshift(-redshift)

    return models, cor, redshift, ebvs



def ebv_minimiser(ebv,model,spec,Rv=3.1):
    """
    Minimising function for fitting extinction to a spectrum.

    Parameters
    ----------
    ebv : float
        E(B-V) value to fit.
    model : pysynphot.spectrum.ArraySpectrum
        Model spectrum to apply the extinction to.
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum to fit the extinction to.
    Rv : float
        Rv value to use in the extinction fit. The default is 3.1.

    Returns
    -------
    res : float
        Negative correlation coefficient of the model spectrum and the input spectrum.
    """
    ext = S.ArraySpectrum(model.wave, 
                    apply(fitzpatrick99(model.wave.astype('double'),ebv*Rv,Rv),model.flux))
    interp = ext.sample(spec.wave)
    corr = pearsonr(savgol_filter(spec.flux,101,1),savgol_filter(interp,101,1))[0]
    res = np.log(1-corr)
    
    return res

def fit_extinction(model,spec,Rv = 3.1):
    """
    Find the best extinction value to maximuze the correlation coefficient between the input spectrum and the model spectrum.

    Parameters
    ----------
    model : pysynphot.spectrum.ArraySpectrum
        Model spectrum to apply the extinction to.
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum to fit the extinction to.
    Rv : float
        Rv value to use in the extinction fit. The default is 3.1.

    Returns
    -------
    ext : pysynphot.spectrum.ArraySpectrum
        Model spectrum with the extinction applied.
    ebv : float
        E(B-V) value that maximizes the correlation coefficient between the input spectrum and the model spectrum.
    """
    lam = spec.wave
    ebv0 = 0
    bounds = [[0,10]]
    res = minimize(ebv_minimiser, ebv0,args=(model,spec,Rv),method='Nelder-Mead',bounds=bounds)
    ebv = res.x[0]
    ext = S.ArraySpectrum(model.wave, 
                    apply(fitzpatrick99(model.wave.astype('double'),ebv*Rv,Rv),model.flux),name=model.name + ' ebv=' + str(np.round(ebv,3)))
    return ext,ebv


def _norm_spec(spec,mag,pbs):
    """
    Normalise the spectrum according to the input catalog magnitudes. If more than 1 filter is present, then the spectrum is mangled to best match all inputs.

    Parameters
    ----------
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum
    mag : numpy ndarray
        Magnitude of the input spectrum
    pbs : numpy ndarray
        Photometric bandpasses corresponding to the input magnitudes.

    Returns
    -------
    norm : pysynphot.spectrum.ArraySpectrum
        Normalised spectrum.
    """
    keys = pbs.keys()
    if len(keys) > 1:
        norm = spec_mangle(spec,mag,pbs,name=spec.name)
    else:
        norm = my_norm(spec,pbs,mag,name=spec.name)
    return norm

def _par_spec_fit(spec,pbs,mag,model_type):
    """
    Parallel function for fitting models to spectra.

    Parameters
    ----------
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum
    pbs : numpy ndarray
        Photometric bandpasses corresponding to the input magnitudes.
    mag : numpy ndarray
        Magnitude of the input spectrum
    model_type : str
        Name of the model catalog to compare to.

    Returns
    -------
    ext : pysynphot.spectrum.ArraySpectrum
        Model spectrum with the extinction applied.
    cor : float
        Correlation coefficient of the best fitting model spectrum.
    ebv : float
        E(B-V) value that maximizes the correlation coefficient between the input spectrum and the model spectrum.
    redshift : float
        Redshift of the input spectrum.
    """
    model,cor,redshift = match_spec_to_model(spec,model_type,mags,pbs)
    model2 = _norm_spec(model,mag,pbs)

    ext, ebv = fit_extinction(model2,spec)

    ext = _norm_spec(ext,mag,pbs)

    return ext, cor, ebv, redshift



def spec_match(specs,mags,filters,model_type='ck+',num_cores=5):
    """
    Match a set of input spectra to model spectra.

    Parameters
    ----------
    specs : list
        List of input spectra.
    mags : numpy ndarray
        Magnitudes of the input spectra.
    filters : numpy ndarray
        Photometric bandpasses corresponding to the input magnitudes.
    model_type : str
        Name of the model catalog to compare to. The default is 'ck+'.
    num_cores : int
        Number of cores to use in the fitting process. The default is 5.

    Returns
    -------
    cal_model : list
        List of model spectra with extinction applied.
    cors : numpy ndarray
        Array of correlation coefficients for each model spectrum.
    ebvs : numpy ndarray
        Array of E(B-V) values for each model spectrum.
    redshift : numpy ndarray
        Array of redshifts for each input spectrum.
    """

    svo_bp=filters
    pbs = load_pbs(svo_bp,0,'AB',SVO=True)
    model,cors,redshift,ebvs = match_spec_to_model(specs,mags,pbs,model_type,num_cores=num_cores)
    #cal_model, cors, ebvs, redshift = zip(*Parallel(n_jobs=num_cores)(delayed(_par_spec_fit)(specs[i],pbs,mags[i],model_type) for i in range(len(specs))))
    '''for i in range(len(specs)):
                    model,cor = match_spec_to_model(specs[i],model_type)
                    model2 = my_norm(model,pbs,np.array([cat.Gmag.values[i]]),name=model.name)
                    ext, ebv = fit_extinction(model2,specs[i])
                    ext = my_norm(ext,pbs,np.array([cat.Gmag.values[i]]),name=ext.name)
                    cors += [cor]
                    cal_model += [model2]
                    ebvs += [ebv]'''
    ebvs = np.array(ebvs)
    cors = np.array(cors)
    return model, cors, ebvs, redshift

def parallel_psf_fit(image,psf,psf_profile):
    """
    Parallel function for fitting a PSF to an image.

    Parameters
    ----------
    image : numpy ndarray
        Input image
    psf : trail_psf.create_psf
        PSF to fit to the image.
    psf_profile : str
        Name of the PSF profile to use.

    Returns
    -------
    params : numpy ndarray
        PSF fit parameters.
    shifts : numpy ndarray
        PSF fit offsets.
    """
    #xlims = image.shape[1] / 3
    #ylims = image.shape[0] / 3
    #if xlims < 10: xlims=10
    #if ylims < 10: ylims=10

    psf.fit_psf(image)#,limx=xlims,limy=ylims)
    psf.generate_line_psf()
    if 'moffat' in psf_profile:
        params = np.array([psf.alpha,psf.beta,psf.length,psf.angle])
        shifts = np.array([psf.source_x,psf.source_y])
    elif 'gaussian' in psf_profile:
        params = np.array([psf.stddev,psf.length,psf.angle])
        shifts = np.array([psf.source_x,psf.source_y])
    return params, shifts



def lam_vac2air(lam):
    """
    Convert vacuum wavelength to air wavelength.

    Parameters
    ----------
    lam : numpy ndarray
        Vacuum wavelength to convert.

    Returns
    -------
    air : numpy ndarray
        Air wavelength.
    """
    air = lam / (1.0 + 2.735182e-4 + 131.4182 / lam**2 + 2.76249E8 / lam**4)

    return air

def _has_len(obj):
    """Return True if obj has a ``__len__`` attribute, False otherwise."""
    return hasattr(obj, '__len__')

def _create_model_grid(model,e,Rv=3.1):
    """Apply a single E(B-V) extinction value to a model spectrum and return the median-normalised result."""
    ext = S.ArraySpectrum(model.wave,
                        apply(fitzpatrick99(model.wave.astype('double'),e*Rv,Rv),
                              model.flux),name=model.name + ' ebv=' + str(e))
    ext = S.ArraySpectrum(wave=ext.wave,
                        flux=ext.flux/np.nanmedian(ext.flux),fluxunits='flam',name=ext.name)
    return ext


def _model_grid(model_file,target_lam=None,max_ext=4,num_cores=1):
    """Load a model spectrum and build a vectorised extinction grid.

    Returns a tuple ``(name, flux_grid, extinctions)`` where ``flux_grid`` has
    shape ``(n_extinctions, n_wavelengths)`` and every row is median-normalised.
    The base extinction curve is computed once and scaled, avoiding ``n_ext``
    separate ``fitzpatrick99`` calls.
    """
    Rv = 3.1
    extinctions = np.round(np.arange(0, max_ext, 0.01), 3)
    name = model_file.split('/')[-1].split('.dat')[0]
    model = at.Table.read(model_file, format='ascii')
    if '_a' in name:
        name = name.split('_a')[0]
    model_spec = S.ArraySpectrum(wave=model['wave'].value,
                                 flux=model['flux'].value,fluxunits='flam',name=name)
    if target_lam is not None:
        model_spec = S.ArraySpectrum(wave=target_lam,
                                     flux=downsample_spec(model_spec,target_lam),
                                     fluxunits='flam',name=name)

    wave = model_spec.wave.astype('double')
    flux = model_spec.flux

    # Compute extinction curve once at unit A_V, then scale by E(B-V)*Rv
    f99_base = fitzpatrick99(wave, Rv, Rv)                              # shape (n_lam,)
    log_factors = -0.4 * extinctions[:, np.newaxis] * f99_base[np.newaxis, :]
    flux_grid = flux[np.newaxis, :] * 10**log_factors                  # (n_ext, n_lam)
    medians = np.nanmedian(flux_grid, axis=1, keepdims=True)
    medians[medians == 0] = 1.0
    flux_grid /= medians

    return name, flux_grid, extinctions


def _calc_cor(spec,model_fluxes,num_cores=-1):
    """Compute Pearson correlation coefficients between a spectrum and each row of a model flux array."""
    finite = np.isfinite(spec.flux)
    coeff = np.array([pearsonr(spec.flux[finite],m[finite])[0] for m in model_fluxes])
    coeff[coeff<0] = 0
    coeff[~np.isfinite(coeff)] = 0
    return coeff


def _calc_cor_fast(obs_flux, model_fluxes):
    """Vectorised Pearson correlation between one spectrum and a 2-D model flux array.

    Parameters
    ----------
    obs_flux : numpy ndarray, shape (n_lam,)
        Already finite-masked observed flux.
    model_fluxes : numpy ndarray, shape (n_models, n_lam)
        Model flux rows, same wavelength coverage as obs_flux.

    Returns
    -------
    cors : numpy ndarray, shape (n_models,)
        Correlation coefficients, negative values clipped to 0.
    """
    obs_c = obs_flux - obs_flux.mean()
    model_c = model_fluxes - model_fluxes.mean(axis=1, keepdims=True)
    num = model_c @ obs_c
    denom = np.sqrt((model_c**2).sum(axis=1)) * np.sqrt((obs_c**2).sum())
    cors = np.where(denom > 0, num / denom, 0.0)
    cors[~np.isfinite(cors)] = 0.0
    cors[cors < 0] = 0.0
    return cors


def _refactoring(model):
    """Extract the flux array and E(B-V) value from a named model spectrum object."""
    flux = model.flux
    ext = float(model.name.split('=')[-1])
    return flux, ext


def _parallel_match(spec,model_flux):
    """Find the best-matching model by maximum Pearson correlation and return the correlation and index."""
    cors = _calc_cor(spec,model_flux)
    ind = np.argmax(cors)
    cor = cors[ind]
    return cor, ind

def _match_obs_to_model(obs_spec,model_files,mags,pbs,num_cores=-1):
    """
    Match observed spectra to the best-fitting model from a list of model files.

    Builds a vectorised extinction grid for every model file (one ``fitzpatrick99``
    call per model instead of one per E(B-V) step), assembles a single flux matrix,
    and finds the best match for each spectrum via a vectorised Pearson correlation.

    Parameters
    ----------
    obs_spec : list or pysynphot.spectrum.ArraySpectrum
        One or more observed spectra to match.
    model_files : list
        Paths to the model spectrum files to search.
    mags : numpy ndarray
        Catalogue magnitudes used to normalise the matched models.
    pbs : dict
        Photometric bandpass objects keyed by filter name.
    num_cores : int, optional
        Number of parallel worker processes. The default is -1 (all cores).

    Returns
    -------
    model_spec : numpy ndarray
        Best-fitting normalised model spectra, one per observed spectrum.
    cor : numpy ndarray
        Pearson correlation coefficient for each best-fitting model.
    ebv : numpy ndarray
        Best-fitting E(B-V) extinction value for each model.
    """
    if not _has_len(obs_spec):
        obs_spec = [obs_spec]
    if not _has_len(mags):
        mags = [mags]

    for i in range(len(obs_spec)):
        obs_spec[i] = _smooth_spec(obs_spec[i])

    target_lam = obs_spec[0].wave

    # Build extinction grids in parallel; each returns (name, flux_grid, extinctions)
    grid_results = Parallel(n_jobs=num_cores)(
        delayed(_model_grid)(f, target_lam=target_lam) for f in model_files)

    # Flatten into one large flux matrix and matching metadata arrays
    all_flux = np.concatenate([r[1] for r in grid_results], axis=0)   # (total_n_ext, n_lam)
    all_ebv  = np.concatenate([r[2] for r in grid_results], axis=0)   # (total_n_ext,)
    all_names = [f"{r[0]} ebv={e}" for r in grid_results for e in r[2]]

    model_spec_out = []
    cor_out = []
    ebv_out = []

    for i, spec in enumerate(obs_spec):
        finite = np.isfinite(spec.flux)
        cors = _calc_cor_fast(spec.flux[finite], all_flux[:, finite])
        best = int(np.argmax(cors))
        cor_out.append(float(cors[best]))
        ebv_out.append(float(all_ebv[best]))

        best_name = all_names[best]
        best_model = S.ArraySpectrum(wave=target_lam, flux=all_flux[best],
                                     fluxunits='flam', name=best_name)
        best_model = my_norm(best_model, pbs, mags[i], name=best_name)
        model_spec_out.append(best_model)

    return np.array(model_spec_out), np.array(cor_out), np.array(ebv_out)
    

def calc_redshift(spec):
    """
    Calculate the redshift of an input spectrum by fitting Gaussians to notable absorption lines.

    Lines used:
        Hb
        NaD
        Ha
        CaII triplet (a b c)

    Parameters
    ----------
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum

    Returns
    -------
    shift : float
        Redshift of the spectrum.
    fitted : dict
        Dictionary containing the fit results for each absorption line.
    """
    from astropy.modeling import models,fitting
    from astropy import modeling
    lines = {'Hb':np.array([4861.323]),
         'NaD':np.array([5889.951, 5895.924]),
         'Ha':np.array([6562.797]),
         'CaII_a':np.array([8498.020]),
         'CaII_b':np.array([8542.088]),
         'CaII_c':np.array([8662.138])
            }
    fitted = {}
    for line in lines.keys():
        fits = []
        wave = []
        flux = []
        em = lines[line]
        cont = []
        dip = []
        for i in range(len(em)):
            cont += [np.nanmedian(spec.sample(np.arange(em[i]+20,em[i]+40)))]
            dip += [spec.sample(em[i])/cont[i] - 1]

        mod = []
        if line == 'NaD':
            g_init = (models.Const1D(1) + models.Gaussian1D(amplitude=(dip[0]), mean=em[0], stddev=1)
                      + models.Gaussian1D(amplitude=(dip[1]), mean=em[1], stddev=1))
            mod = g_init
            ind = (spec.wave > em[0]-20) & (spec.wave < em[1]+20)
            wave = spec.wave[ind]
            flux = spec.flux[ind]/cont[0]
        else:
            for i in range(len(em)):
                g_init = (models.Const1D(1) + models.Gaussian1D(amplitude=(dip[i]), mean=em[i], stddev=1))
                mod = g_init
                ind = (spec.wave > em[0]-20) & (spec.wave < em[0]+20)
                wave = spec.wave[ind]
                flux =  spec.flux[ind]/cont[i]


        fit_mod = fitting.LevMarLSQFitter(calc_uncertainties=True)

        finite = np.isfinite(flux)
        if np.nansum(finite) > 10:
            g = fit_mod(mod, wave[finite], flux[finite])
            covariance = fit_mod.fit_info['param_cov']
            if line == 'NaD':
                diff = np.mean(np.array([g.mean_1.value/em[0]-1,g.mean_2.value/em[1]-1]))
                if covariance is not None:
                    error = np.sqrt(np.diag(fit_mod.fit_info['param_cov']))
                    pos_er = abs(np.nanmean(np.array([error[2] / (g.mean_1.value-em[0]),error[5] / (g.mean_2.value-em[1])])))
                    amp_er = abs(np.nanmean(error[[1,4]]) / np.nanmean([g.amplitude_1.value,g.amplitude_2.value]))
                else:
                    pos_er = 10; amp_er = 10

            else:
                diff = g.mean_1 / em[0] - 1
                if covariance is not None:
                    error = np.sqrt(np.diag(fit_mod.fit_info['param_cov']))
                    pos_er = abs(error[2] / (g.mean_1.value-em[0]))
                    amp_er = abs(error[1] / g.amplitude_1.value)
                else:
                    pos_er = 10; amp_er = 10
            m = g(wave)
            cor = pearsonr(m[finite],flux[finite]).correlation

            if (g.amplitude_1.value < 0) & (amp_er < 0.1) & (pos_er < 0.2):
                good = True
            else:
                good = False
        else:
            g = None
            cor = 0
            diff = np.nan
            good = False
            pos_er = np.nan
        fitted[line] = {'fit':g,'wave':wave,'flux':flux,'shift':diff,'cor':cor,'quality':good,'error':abs(pos_er*diff)}

    shift = []
    er = []
    for line in lines.keys():   
        if fitted[line]['quality']:
            shift += [fitted[line]['shift']]
            er += [fitted[line]['error']]
    er = np.array(er)
    shift = np.nansum(shift/er**2)/np.nansum(1/er**2) #np.average(shift,weights=abs(1/er))
    er = np.sqrt(1/np.nansum(1/er**2))
    if np.isnan(shift):
        shift = 0
        er = 0
    
    return shift, er, fitted


def _calc_val(val):
    """Format a numeric velocity value as a string, replacing a leading minus sign with a LaTeX minus."""
    val = str(int(np.round(val,0)))
    if '-' in val:
        val = r'$-$' + val[1:]
    return val

def plot_z_shifts(spec):
    """
    Plot the input spectrum with the notable absorption lines marked and the best fitting model overlaid.

    Parameters
    ----------
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum
    """
    from astropy.constants import c
    light = c.to('km/s').value
    fig_width_pt = 240.0  # Get this from LaTeX using \showthe\columnwidth
    inches_per_pt = 1.0/72.27       # Convert pt to inches
    golden_mean = (np.sqrt(5)-1.0)/2.0   # Aesthetic ratio
    fig_width = fig_width_pt*inches_per_pt  # width in inches
    shift,error,fitted = calc_redshift(spec)
    fig, axs = plt.subplot_mosaic('''
                                   ABC
                                   DEF
                                   ''',
                                  figsize=(1.5*fig_width*2,1*fig_width*1.5))


    axs['A'].set_title(r'H$\beta$')
    axs['A'].plot(fitted['Hb']['wave'],fitted['Hb']['flux'],label='Spectrum')
    mod = fitted['Hb']['fit'](fitted['Hb']['wave'])
    axs['A'].plot(fitted['Hb']['wave'],mod,'--',label='Model')
    axs['A'].legend(loc=4)
    axs['A'].set_ylabel('Normalised flux',fontsize=12)
    val = _calc_val(fitted['Hb']['shift']*light)

    axs['A'].annotate(r'$v=$'+val+r'$\pm$'
                       + str(int(np.round(fitted['Hb']['error']*light,0)))+' km/s',
                      (.02,.04), xycoords='axes fraction',fontsize=14)
    axs['A'].set_ylim(np.min(fitted['Hb']['flux'])*.9,np.max(fitted['Hb']['flux'])+.05)

    axs['B'].set_title(r'H$\alpha$')
    axs['B'].plot(fitted['Ha']['wave'],fitted['Ha']['flux'])
    mod = fitted['Ha']['fit'](fitted['Ha']['wave'])
    axs['B'].plot(fitted['Ha']['wave'],mod,'--')
    val = _calc_val(fitted['Ha']['shift']*light)
    axs['B'].annotate(r'$v=$'+val+r'$\pm$'
                       + str(int(np.round(fitted['Ha']['error']*light,0)))+' km/s',
                      (.02,.04), xycoords='axes fraction',fontsize=14)
    axs['B'].set_ylim(np.min(fitted['Ha']['flux'])*.9,np.max(fitted['Ha']['flux'])+.05)

    axs['C'].set_title(r'Na D')
    axs['C'].plot(fitted['NaD']['wave'],fitted['NaD']['flux'])
    mod = fitted['NaD']['fit'](fitted['NaD']['wave'])
    axs['C'].plot(fitted['NaD']['wave'],mod,'--')
    val = _calc_val(fitted['NaD']['shift']*light)
    axs['C'].annotate(r'$v=$'+val+r'$\pm$'
                       + str(int(np.round(fitted['NaD']['error']*light,0)))+' km/s',
                      (.02,.04), xycoords='axes fraction',fontsize=14)
    axs['C'].set_ylim(np.min(fitted['NaD']['flux'])*.9,np.max(fitted['NaD']['flux'])+.05)

    axs['D'].set_title(r'Ca II triplet $a$')
    axs['D'].plot(fitted['CaII_a']['wave'],fitted['CaII_a']['flux'])
    mod = fitted['CaII_a']['fit'](fitted['CaII_a']['wave'])
    axs['D'].plot(fitted['CaII_a']['wave'],mod,'--')
    axs['D'].set_xlabel(r'Wavelength ($\rm \AA$)',fontsize=12)
    axs['D'].set_ylabel('Normalised flux',fontsize=12)
    val = _calc_val(fitted['CaII_a']['shift']*light)
    axs['D'].annotate(r'$v=$'+val+r'$\pm$'
                       + str(int(np.round(fitted['CaII_a']['error']*light,0)))+' km/s',
                      (.02,.04), xycoords='axes fraction',fontsize=14)
    axs['D'].set_ylim(np.min(fitted['CaII_a']['flux'])*.9,np.max(fitted['CaII_a']['flux'])+.05)

    axs['E'].set_title(r'Ca II triplet $b$')
    axs['E'].plot(fitted['CaII_b']['wave'],fitted['CaII_b']['flux'])
    mod = fitted['CaII_b']['fit'](fitted['CaII_b']['wave'])
    axs['E'].plot(fitted['CaII_b']['wave'],mod,'--')
    axs['E'].set_xlabel(r'Wavelength ($\rm \AA$)',fontsize=12)
    val = _calc_val(fitted['CaII_b']['shift']*light)
    axs['E'].annotate(r'$v=$'+val+r'$\pm$'
                       + str(int(np.round(fitted['CaII_b']['error']*light,0)))+' km/s',
                      (.02,.04), xycoords='axes fraction',fontsize=14)
    axs['E'].set_ylim(np.min(fitted['CaII_b']['flux'])*.9,np.max(fitted['CaII_b']['flux'])+.05)

    axs['F'].set_title(r'Ca II triplet $c$')
    axs['F'].plot(fitted['CaII_c']['wave'],fitted['CaII_c']['flux'])
    mod = fitted['CaII_c']['fit'](fitted['CaII_c']['wave'])
    axs['F'].plot(fitted['CaII_c']['wave'],mod,'--')
    axs['F'].set_xlabel(r'Wavelength ($\rm \AA$)',fontsize=12)
    val = _calc_val(fitted['CaII_c']['shift']*light)
    axs['F'].annotate(r'$v=$'+val+r'$\pm$'
                       + str(int(np.round(fitted['CaII_c']['error']*light,0)))+' km/s',
                      (.02,.04), xycoords='axes fraction',fontsize=14)
    axs['F'].set_ylim(np.min(fitted['CaII_c']['flux'])*.9,np.max(fitted['CaII_c']['flux'])+.05)

    plt.tight_layout()


from astropy.stats import SigmaClip
from photutils.background import Background2D, MedianBackground


def __bkg_calc(data,box_size,filter_size,sigma_clip,bkg_estimator,mask=None):
    """Compute a 2-D background map for a single image frame using photutils Background2D."""
    if mask is None:
        bkg = Background2D(data, (box_size,box_size), filter_size=(filter_size,filter_size),
                           sigma_clip=sigma_clip, bkg_estimator=bkg_estimator,fill_value=0.0)
    else:
        bkg = Background2D(data, (box_size,box_size), filter_size=(filter_size,filter_size),
                           sigma_clip=sigma_clip, bkg_estimator=bkg_estimator,coverage_mask=mask,fill_value=0.0)
    background = bkg.background
    return background

def _calc_bkg(data,mask=None,box_size=6,filter_size=7,num_cores=-1):
    """Estimate the sky background for a 2-D image or each slice of a 3-D cube using sigma-clipped median boxes."""
    sigma_clip = SigmaClip(sigma=3.0)
    bkg_estimator = MedianBackground()
    background = np.zeros_like(data)
    if np.isfinite(data).any():
        if len(data.shape) < 3:
            background = __bkg_calc(data,box_size,filter_size,sigma_clip,bkg_estimator,mask)
        else:
            b = Parallel(n_jobs=num_cores,verbose=0)(delayed(__bkg_calc)(d,box_size,filter_size,sigma_clip,bkg_estimator,mask) for d in data)
            background = np.array(b)
    return background


def bin_spec(spec,bin_factor=100):
    """
    Bin a spectrum by summing flux values into wider wavelength bins.

    Parameters
    ----------
    spec : pysynphot.spectrum.ArraySpectrum
        Input spectrum to bin.
    bin_factor : int, optional
        Number of original wavelength steps to combine into each output bin.
        A value of 1 returns the spectrum unchanged. The default is 100.

    Returns
    -------
    s : numpy ndarray
        Array of shape (2, n_bins-1) where row 0 is the binned wavelength grid
        and row 1 is the summed flux in each bin.
    """
    wave = spec.wave
    flux = spec.flux
    if bin_factor > 1:
        l = int((wave[1] - wave[0]) * bin_factor)
        w = np.arange(wave[0],wave[-1],l)
        f = np.zeros_like(w)
        for i in range(len(w)-1):
            if i == len(w) - 1:
                ind = (wave >= w[i]) & (wave < l[-1])
            else:
                ind = (wave >= w[i]) & (wave < w[i+1])
            f[i] = np.nansum(flux[ind])
    else:
        w = wave
        f = flux
    s = np.array([w[:-1],f[:-1]])
    
    return s
        
# Functions for PS1

def isolate_stars(cat,only_stars=False,Qf_lim=0.85,psfkron_diff=0.05):
    qf_ind = ((cat.gQfPerfect.values > Qf_lim) & (cat.rQfPerfect.values > Qf_lim) & 
              (cat.iQfPerfect.values > Qf_lim) & (cat.zQfPerfect.values > Qf_lim))
    kron_ind = (cat.rMeanPSFMag.values - cat.rMeanKronMag.values) < psfkron_diff
    ind = qf_ind & kron_ind
    if only_stars:
        cat = cat.iloc[ind]
        cat.loc[:,'star'] = 1
    else:
        cat.loc[:,'star'] = 0
        cat.loc[ind,'star'] = 1
    return cat 

def cut_bad_detections(cat):
    ind = (cat.rMeanPSFMag.values > 0) & (cat.iMeanPSFMag.values > 0) & (cat.zMeanPSFMag.values > 0)
    return cat.iloc[ind]

def query_ps1(ra,dec,radius=5/60,only_stars=False,ref_filt='r',maglim=25,catversion='dr2'):
    '''
    radius is in degrees !!
    '''
    if (catversion.lower() != 'dr2') & (catversion.lower() != 'dr1'):
        m = 'Version must be dr2, or dr1'
        raise ValueError(m)
    coords = f'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/{catversion.lower()}/mean?ra={ra}&dec={dec}&radius={radius}'
    conditions = f'&nDetections.gte=5&{ref_filt}MeanPSFMag.gte=0&{ref_filt}MeanPSFMag.lte={maglim}&pagesize=-1&format=csv'
    html = coords + conditions
    try:
        cat = pd.read_csv(html)
        cat['ra'] = cat['raMean']
        cat['dec'] = cat['decMean']
        cat['r'] = cat['rMeanPSFMag']
        cat['i'] = cat['iMeanPSFMag']
        cat['g'] = cat['gMeanPSFMag']
        cat['z'] = cat['zMeanPSFMag']
        cat['y'] = cat['yMeanPSFMag']
    except pd.errors.EmptyDataError:
        print('No detections')
        cat = []
    cat = isolate_stars(cat,only_stars=only_stars)
    cat = cut_bad_detections(cat)
    cat = cat.sort_values(ref_filt)

    return cat 


#(ble) Adding backgroud stats functions

def _seed_to_mask(seed, lowerBound:float=0.0001):
    """turns a seed with a single PSF trail into a boolean mask
    
    Parameters
    ----------

        seed: 2D ndarray
             starkiller.scene.satellite_seeds[i] or starkiller.scene.seeds[i]
             These arrays will be scalled correctly

        lowerBound: float
            The lowest value in the seed that will be True in the mask. Should be set with a percentile cut, but due to the size, these are often smaller than floating point precision. So a small float is probably good enough. Default is 0.0001
             
    Returns
    -------

        mask: 2D ndarray
            a boolean mask the same shape as seed, where True indicates parts of the image plane where the seed was bright, and False the rest of the array
    """
    return np.where(seed>lowerBound, True, False)

def _frame_stats(image, mask, slope:float, shift:int=10, returnOffsetMasks:bool=False):
    """
    Calculates the stats (mean, med and std) from a given image, a mask, and a plus and minus shifts to the mask

    Parameters
    ----------

        image: 2D ndarray
            The frame to compute the statistics on
        
        mask: 2D ndarray
            The mask of the satellite trail or other feature that has been subtracted out, same shape as image
        
        slope: float 
            The m value for a y=mx+c of the mask line.
            If this is  <= 1 in magnitude, a vertical shift will be applied, else a horizontal shift is made, to stop overlap in the masks.

        shift: int, optional
            The number of pixels up(down) or left(right) that that plus(minus) mask moves. Default is 10, should be larger than the width of the mask being used, but not so large that the background is dissimilar to the environment of interest. 

        returnOffsetMasks: bool, optional
            If True, the plus and minus masks are also returned 
            
    Returns
    -------
        means, medians, stds: lists
            format is [image, streak, plus mask, minus mask] for each list

        optionally if returnOffsetMasks==True:
            means, medians, stds, plusMask, minusMask
        is returned, where plusMask and minusMask are 2D ndarray masks shaped like image and mask with the True values are shifted based on slope and shift.
        
    """

    from scipy.ndimage import shift as spyshift
    #shifts array with scipy based on slope of line
    if abs(slope)<=1:
        # print("angle < 45 deg")
        plusMask = spyshift(mask,(shift,0))
        minusMask = spyshift(mask,(-shift,0))
    else:
        plusMask = spyshift(mask,(0,shift))
        minusMask = spyshift(mask,(0,-shift))


    #calc stats for image
    mean_im, med_im, std_im = sigma_clipped_stats(image)
    mean_srk, med_srk, std_srk = sigma_clipped_stats(np.where(mask,image,np.nan))
    mean_plus, med_plus, std_plus = sigma_clipped_stats(np.where(plusMask,image,np.nan))
    mean_minus, med_minus, std_minus = sigma_clipped_stats(np.where(minusMask,image,np.nan))

    #sorts into meaningful list for return
    means = [mean_im, mean_srk, mean_plus, mean_minus]
    medians = [med_im, med_srk, med_plus, med_minus]
    stds = [std_im, std_srk, std_plus, std_minus]

    if not returnOffsetMasks:
        return means, medians, stds
    else:
        return means, medians, stds, plusMask, minusMask #returns these masks to help not reruning them for plotting

def _make_unscaled_image(cube):
    """simple median of the datacube, no cuts made"""
    return np.nanmedian(cube, axis = 0)


def _make_diff_im(diffCube, cube): #currently unused, but could be helpful for black and white comparison
    """
    Sets quicklook like bounds from the origonal image and applies them to the difference image. 

    Parameters
    ----------

        cube: starkiller.cube
            The 3D datacube from the MUSE .fits file
        
        diffCube: starkiller.diff
            The #D datacube made by starkiller after the stars or satellite streaks have been removed
             
    Returns
    -------
        diffImage: 2D ndarray
            The median stack image from the diffCube, with the bounds from the cube image applied
    """
    image = _make_unscaled_image(cube)

    #*Sets `quicklook-like` bounds, and applies them to the image
    vmin = np.nanpercentile(image, 1).round(2) 
    vmax = np.nanpercentile(image, 98).round(2)
    
    diffImage = _make_unscaled_image(diffCube)
    
    diffImage[image>=vmax] = vmax
    diffImage[image<=vmin] = vmin

    diffImage = diffImage-vmin #*should make lowest Val 0
    diffImage = 255*(diffImage/(vmax-vmin)) #*should make the range (0,255), like an 8-bit image
    diffImage = np.where(np.isfinite(diffImage), diffImage, 0) #*turns any nans into 0s, to keep image finite everywhere

    return diffImage

def image_level_stats(cube, diffCube, seed, slope, shift:int=10, plotting:bool=False, savePath:str|None=None, verbose:bool=False):
    """
    Compares the stats of where the streak was and where has been subtracted out, as well as shifted masks, from images made from the cube and diffCube. This is done to compare to what the profile and stats should be where subtracted, and shows if the subtraction is a good one.

    Parameters
    ----------

        cube: starkiller.cube
            The 3D datacube from the MUSE .fits file
        
        diffCube: starkiller.diff
            The 3D datacube made by starkiller after the stars or satellite streaks have been removed.
             
        seed: 2D ndarray
             starkiller.scene.satellite_seeds[i] or starkiller.scene.seeds[i] should be used.
             These arrays will be scalled correctly.

        slope: float 
            The m value for a y=mx+c of the mask line.
            If this is  <= 1 in magnitude, a vertical shift will be applied, else a horizontal shift is made, to stop overlap in the masks.

        shift: int, optional
            The number of pixels up(down) or left(right) that that plus(minus) mask moves. Default is 10, should be larger than the width of the mask being used, but not so large that the background is dissimilar to the environment of interest.  

        plotting: bool, optional
            If True, the plot are made. Default is False.

        savePath: str|None, optional
            If not None, the plot is saved to f'{savePath}mask_brightness_with_pos.png', so trailing / is needed in the string. Default is None.

        verbose: bool, optional
            if True, prints results in a ?nice? format. Default is False.
            
    Returns
    -------

        means, meds, stds, diffMeans, diffMeds, diffStds: lists
            format is [image, streak, plus mask, minus mask] for each list

    """
    #makes images, don't want starkiller.image or starkiller.satellite.image as they are scaled differently.
    satIm = _make_unscaled_image(cube)
    diffIm = _make_unscaled_image(diffCube)

    
    
    #turns seed into mask, lower bound was not low enough sometimes. 
    count = 0 
    while count <= 6: #if 1e-10 doesn't work, something else is wrong
        
        lb = 10**(-( 4 + count)) #  dynamic mask range
        satMask = _seed_to_mask(seed, lowerBound=lb)

        if np.sum(satMask) == 0: #all are False. 
            count +=1
        else:
            count = 10



    means, meds, stds, plusMask, minusMask = _frame_stats(satIm, satMask, slope, shift, returnOffsetMasks=True) #runs on image

    #upacks lists
    mean_im, mean_srk, mean_plus, mean_minus = means
    med_im, med_srk, med_plus, med_minus = meds
    std_im, std_srk, std_plus, std_minus = stds

    diffMeans, diffMeds, diffStds = _frame_stats(diffIm, satMask, slope, shift) #runs of diff image

    #unpack diff lists 
    mean_diff_im, mean_sub, mean_diff_plus, mean_diff_minus = diffMeans
    med_diff_im, med_sub, med_diff_plus, med_diff_minus = diffMeds
    std_diff_im, std_sub, std_diff_plus, std_diff_minus = diffStds

    if verbose:
        print(f"MEANs:\n Im = {mean_im}, Diff Im = {mean_diff_im} \n Streak = {mean_srk}, Subtracted Streak = {mean_sub} \n Im Plus ={mean_plus}, Diff Plus = {mean_diff_plus} \n Im Minus = {mean_minus}, Diff Minus = {mean_diff_minus}")

        print(f"MEDs:\n Im = {med_im}, Diff Im = {med_diff_im} \n Streak = {med_srk}, Subtracted Streak = {med_sub} \n Im Plus ={med_plus}, Diff Plus = {med_diff_plus} \n Im Minus = {med_minus}, Diff Minus = {med_diff_minus}")

        print(f"STDs:\n Im = {std_im}, Diff Im = {std_diff_im} \n Streak = {std_srk}, Subtracted Streak = {std_sub} \n Im Plus ={std_plus}, Diff Plus = {std_diff_plus} \n Im Minus = {std_minus}, Diff Minus = {std_diff_minus}")

    if plotting:
        sat_bright = np.nansum(np.where(satMask,satIm,np.nan),axis=0) #* sums  the y-axis values for each x-axis position. Brightness doesn't have meaningful units as it is summing median values from the cubes
        plus_bright = np.nansum(np.where(plusMask,satIm,np.nan),axis=0)
        minus_bright = np.nansum(np.where(minusMask,diffIm,np.nan),axis=0)
        sub_bright = np.nansum(np.where(satMask,diffIm,np.nan),axis=0)

        xs = np.arange(sat_bright.shape[0])

     

        fig, ax = plt.subplots()

        ax.plot(xs, sat_bright, label = "Sat")
        ax.plot(xs, plus_bright , label = "+")
        ax.plot(xs, minus_bright, label = "-", c="C5")
        ax.plot(xs, sub_bright, label = "Sub")

        maskSum = np.nansum(satMask, axis=0)

        maskAt = np.nonzero(maskSum)
        if len(maskAt) < len(xs)-20:
            minx = maskAt[0][0]-10
            maxx = maskAt[0][-1]+10 
        else:
            minx=0
            maxx=len(xs)

        ax.set(xlabel="Position", ylabel="Brightness",xlim=(minx,maxx), ylim=(np.nanmin(sub_bright), np.nanmax(sat_bright)+100))
        ax.legend()

        if savePath is not None:
            fig.savefig(f"{savePath}mask_brightness_with_pos.png")

    return means, meds, stds, diffMeans, diffMeds, diffStds 


def wavelength_stats(cube, diffCube, lams, seed, slope, shift:int=10, plotting:bool=False,savePath:str|None=None, plotxLim:tuple[float,float]|None=None, plotIm:bool=False, plotPlus:bool=False, plotMinus:bool=False):
    """
    Compares the stats of where the streak was and where has been subtracted out, as well as shifted masks, for each wavelenght slice in both the cube and the diffCube. This is done to see if there is a large 

    Parameters
    ----------

            cube: starkiller.cube
                The 3D datacube from the MUSE .fits file
            
            diffCube: starkiller.diff
                The 3D datacube made by starkiller after the stars or satellite streaks have been removed

            lams: starkiller.lam
                The wavelengths present in the cube    
            
            seed: 2D ndarray
                starkiller.scene.satellite_seeds[i] or starkiller.scene.seeds[i]
                These arrays will be scalled correctly

            slope: float 
                The m value for a y=mx+c of the mask line.
                If this is  <= 1 in magnitude, a vertical shift will be applied, else a horizontal shift is made, to stop overlap in the masks.

            shift: int, optional
                The number of pixels up(down) or left(right) that that plus(minus) mask moves. Default is 10, should be larger than the width of the mask being used, but not so large that the background is dissimilar to the environment of interest.  

            plotting: bool, optional
                If True, the plot are made. Default False

            savePath: str|None, optional
                If not None, the plot is saved to f'{savePath}wavelength_stats.png', so trailing / is needed in the string. Default is None
                
            plotxLim: length 2 tuple of floats | None
                The wavelength values in Angstroms to cut the x-axis to. Usefull for zooming in to see the differences. If None, plt decides based on the range of lams. Default is None.

            NOTE I recomend only one of the following be True. The plots get messy with too many things on them   
            
            plotIm: bool
                Plots the stats for the entire image plane for each wavelenght. The cube and diff versions should be approximately the same, if the subtraction is good. Default is False
            
            plotPlus: bool
                Plots the stats for the plus shifted streak for each wavelenght. The cube and diff versions should be the same, if the subtraction is good. Default is False
            
            plotMinus: bool
                Plots the stats for the minus shifted streak for each wavelenght. The cube and diff versions should be the same, if the subtraction is good. Default is False
    """
    #makes mask
    satMask = _seed_to_mask(seed)

    #* initialiases lists needed for each stat for each block

    #*Cube

    #full cube
    waveMeans=[]
    waveMeds=[]
    waveStds = []

    #streak
    streakWaveMeans = []
    streakWaveMeds = []
    streakWaveStds = []

    #plus shifted mask
    plusWaveMeans= []
    plusWaveMeds= []
    plusWaveStds= []

    #minus shifted mask
    minusWaveMeans= []
    minusWaveMeds = []
    minusWaveStds = []

    #*Diff Cube

    #full cube
    diffWaveMeans=[]
    diffWaveMeds=[]
    diffWaveStds = []

    #position of streak, but after the subtraction
    diffSubWaveMeans = []
    diffSubWaveMeds = []
    diffSubWaveStds = []

    #plus shifted streak
    diffPlusWaveMeans= []
    diffPlusWaveMeds= []
    diffPlusWaveStds= []

    #minus shifted streak
    diffMinusWaveMeans= []
    diffMinusWaveMeds = []
    diffMinusWaveStds = []

    if plotxLim is not None:
        minArg =np.nanargmin(np.abs(lams-plotxLim[0]))
        maxArg = np.nanargmin(np.abs(lams-plotxLim[1]))
        lams = lams[minArg:maxArg]
    else:
        minArg=0


    for i in range(len(lams)):
        frame = cube[i+minArg,...]
        diffFrame = diffCube[i+minArg,...]

        #computes the stats
        means, meds, stds = _frame_stats(frame, satMask, slope, shift)
        diffMeans, diffMeds, diffStds = _frame_stats(diffFrame, satMask, slope, shift)

        #appends to correct list
        waveMeans.append(means[0])
        streakWaveMeans.append(means[1])
        plusWaveMeans.append(means[2])
        minusWaveMeans.append(means[3])

        waveMeds.append(meds[0])
        streakWaveMeds.append(meds[1])
        plusWaveMeds.append(meds[2])
        minusWaveMeds.append(meds[3])

        waveStds.append(stds[0])
        streakWaveStds.append(stds[1])
        plusWaveStds.append(stds[2])
        minusWaveStds.append(stds[3])

        diffWaveMeans.append(diffMeans[0])
        diffSubWaveMeans.append(diffMeans[1])
        diffPlusWaveMeans.append(diffMeans[2])
        diffMinusWaveMeans.append(diffMeans[3])

        diffWaveMeds.append(diffMeds[0])
        diffSubWaveMeds.append(diffMeds[1])
        diffPlusWaveMeds.append(diffMeds[2])
        diffMinusWaveMeds.append(diffMeds[3])
            
        diffWaveStds.append(diffStds[0])
        diffSubWaveStds.append(diffStds[1])
        diffPlusWaveStds.append(diffStds[2])
        diffMinusWaveStds.append(diffStds[3])


    if plotting:
        fig, ax = plt.subplots(3,1, sharex=True, figsize = (10,18))

        #*Comparison between streak and subtraction is always done
        ax[0].plot(lams, streakWaveMeans, label="Streak", zorder=10)
        ax[0].plot(lams, diffSubWaveMeans, ls="--", label="Subtracked Streak", zorder=11)

        ax[1].plot(lams, streakWaveMeds, zorder=10)
        ax[1].plot(lams, diffSubWaveMeds, ls="--", zorder=11)

        ax[2].plot(lams, streakWaveStds, zorder=10)
        ax[2].plot(lams, diffSubWaveStds, ls="--", zorder=11)

        meanLim = np.nanmax([np.abs(np.abs(np.nanmean(streakWaveMeans)) +np.abs(3*np.nanstd(streakWaveMeans))),np.abs(np.abs(np.nanmean(diffSubWaveMeans)) +np.abs(3*np.nanstd(diffSubWaveMeans)))])
        medLim = np.nanmax([np.abs(np.abs(np.nanmedian(streakWaveMeds)) +np.abs(3*np.nanstd(streakWaveMeds))),np.abs(np.abs(np.nanmedian(diffSubWaveMeds)) +np.abs(3*np.nanstd(diffSubWaveMeds)))])
        stdLim = np.nanmax([np.abs(np.abs(np.nanmean(streakWaveStds)) +np.abs(3*np.nanstd(streakWaveStds))),np.abs(np.abs(np.nanmean(diffSubWaveStds)) +np.abs(3*np.nanstd(diffSubWaveStds)))])

        if ~np.isfinite(meanLim): #! Somehow they can still be nan or inf. IDK how but I need to stop it from erroring
            meanLim=10
            medLim = 10
            stdLim = 10

        ax[0].set(ylim = (-meanLim,meanLim),xlim=plotxLim, ylabel = "Means")
        ax[1].set(ylim = (-medLim, medLim), ylabel = "Medians")
        ax[2].set(ylim = (0,stdLim), ylabel = "Stds", xlabel=f"Wavelength ($\AA$)")

        #* Each other set is optional
        if plotIm:
            ax[0].plot(lams, waveMeans, label="Image")
            ax[0].plot(lams, diffWaveMeans, ls="--", label="Difference Image")
            ax[1].plot(lams, waveMeds)
            ax[1].plot(lams, diffWaveMeds, ls="--")
            ax[2].plot(lams, waveStds)
            ax[2].plot(lams, diffWaveStds, ls="--")

        if plotPlus:
            ax[0].plot(lams, plusWaveMeans, label="+, Image")
            ax[0].plot(lams, diffPlusWaveMeans, ls="--", label="+, Difference Image")
            ax[1].plot(lams, plusWaveMeds)
            ax[1].plot(lams, diffPlusWaveMeds, ls="--")
            ax[2].plot(lams, plusWaveStds)
            ax[2].plot(lams, diffPlusWaveStds, ls="--")
                
        if plotMinus:
            ax[0].plot(lams, minusWaveMeans, label="-, Image", c="C5")
            ax[0].plot(lams, diffMinusWaveMeans, ls="--", label="-, Difference Image", c="C6")
            ax[1].plot(lams, minusWaveMeds, c="C5")
            ax[1].plot(lams, diffMinusWaveMeds, ls="--", c="C6")
            ax[2].plot(lams, minusWaveStds, c="C5")
            ax[2].plot(lams, diffMinusWaveStds, ls="--", c="C6")
        
        ax[0].legend()

        if savePath is not None:
            fig.savefig(f'{savePath}wavelength_stats.png')

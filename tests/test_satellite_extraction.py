"""Verification tests for satellite streak geometry, flux normalization, Moffat/data profiles, and chromatic scene subtraction."""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from starkiller import starkiller
from starkiller.cube_simulator import cube_simulator
from starkiller.satellite_finder import sat_killer
from starkiller.streak_detect import clip_line_to_field, streak_length
from starkiller.trail_psf import create_psf


def _rotated_fov_mask(ny, nx, side, angle_deg):
    yy, xx = np.indices((ny, nx))
    x0 = (nx - 1)/2.0
    y0 = (ny - 1)/2.0
    ar = np.radians(angle_deg)
    u = (xx - x0)*np.cos(ar) + (yy - y0)*np.sin(ar)
    v = -(xx - x0)*np.sin(ar) + (yy - y0)*np.cos(ar)
    return (np.abs(u) <= side/2.0) & (np.abs(v) <= side/2.0)


def _inject_gaussian_streak(shape_3d, angle_deg, rho_px, sigmas, linear_flux, valid_mask=None, seed=0):
    nl, ny, nx = shape_3d
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((ny, nx), dtype=float)
    x0 = (nx - 1)/2.0
    y0 = (ny - 1)/2.0
    ar = np.radians(angle_deg)
    v = -(xx - x0)*np.sin(ar) + (yy - y0)*np.cos(ar) - rho_px
    cube = np.empty(shape_3d, dtype=float)
    for k in range(nl):
        sig = np.sqrt(sigmas[k]**2 + 1.0/12.0)
        prof = np.exp(-0.5*(v/sig)**2)/(np.sqrt(2.0*np.pi)*sig)
        im = linear_flux[k]*prof + 5.0 + rng.normal(0.0, 0.08, (ny, nx))
        if valid_mask is not None:
            im = np.where(valid_mask, im, np.nan)
        cube[k] = im
    return cube


def test_rotated_fov_linear_flux_density_unbiased():
    """Flux divided by model_length_px recovers true per-pixel flux density on a rotated FoV with NaN corners."""
    ny = nx = 220
    nl = 12
    valid = _rotated_fov_mask(ny, nx, side=140, angle_deg=30.0)
    true_linear_flux = np.linspace(40.0, 80.0, nl)
    sigmas = np.full(nl, 2.0)
    cube = _inject_gaussian_streak((nl, ny, nx), angle_deg=15.0, rho_px=10.0,
                                   sigmas=sigmas, linear_flux=true_linear_flux, valid_mask=valid, seed=10)
    lam = np.linspace(4800.0, 9300.0, nl)
    star_psf = create_psf(21, 21, 0, 1, stddev=2.0)
    star_psf.generate_line_psf()
    sat = sat_killer(cube.copy(), star_psf, wavelength=lam, num_cores=1,
                     fit_profile=True, scint_psf=False, chromatic_psf=False, time_series=False)
    assert sat.sat_num == 1
    frame_len = sat.satcat['frame_length_px'].iloc[0]
    valid_len = sat.satcat['valid_length_px'].iloc[0]
    model_len = sat.satcat['model_length_px'].iloc[0]
    assert frame_len / valid_len > 1.5  # rotated box chord is much longer than valid FoV chord
    recovered_linear = sat.sat_fluxes[0] / model_len
    assert np.allclose(recovered_linear, true_linear_flux, rtol=0.015)
    assert np.all(np.isfinite(sat.sat_flux_errs[0])) and np.all(sat.sat_flux_errs[0] > 0)


@pytest.mark.parametrize('angle_deg', [88.5, 89.5, 90.0, -89.2])
def test_steep_and_vertical_streaks_recovered(angle_deg):
    """Near-vertical and exact 90-degree streaks clip and extract without singular y=mx+c failures."""
    ny, nx = 160, 150
    nl = 8
    clip = clip_line_to_field((ny, nx), angle=angle_deg, rho=12.0)
    assert clip['in_frame']
    assert abs(clip['frame_length'] - ny/abs(np.sin(np.radians(angle_deg)))) < 2.0
    valid = np.ones((ny, nx), dtype=bool)
    on_len, fr_len = streak_length(valid, angle=angle_deg, rho=12.0)
    assert abs(on_len - fr_len) < 1.0

    true_linear = np.full(nl, 50.0)
    cube = _inject_gaussian_streak((nl, ny, nx), angle_deg=angle_deg, rho_px=12.0,
                                   sigmas=np.full(nl, 1.9), linear_flux=true_linear, seed=22)
    star_psf = create_psf(21, 21, 0, 1, stddev=2.0)
    star_psf.generate_line_psf()
    sat = sat_killer(cube, star_psf, num_cores=1, fit_profile=True,
                     scint_psf=False, chromatic_psf=False, time_series=False)
    assert sat.sat_num == 1
    rec = sat.sat_fluxes[0] / sat.satcat['model_length_px'].iloc[0]
    assert np.allclose(rec, true_linear, rtol=0.03)


@pytest.mark.parametrize('prof', ['gaussian data', 'moffat', 'moffat data'])
def test_opt_streak_params_handles_moffat_and_data_suffix_without_mutating_nans(prof):
    """opt_streak_params supports 'moffat' and ' data' suffixes and preserves NaNs in unaltered_image."""
    ny = nx = 160
    valid = _rotated_fov_mask(ny, nx, side=110, angle_deg=25.0)
    cube = _inject_gaussian_streak((6, ny, nx), angle_deg=20.0, rho_px=-8.0,
                                   sigmas=np.full(6, 2.0), linear_flux=np.full(6, 60.0),
                                   valid_mask=valid, seed=31)
    star_psf = create_psf(21, 21, 0, 1, stddev=2.0, alpha=2.5, beta=2.8,
                          psf_profile=('moffat' if 'moffat' in prof else 'gaussian'))
    star_psf.psf_profile = prof
    star_psf.generate_line_psf()
    sat = sat_killer(cube, star_psf, num_cores=1, fit_profile=False,
                     scint_psf=False, chromatic_psf=False, time_series=False)
    assert sat.sat_num == 1
    assert np.isnan(sat.unaltered_image[~valid]).all()
    if 'moffat' in prof:
        assert 'moffat' in sat.sat_psfs[0].psf_profile


def test_chromatic_scene_subtraction_and_2d_all_psfs():
    """Chromatic streak scene subtraction removes blue-to-red wing residuals and keeps all_psfs 2D."""
    ny = nx = 150
    nl = 20
    lam = np.linspace(4800.0, 9300.0, nl)
    sigmas = 2.4*(lam/lam.mean())**(-0.25)
    true_linear = np.full(nl, 80.0)
    cube = _inject_gaussian_streak((nl, ny, nx), angle_deg=22.0, rho_px=5.0,
                                   sigmas=sigmas, linear_flux=true_linear, seed=44)
    star_psf = create_psf(21, 21, 0, 1, stddev=2.0)
    star_psf.generate_line_psf()

    sat_chrom = sat_killer(cube.copy(), star_psf, wavelength=lam, num_cores=1,
                           fit_profile=True, scint_psf=False, chromatic_psf=True, time_series=False)
    assert sat_chrom.sat_num == 1
    assert sat_chrom.sat_width_trends[0] is not None

    cat = pd.DataFrame({'x': [30.0], 'y': [30.0], 'Gmag': [18.0]})
    sim = cube_simulator(cube, psf=star_psf, catalog=cat, satellite=sat_chrom)
    assert sim.all_psfs.shape == (ny, nx)
    sim.make_scene(np.zeros((1, nl)), kill_stars=True)
    diff_chrom = cube - sim.sim

    # Compare against subtracting a single fixed-width white-light PSF
    white_model = sat_chrom._streak_model(0)
    diff_fixed = cube - white_model[None]*sat_chrom.sat_fluxes[0][:, None, None]

    # Blue and red edge slices should have markedly smaller streak-band residuals with chromatic subtraction
    band = sat_chrom.mask[0] > 0
    rms_chrom = np.std([np.std(diff_chrom[k, band] - np.median(diff_chrom[k])) for k in (0, 1, -2, -1)])
    rms_fixed = np.mean([np.std(diff_fixed[k, band] - np.median(diff_fixed[k])) for k in (0, 1, -2, -1)])
    rms_chrom_mean = np.mean([np.std(diff_chrom[k, band] - np.median(diff_chrom[k])) for k in (0, 1, -2, -1)])
    assert rms_chrom_mean < 0.45 * rms_fixed


def test_end_to_end_starkiller_satellite_fits_output(tmp_path, monkeypatch):
    """starkiller(..., satellite=True, kill_stars=False) saves _diff.fits with 2D MASK and zero CWD pollution."""
    cwd_dir = tmp_path / 'cwd_clean'
    out_dir = tmp_path / 'out'
    cwd_dir.mkdir()
    out_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    nl, ny, nx = 16, 120, 120
    lam = np.linspace(4800.0, 9300.0, nl)
    valid = _rotated_fov_mask(ny, nx, side=90, angle_deg=35.0)
    cube = _inject_gaussian_streak((nl, ny, nx), angle_deg=-25.0, rho_px=6.0,
                                   sigmas=np.full(nl, 1.8), linear_flux=np.full(nl, 60.0),
                                   valid_mask=valid, seed=55)

    p_hdu = fits.PrimaryHDU()
    p_hdu.header['INSTRUME'] = 'MUSE'
    p_hdu.header['ESO INS DROT POSANG'] = 35.0

    pa = np.radians(35.0)
    sc = 0.2 / 3600.0
    d_hdu = fits.ImageHDU(data=cube.astype(np.float32), name='DATA')
    d_hdu.header['CTYPE1'] = 'RA---TAN'
    d_hdu.header['CTYPE2'] = 'DEC--TAN'
    d_hdu.header['CTYPE3'] = 'AWAV'
    d_hdu.header['CUNIT1'] = 'deg'
    d_hdu.header['CUNIT2'] = 'deg'
    d_hdu.header['CUNIT3'] = 'Angstrom'
    d_hdu.header['CRPIX1'] = nx / 2.0
    d_hdu.header['CRPIX2'] = ny / 2.0
    d_hdu.header['CRPIX3'] = 1.0
    d_hdu.header['CRVAL1'] = 150.0
    d_hdu.header['CRVAL2'] = -30.0
    d_hdu.header['CRVAL3'] = float(lam[0])
    d_hdu.header['CD1_1'] = -sc * np.cos(pa)
    d_hdu.header['CD1_2'] = -sc * np.sin(pa)
    d_hdu.header['CD2_1'] = -sc * np.sin(pa)
    d_hdu.header['CD2_2'] = sc * np.cos(pa)
    d_hdu.header['CD3_3'] = float(lam[1] - lam[0])

    s_hdu = fits.ImageHDU(data=np.ones_like(cube, dtype=np.float32), name='STAT')
    cube_path = tmp_path / 'mock_muse.fits'
    fits.HDUList([p_hdu, d_hdu, s_hdu]).writeto(cube_path)

    ifu = starkiller(str(cube_path), trail=False, satellite=True, kill_stars=False,
                     savepath=str(out_dir), plot=False, verbose=False)
    plt.close('all')

    assert list(cwd_dir.iterdir()) == []
    diff_path = out_dir / 'mock_muse_diff.fits'
    assert diff_path.exists()
    with fits.open(diff_path) as hdul:
        assert hdul[1].data.shape == (nl, ny, nx)
        assert hdul[3].data.shape == (ny, nx)
    assert ifu.satellite.sat_num == 1


def test_chromatic_psf_flux_cube_with_variable_block_nan_coverage():
    """psf_flux_cube handles block_labels when a marginal block crosses min_block_pixels across slices."""
    nl, ny, nx = 10, 41, 41
    psf = create_psf(nx, ny, angle=10.0, length=35.0, stddev=1.8, psf_profile='gaussian')
    psf.generate_line_psf()
    cube = np.repeat(psf.longpsf[None, :, :], nl, axis=0)*100.0 + 2.0
    labels = np.zeros((ny, nx), dtype=int)
    labels[:5, :5] = 1  # 25 pixels total: crosses min_block_pixels=20 when 8 pixels are NaN in second-half slices
    cube[nl//2:, :2, :4] = np.nan
    ws = np.linspace(1.15, 0.90, nl)
    flux, res = psf.psf_flux_cube(cube, labels=labels, width_scale=ws, n_widths=4, return_residual=False)
    assert res is None
    assert flux.shape == (nl,)
    assert np.all(np.isfinite(flux)) and np.all(flux > 50.0)
    assert psf.block_background.shape == (nl, 2)

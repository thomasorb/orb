#!/usr/bin/env python
# *-* coding: utf-8 *-*
# author : Thomas Martin (thomas.martin.1@ulaval.ca)
# File: image.py

## Copyright (c) 2010-2020 Thomas Martin <thomas.martin.1@ulaval.ca>
## 
## This file is part of ORB
##
## ORB is free software: you can redistribute it and/or modify it
## under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## ORB is distributed in the hope that it will be useful, but WITHOUT
## ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
## or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
## License for more details.
##
## You should have received a copy of the GNU General Public License
## along with ORB.  If not, see <http://www.gnu.org/licenses/>.


"""
The Image module is aimed to manage image class
"""

import numpy as np
import logging
import time
import warnings
import os

import astropy.wcs as pywcs
import astropy.stats
import astropy.table
import astropy.nddata
from  astropy.coordinates.name_resolve import NameResolveError
from astropy.io.fits.verify import VerifyWarning, VerifyError, AstropyUserWarning
import astropy.time
import astropy.coordinates
import astropy.units

import photutils.aperture
import photutils.detection

from scipy import optimize, interpolate, signal
import pandas

import orb.core
import orb.photometry

import orb.utils.astrometry
import orb.utils.image
import orb.utils.stats
import orb.utils.vector
import orb.utils.web
import orb.utils.misc
import orb.utils.io
import orb.utils.graph

import pylab as pl
import matplotlib.cm
import matplotlib.colors

import copy
import inspect

#################################################
#### CLASS Frame2D ##############################
#################################################
class Frame2D(orb.core.WCSData):
    """Basic class for a 2D image with a WCS."""

    def __init__(self, *args, **kwargs):
        """Init class. The parameters are the parameters of
        :py:class:`orb.core.WCSData`. The data must have exactly 2 dimensions.

        :param args: Args of :py:class:`orb.core.WCSData`.

        :param kwargs: Kwargs of :py:class:`orb.core.WCSData`.
        """
        
        orb.core.WCSData.__init__(self, *args, **kwargs)

        # checking
        if self.data.ndim != 2:
            raise TypeError('input image has {} dims but must have exactly 2 dimensions'.format(self.data.ndim))

    def get_stats(self, fast=True):
        """Return image stats
        
        :param fast: If fast, only a random fraction of the image is
          used to make stats.

        :return: mean, median, std
        """
        FAST_FRAC = 0.02

        if fast:
            pix = np.random.randint(0, high=self.data.size,
                                    size=int(FAST_FRAC*self.data.size))
            _data = np.copy(self.data).flatten()[pix]
        else:
            _data = self.data
            
        return astropy.stats.sigma_clipped_stats(_data, sigma=3.0)

    def crop(self, cx, cy, size, return_cutout=False):
        """Return a portion of the image as another Frame2D instance.

        :param cx: X center position

        :param cy: Y center position

        :param size: Size of the cropped rectangle. A tuple (sz,
          sy). Can be single int in which case the cropped data is a
          box.

        :param return_cutout: If True return only the cutout, not a
          new image object (default False).

        .. warning:: size of the returned box is not guaranteed if cx
          and cy are on the border of the image.

        """
        size = np.array(size)
        if size.size == 2:
            size = size[::-1]
        elif size.size == 1:
            size = [size, size]
        else:
            raise TypeError('size must be a single number or a tuple (sx, sy)')
        
        cutout = astropy.nddata.Cutout2D(
            self.data.T, position=[cx, cy],
            size=size, wcs=self.get_wcs())

        if return_cutout:
            return cutout
        
        newim = self.copy(data=cutout.data.T)
        newim.update_params(cutout.wcs.to_header(relax=True))
        ((ymin, ymax), (xmin, xmax)) = cutout.bbox_original
        newim.params['cropped_bbox'] = (xmin, xmax+1, ymin, ymax+1)
        newim.set_wcs(cutout.wcs)
        return newim

    def imshow(self, wcs=True, **kwargs):
        """Convenient image plotting function

        :param figsize: size of the figure (same as pyplot.figure's figsize keyword)

        :param wcs: if True, display wcs coordinates. Else, pixel coordinates are shown.

        :param kwargs: other kwargs of orb.utils.graph.imshow()
        """
        if wcs:
            wcs = self.get_wcs()
        else:
            wcs = None
        orb.utils.graph.imshow(self.data, wcs=wcs, **kwargs)

#################################################
#### CLASS Image ################################
#################################################

class Image(Frame2D):
    """Image which contains stars: detection, photometry, astrometrical
    registration and alignment.

    The fitted star profile is defined by the parameter profile_name
    (only 'gaussian' works, 'moffat' raises an exception at init) and the FWHM guess by the parameter
    fwhm_arc. Their default values are read in the instrument configuration
    file.
    """

    FIT_TOL = 1e-2
    REDUCED_CHISQ_LIMIT = 1.5
    DETECT_INDEX = 0
    
    profiles = ['moffat', 'gaussian']
    
    def __init__(self, data, **kwargs):
        """Init class.

        :param data: Image (2D array) or path to an image.

        :param kwargs: Kwargs of :py:class:`orb.core.WCSData`.
        """
        
        Frame2D.__init__(self, data, **kwargs)

        if 'profile_name' not in self.params:
            self.params['profile_name'] = self.config.PSF_PROFILE

        if self.params.profile_name == 'moffat':
            self.box_size_coeff /= 3.
                    
        # define profile
        self.reset_profile_name(self.params.profile_name)

        self.reduced_chi_square_limit = self.REDUCED_CHISQ_LIMIT

        
        if 'detect_stack' in self.params:
            self.detect_stack = self.params.detect_stack
        else:
            self.detect_stack = self.config.DETECT_STACK

        if 'moffat_beta' in self.params:
            self.default_beta = self.params.moffat_beta
        else:
            self.default_beta = self.config.MOFFAT_BETA
        
        self.fit_tol = self.FIT_TOL

        # define astrometry parameters        
        if not self.has_param('fwhm_arc'):
            self.params['fwhm_arc'] = self.config.INIT_FWHM


    def _get_fit_results_path(self):
        """Return the default path to the file containing all fit
        results."""
        return self._data_path_hdr + "fit_results.hdf5"
        
    def reset_fwhm_arc(self, fwhm_arc):
        """Reset FWHM of stars in arcsec

        :param fwhm_arc: FWHM of stars in arcsec
        """
        self.params['fwhm_arc'] = float(fwhm_arc)
        logging.debug('fwhm reset to {} arcseconds, i.e. {} pixels'.format(self.params.fwhm_arc, self.get_fwhm_pix()))

    def get_fwhm_pix(self):
        """Return the FWHM of the stars in pixels"""
        return self.arc2pix(self.params.fwhm_arc)

    def get_box_size(self):
        """Return the size in pixels of the box used to fit a star. It is an odd
        number proportional to the FWHM (see BOX_SIZE_COEFF in the instrument
        configuration file).
        """
        box_size = int(np.ceil(self.config.BOX_SIZE_COEFF *  self.get_fwhm_pix()))
        box_size += int(~box_size%2) # make it odd
        return box_size
    
    def copy(self, data=None):
        """Return a copy of the instance

        :param data: (Optional) can be used to change data
        """
        return Frame2D.copy(self, data=data, instrument=self.instrument,
                            config=self.config, data_prefix=self._data_prefix,
                            sip=self.get_wcs())
    

    def detrend(self, bias=None, dark=None, flat=None, shift=None, cr_map=None):
        """Return a detrended image

        :param bias: Master bias

        :param dark: Master dark (must be in counts/s)

        :param flat: Master flat

        :param shift: shift correction (dx, dy)

        :param cr_map: A map of cosmic rays with boolean type: 1 = CR, 0 = NO_CR
        """
        frame = np.copy(self.data)
        
        if bias is not None:
            if bias.shape != self.shape: raise TypeError('Bias must have shape {}'.format(self.shape))
            frame -= bias
            
        if dark is not None:
            if dark.shape != self.shape: raise TypeError('Dark must have shape {}'.format(self.shape))
            frame -= dark * self.params.exposure_time
            
        if flat is not None:
            if flat.shape != self.shape: raise TypeError('Flat must have shape {}'.format(self.shape))
            flat = np.copy(flat)
            flat[np.nonzero(flat == 0)] = np.nan
            flat /= np.nanpercentile(flat, 99.9)
            frame /= flat
                
        if cr_map is not None:
            if cr_map.shape != self.shape:
                raise TypeError('cr_map must have shape {}'.format(self.shape))
    
            if cr_map.dtype != bool: raise TypeError('cr_map must have type bool')

            frame = orb.utils.image.correct_cosmic_rays(frame, cr_map)
            
        if shift is not None:
            orb.utils.validate.has_len(shift, 2, object_name='shift')
            dx, dy = shift
            if (dx != 0.) and (dy != 0.):
                frame = orb.utils.image.shift_frame(frame, dx, dy, 
                                                0, self.dimx, 
                                                0, self.dimy, 1)
            
        return frame

    def reset_wcs(self, target_ra, target_dec, fov=None, wcs_rotation=None):
        """Reset WCS to a raw WCS that can be registered without error with
        register().
        
        :param target_ra: RA at the center of the field

        :param target_dec: DEC at the center of the field

        :param fov: (Optional) If the instrument is unknown (not
          sitelle/spiomm) the field of view must be set in arcminutes
          (default None).

        :param wcs_rotation: (Optional) If the instrument is unknown (not
          sitelle/spiomm) the wcs_rotation must be set in degrees
          (default None).
        
        """
        if fov is None:
            if 'FIELD_OF_VIEW_1' not in self.config:
                raise Exception('instrument config not loaded. Please set fov.')
            if self.is_cam1():
                fov = self.config['FIELD_OF_VIEW_1']
            else:
                fov = self.config['FIELD_OF_VIEW_2']
        if wcs_rotation is None:
            if 'WCS_ROTATION' not in self.config:
                raise Exception('instrument config not loaded. Please set wcs_rotation.')
            wcs_rotation = self.config['WCS_ROTATION']
            
        wcs = orb.utils.astrometry.create_wcs(
            self.dimx/2, self.dimy/2, fov/self.dimx/60., fov/self.dimx/60.,
            target_ra, target_dec, wcs_rotation)

        self.set_wcs(wcs)

    def reset_sip(self):
        """Remove sip informations"""
        wcs = self.get_wcs()
        wcs.sip = None
        self.set_wcs(wcs)
        self.params['CTYPE1'] = 'RA---TAN'
        self.params['CTYPE2'] = 'DEC--TAN'
            
    def find_object(self, is_standard=False, return_radec=False, optimize=True):
        """Try to find the object given the name in the header

        :param is_standard: if object is a standard, do not try to
          resolve the name.

        :param return_radec: if true, radec coordinates are retruned
          instead of image coordinates (pixel position).

        :param optimize: (Optional) If True, the position is moved to the
          brightest pixel in a small box around the computed position (default
          True).

        :return: The position (x, y) in pixels, or [ra, dec] in degrees if
          return_radec is True. The proper motion is taken into account.
        """
        OPTIMIZE_BOX_SIZE = 15
        object_found = False
        if not is_standard:
            logging.info('resolving coordinates of {}'.format(
                self.params.OBJECT.strip().upper()))
            coords = orb.utils.web.query_sesame(
                self.params.OBJECT, degree=True, pm=True)

            if coords == []:
                logging.debug('object name could not be resolved')
            else:
                std_ra, std_dec, std_pm_ra, std_pm_dec = coords
                object_found = True                

        if not object_found:
            try:
                std_name = ''.join(self.params.OBJECT.strip().split()).upper()
                std_ra, std_dec, std_pm_ra, std_pm_dec = self._get_standard_radec(
                    std_name, return_pm=True)
                object_found = True
            except Exception:
                logging.warning('object name not found in the standard table')

        if not object_found:
            raise Exception('object coordinates could not be resolved')

        std_yr_obs = float(self.params['DATE-OBS'].split('-')[0])
        pm_orig_yr = 2000 # radec are J2000 in ICRS frame

        # compute ra/dec with proper motion
        std_ra, std_dec = orb.utils.astrometry.compute_radec_pm(
            std_ra, std_dec, std_pm_ra, std_pm_dec,
            std_yr_obs - pm_orig_yr)
        std_ra_str = '{:.0f}:{:.0f}:{:.3f}'.format(
            *orb.utils.astrometry.deg2ra(std_ra))
        std_dec_str = '{:.0f}:{:.0f}:{:.3f}'.format(
            *orb.utils.astrometry.deg2dec(std_dec))
        logging.info('Object {} RA/DEC: {} ({:.3f}) {} ({:.3f}) (corrected for proper motion)'.format(self.params.OBJECT, std_ra_str, std_ra, std_dec_str, std_dec))

        if optimize:
            x, y = np.squeeze(self.world2pix([std_ra, std_dec]))
            crop = self.crop(x, y, OPTIMIZE_BOX_SIZE, return_cutout=True)
            max_index = np.unravel_index(
                np.nanargmax(crop.data.T), shape=crop.data.T.shape)
            ((ymin, ymax), (xmin, xmax)) = crop.bbox_original
            newx, newy = max_index[0] + xmin, max_index[1] + ymin
            std_ra, std_dec = np.squeeze(self.pix2world([newx, newy]))
            del crop
            
        if not return_radec:
            return np.squeeze(self.world2pix([std_ra, std_dec]))
        else:
            return [std_ra, std_dec]
            

    def load_fit_results(self, fit_results_path=None):
        """Load a file containing the fit results

        :param fit_results_path: (Optional) Path to the file. If None the
          default path is used (default None).
        """
        if fit_results_path is None:
            fit_results_path = self._get_fit_results_path()
        self.fit_results.load_stars_params(fit_results_path)
    
    def reset_profile_name(self, profile_name):
        """Reset the name of the profile used.

        :param profile_name: Name of the PSF profile to use for
          fitting. Can be 'moffat' or 'gaussian'.
        """
        if profile_name in self.profiles:
            self.params['profile_name'] = profile_name
        else:
            raise Exception(
                "Bad profile name (%s) please choose it in: %s"%(
                    profile_name, str(self.profiles)))
        
    def get_stars_from_catalog(self, max_stars=5000):
        """Return star positions, corrected for proper motion from Gaia DR3

        :param max_stars: (Optional) Maximum number of stars returned by the
          catalog (default 5000).

        :return: A pandas.DataFrame with the columns x, y, ra and dec. Only the
          stars which are in the image are kept.
        """

        cat = self.query_gaia(as_pandas=True, max_stars=max_stars)

        date_keys = ['DATE-OBS', 'DATE', 'date', 'date_obs']
        found = False
        for date_key in date_keys:
            if date_key in self.params:
                found = True
                break
            
        if not found:
            raise Exception('No DATE or DATE-OBS in header')
            
        obsdate = astropy.time.Time(self.params[date_key])
        obsdate.format = 'decimalyear'
            
        epoch = astropy.time.Time(cat.Epoch.values[0], format='decimalyear')
        yr = obsdate.value - epoch.value

        sld = orb.utils.astrometry.compute_radec_pm(
            cat.ra.values, cat.dec.values,
            cat.pmRA.values, cat.pmDE.values, yr)
        
        slp = self.world2pix(sld)
        slp = np.array([istar for istar in slp 
                        if istar[0] > 0 
                        and istar[0] < self.dimx 
                        and istar[1] > 0 
                        and istar[1] < self.dimy])

        sld = self.pix2world(slp)
        
        sources = pandas.DataFrame({
            'x':slp[:,0],
            'y':slp[:,1],
            'ra':sld[:,0],
            'dec':sld[:,1]
        })
        
        return sources

        
    def detect_stars(self, min_star_number=30, max_roundness=0.5,
                     max_radius_coeff=1.3, path=None, saturation_threshold=None,
                     filter_background=False):
        """Detect star positions in data.

        :param min_star_number: Minimum number of stars to
          detect. Must be greater or equal to 4 (minimum star number
          for any alignment process). this is also the number of stars
          returned (sorted by intensity)

        :param max_roundness: (Optional) Maximum roundness of the stars
          (absolute value of roundness2 in photutils.DAOStarFinder, 0 for a
          round star) (default 0.5).

        :param max_radius_coeff: (Optional) Maximum distance of the stars from
          the center, as a ratio of the half size of the image. Prevents from
          using distorted stars (default 1.3).

        :param path: (Optional) Path to the output star list file. If
          None, nothing is written.

        :param saturation_threshold: (Optional) reject stars higher
          than this threshold. Can be a float, False or None. If
          False: saturation_threshold is set to 99.999th percentile. If
          None (default) it is set to 0.45 * 99.999th percentile to
          avoid selecting stars which will saturate at ZPD.

        :param filter_background: (Optional) If True, the background is filtered
          before the detection (default False).

        :return: A tuple (sources, mean FWHM in pixels) where sources is the
          pandas.DataFrame returned by :py:meth:`~orb.image.Image.fit_stars`.
        """
        DETECT_THRESHOLD = 5
        FWHM_STARS_NB = 30

        data = np.copy(self.data.T)
        if filter_background:
            data = orb.utils.image.filter_background(data)
        
        kwargs = dict()
        if 'min_separation' in inspect.signature(
                photutils.detection.DAOStarFinder).parameters:
            # the default of photutils 3 rejects the stars with a brighter
            # neighbour
            kwargs['min_separation'] = 0
        daofind = photutils.detection.DAOStarFinder(
            fwhm=self.get_fwhm_pix(),
            threshold=DETECT_THRESHOLD * orb.utils.stats.unbiased_std(data),
            **kwargs)
            
        sources = daofind(data - np.nanmedian(data))
        if sources is None or len(sources) == 0:
            raise Exception('no star detected, check input image')
        # columns were renamed in photutils 3
        sources = sources.to_pandas().rename(
            columns={'x_centroid':'xcentroid', 'y_centroid':'ycentroid'})
        if 'daofind_mag' in sources:
            # the definition of the flux changed in photutils 2
            sources['flux'] = 10**(-0.4 * sources['daofind_mag'])
        logging.debug('initial number of stars: {}'.format(len(sources)))
        
        # this 0.45 on the saturation threshold ensures that stars at ZPD won't saturate
        # avoids also too bright stars
        if saturation_threshold is False:
            saturation_threshold = np.nanpercentile(data, 99.999)
            logging.debug('saturation threshold at maximum: {}'.format(saturation_threshold))
        if saturation_threshold is None:
            saturation_threshold = np.nanpercentile(data, 99.999) * 0.45
            logging.debug('saturation threshold at half maximum: {}'.format(saturation_threshold))
            
        sources = sources[sources.peak < saturation_threshold]
        logging.debug('number of stars after peak filter: {}'.format(len(sources)))
            
        # filter by roundness
        sources = sources[np.abs(sources.roundness2) < max_roundness]
        logging.debug('number of stars after roundness filter: {}'.format(len(sources)))
        
        # filter by radius from center to avoid using distorded stars
        sources['radius'] = np.sqrt((sources.xcentroid - self.dimx/2.)**2
                                    + (sources.ycentroid - self.dimy/2.)**2)
        sources = sources[sources.radius < max_radius_coeff * min(self.dimx, self.dimy) / 2.]
        logging.debug('number of stars after radius filter: {}'.format(len(sources)))
        # sort by flux
        sources = sources.sort_values(by=['flux'], ascending=False)
        logging.info("%d stars detected" %(len(sources)))
        sources = sources[:min_star_number]
        logging.info("star list reduced to %d stars" %(len(sources)))
        sources = orb.utils.astrometry.df2list(sources)
        sources = self.fit_stars(sources, no_aperture_photometry=True)
        mean_fwhm, mean_fwhm_err = self.detect_fwhm(sources[:FWHM_STARS_NB])
        
        if path is not None:         
            orb.utils.io.open_file(path, 'w') # used to create the folder tree
            sources.to_hdf(path, key='data', mode='w')
            logging.info('sources written to {}'.format(path))
        return sources, mean_fwhm # be careful this is returned in pixels

    def detect_fwhm(self, star_list):
        """Return fwhm of a list of stars (in pixels)

        can be converted to arcseconds with self.pix2arc()

        :param star_list: list of stars (can be an np.ndarray or a path
          to a star list).
        """
        stars = self.fit_stars(star_list, no_aperture_photometry=True)        
        fwhms = orb.utils.stats.sigmacut(stars['fwhm'], sigma=3.5)
        mean_fwhm = np.nanmedian(stars['fwhm'])
        mean_fwhm_err = orb.utils.stats.unbiased_std(fwhms)
        
        if np.isnan(mean_fwhm):
            logging.warning('detected FWHM is nan')
            return self.get_fwhm_pix(), 0
        else:
            logging.info("Detected stars FWHM : {:.2f}({:.2f}) pixels, {:.2f}({:.2f}) arc-seconds".format(mean_fwhm, mean_fwhm_err, self.pix2arc(mean_fwhm), self.pix2arc(mean_fwhm_err)))
            self.reset_fwhm_arc(self.pix2arc(mean_fwhm))
            return mean_fwhm, mean_fwhm_err # return in pixels

    def aperture_photometry(self, star_list, aper_coeff=3., silent=False):
        """Perform aperture photometry.

        Based on photutils.

        :param star_list: May be an array (n, 2) or a path to a star
          list file created with detect_stars()

        :param aper_coeff: (Optional) Aperture coefficient (default
          3.) Aperture = aper_coeff * fwhm.
        :param silent: (Optional) Not used (default False).

        :return: An astropy table with one row by star. The columns flux and
          flux_err (counts/s) are added only if the parameter EXPTIME is
          defined.
        """
        C_AP = aper_coeff # Aperture coefficient
        C_IN = C_AP + 1. # Inner radius coefficient of the bckg annulus
        MIN_BACK_COEFF = 5. # Minimum percentage of the pixels in the
                            # annulus to estimate the background
        C_OUT = np.sqrt((MIN_BACK_COEFF * 1.5 * C_AP**2.) + C_IN**2.)

        star_list = orb.utils.astrometry.load_star_list(star_list)
        aper = photutils.aperture.CircularAperture(star_list,
                                          r=C_AP * self.get_fwhm_pix())
        aper_ann = photutils.aperture.CircularAnnulus(star_list,
                                             r_in=C_IN * self.get_fwhm_pix(),
                                             r_out=C_OUT * self.get_fwhm_pix())

        ann_masks = aper_ann.to_mask(method='center')
        # the background is estimated from the pixels around the star. The size of
        # the annulus depends on the size of the aperture.
        ann_medians = list()
        for imask in ann_masks:
            ivalues = imask.multiply(self.data.T)            
            ivalues = ivalues[ivalues > 0]
            if ivalues.size > aper.area * MIN_BACK_COEFF:
                ann_medians.append(orb.utils.astrometry.sky_background_level(
                    ivalues, return_error=True))
            else:
                ann_medians.append((np.nan, np.nan))
        
        ann_medians = np.array(ann_medians)
        phot_table = photutils.aperture.aperture_photometry(self.data.T, aper,
                                                   method='subpixel',
                                                   subpixels=10)
        # columns were renamed in photutils 3, which returns a special
        # class of table to handle the old names
        phot_table = astropy.table.QTable(phot_table)
        for new, old in (('x_center', 'xcenter'), ('y_center', 'ycenter')):
            if new in phot_table.colnames:
                phot_table.rename_column(new, old)
        phot_table['background'] = ann_medians[:,0] * aper.area
        phot_table['photometry'] = phot_table['aperture_sum'] - phot_table['background']
        phot_table['background_err'] = ann_medians[:,1] * aper.area
        phot_table['photometry_err'] = np.sqrt(np.abs(phot_table['photometry'])) + phot_table['background_err']
        if 'EXPTIME' in self.params:
            phot_table['flux'] = phot_table['photometry'] / self.params.EXPTIME
            phot_table['flux_err'] = phot_table['photometry_err'] / self.params.EXPTIME
        return phot_table
    
    def register(self, max_stars_detect=60,
                 max_roundness=0.5,
                 max_radius_coeff=1.5,
                 saturation_threshold=False,
                 sip_order=3,
                 rrange=None, xyrange=None,
                 nsteps=7,
                 return_fit_params=False, 
                 skip_registration=False,
                 compute_precision=True, compute_distortion=False,
                 return_error_maps=False,
                 return_error_spl=False, sl_cat_deg=None,
                 fwhm_arc=None,
                 filter_background=True,
                 fwhm_limit_factor=3,
                 proj_point=None, photutils=False):
        """Register data and return a corrected pywcs.WCS
        object.

        Optionally (if return_error_maps set to True or
        return_error_spl set to True) 2 distortion maps used to refine
        a calculated SIP distortion model are returned.

        Precise RA/DEC positions of the stars in the field are
        recorded from a catalog of the VIZIER server.

        Using the real position of the same stars in the frame, WCS
        transformation parameters are optimized va a SIP model.

        :param max_stars_detect: (Optional) Number of detected stars
          in the frame for the initial wcs parameters (default 60).

        :param max_roundness: (Optional) Maximum roundness of the detected
          stars, see :py:meth:`~orb.image.Image.detect_stars` (default 0.5).

        :param max_radius_coeff: (Optional) Maximum radius to detect stars.

        :param saturation_threshold: (Optional) Stars brighter than this
          threshold are rejected, see
          :py:meth:`~orb.image.Image.detect_stars` (default False).

        :param nsteps: (Optional) Number of refinement steps (default 7).

        :param sip_order: (Optional) SIP order (default
          3). compute_distortion must be True for this parameter to be
          used.

        :param rrange: (Optional) Rotation angles tried to match the stars with
          the catalog: a tuple with the range of the first step and the range of
          the last one, in degrees. If None, set to (6, 1) (default None).

        :param xyrange: (Optional) Same as rrange for the displacement along x
          and y, in pixels. If None, set to (500, 50) (default None).

        :param return_fit_params: (Optional) If True return final fit
          parameters instead of wcs (default False).

        :param skip_registration: (Optional) If True, the initial WCS is
          considered as good: only the distortion and the precision are computed
          (default False).

        :param compute_distortion: (Optional) If True, optical
          distortion (SIP) are computed. Note that a frame with a lot
          of stars is better for this purpose. Setting this to True
          and sip_order to None refit the wcs without any SIP
          parameters. (default False).

        :param compute_precision: (Optional) If True, astrometrical
          precision is computed (default True).

        :param return_error_maps: (Optional) If True, error maps
          (200x200 pixels) on the registration are returned (default
          False).

        :param return_error_spl: (Optional) If True, error maps on the
          registration are returned as
          scipy.interpolate.RectBivariateSpline instances (default
          False).

        :param sl_cat_deg: (Optional) A list of star positions in
          degree to perform registration. fwhm_arc must also be set.

        :param fwhm_arc: (Optional) must be set if sl_cat_deg is
          not None.

        :param filter_background: (Optional) If True, the background of the image
          is filtered during the registration. The original data is restored at
          the end (default True).

        :param fwhm_limit_factor: (Optional) Limit on the distance of
          the stars used during distorsion computation in proportion
          of the FWHM (default 3).

        :param proj_point: (Optional) a Tuple (ra, dec in degrees)
          giving the projection point of the fitted wcs (useful only
          in the case when compute_distorsion is set to True, default
          None).

        :param photutils: (Optional) If True, the stars are fitted with
          :py:func:`orb.utils.astrometry.photutils_fit_stars` when the distortion
          and the precision are computed (default False). It currently fails
          when the precision is computed: compute_precision must be set to
          False.

        :return: The WCS, or (WCS, dxmap, dymap) if return_error_maps or
          return_error_spl is True, or the fit parameters of the stars if
          return_fit_params is True. In all the cases, the internal WCS is
          updated.
        """
        def get_filtered_params(fit_params, snr_min=None,
                                dist_min=1e9,
                                param='star_list',
                                return_index=False):
            """Return the fit parameters of the stars which are bright enough and close
            enough to their expected position.

            :param fit_params: Results of the fit (pandas.DataFrame)

            :param snr_min: (Optional) Minimum SNR. If None the median SNR is used,
              between 5 and 10 (default None).

            :param dist_min: (Optional) Maximum distance to the expected position
              (default 1e9).

            :param param: (Optional) Name of the returned column, or 'star_list' to
              get the positions (default 'star_list').

            :param return_index: (Optional) If True the indexes of the stars are also
              returned (default False).
            """

            if param == 'star_list':
                param_list = orb.utils.astrometry.df2list(fit_params)
            else:
                param_list = fit_params[param]
            snr = fit_params['snr']
            
            if snr_min is None:
                snr_min = max(orb.utils.stats.robust_median(snr), 5.)
                snr_min = min(snr_min, 10)
                logging.debug('star filter snr min: {}'.format(snr_min))
            
            if return_index:
                index = np.zeros(param_list.shape[0])
                
            param_list_f = list()
            for istar in range(param_list.shape[0]):
                if not np.isnan(snr[istar]):
                    dist = np.sqrt(fit_params['dx'][istar]**2
                                   + fit_params['dy'][istar]**2)
                    if snr[istar] > snr_min and dist < dist_min:
                        if param == 'star_list':
                            param_list_f.append(param_list[istar,:])
                        else:
                            param_list_f.append(param_list[istar])
                        if return_index:
                            index[istar] = 1
            if not return_index:
                return np.array(param_list_f)
            else:
                return np.array(param_list_f), index
        
      
        MIN_STAR_NB = 10 # Minimum number of stars to get a correct WCS

        XYMAX = 500
        RMAX = 6
        ZMAX = 0.03

        if sip_order == 0: sip_order=None

        if not (self.params.target_ra is not None and self.params.target_dec is not None
                and self.params.target_x is not None and self.params.target_y is not None
                and self.params.wcs_rotation is not None):
            raise Exception("Not enough parameters to register data. Please set target_xy, target_radec and wcs_rotation parameters at Astrometry init")

        if return_error_maps and return_error_spl: raise Exception('return_error_maps and return_error_spl cannot be both set to True, choose only one of them')

        if filter_background:
            logging.warning('filter background: data background filtered for registration')
            original_data = np.copy(self.data)
            self.data = orb.utils.image.filter_background(self.data)
        
        logging.info('Computing WCS')
        logging.info('initial wcs')
        logging.info(str(self.get_wcs()))
        logging.info('initial sip: {}'.format(self.get_wcs().sip))
        
        # Query to get reference star positions in degrees
        if sl_cat_deg is None:
            star_list_query = self.get_stars_from_catalog(max_stars=100 * max_stars_detect)
            star_list_query = np.array([star_list_query.ra.values, star_list_query.dec.values]).T
            # reference star position list in degrees
            sl_cat_deg = star_list_query[:max_stars_detect*20]

        else:
            sl_cat_deg = np.copy(sl_cat_deg)
            if fwhm_arc is None:
                logging.warning('fwhm_arc is kept to its default value: {}'.format(self.params.fwhm_arc))
            else:
                self.reset_fwhm_arc(fwhm_arc)
                
        if len(sl_cat_deg) < MIN_STAR_NB:
            raise Exception("Not enough stars found in the field (%d < %d)"%(
                len(sl_cat_deg), MIN_STAR_NB))
            
            
        # Compute initial star positions from initial transformation
        # parameters
        # rmax = max(self.dimx, self.dimy) / np.sqrt(2)
        
        if not skip_registration:

        
            # detect stars in frame
            sl_im_pix_path, _ = self.detect_stars(
                min_star_number=max_stars_detect, max_roundness=max_roundness,
                max_radius_coeff=max_radius_coeff, saturation_threshold=saturation_threshold)
            sl_im_pix = orb.utils.astrometry.load_star_list(
                sl_im_pix_path, remove_nans=True)

            
            # match lists (cat vs image positions)
            if rrange is None:
                rrange = (RMAX, RMAX/6)

            if xyrange is None:
                xyrange = (XYMAX, XYMAX/10.)

            wcs, sl_cat_matched, sl_im_matched = orb.utils.astrometry.match_star_lists(
                self.get_wcs(),
                sl_cat_deg[:,:2],
                sl_im_pix, [self.params.target_x, self.params.target_y],
                xyrange=xyrange,
                rrange=rrange,
                zrange=(ZMAX, ZMAX/1),
                nsteps=nsteps)

            self.set_wcs(wcs)

            logging.info('wcs after lists matching')
            logging.info(str(self.get_wcs()))

            try:
                # refine registration
                wcs = orb.utils.astrometry.fit_wcs(
                    sl_im_pix[sl_im_matched],
                    sl_cat_deg[sl_cat_matched][:,:2],
                    self.get_wcs())
            except Exception as e:
                logging.warning('registration could not be fitted: {}'.format(e))
                
            else:
                # update wcs
                self.set_wcs(wcs)
                logging.info('wcs after fit')
                logging.info(str(self.get_wcs()))
        

        ## COMPUTE SIP
        if compute_distortion:
            logging.info('Computing SIP coefficients')
            logging.info('sip before sip fit (A matrix)')
            if self.get_wcs().sip is not None:
                logging.info(str(self.get_wcs().sip.a))
            else:
                logging.info('no sip')

            sl_cat_pix = self.world2pix(sl_cat_deg[:,:2])
        
            logging.info('sip computed with {} stars'.format(sl_cat_pix.shape[0]))

            if not photutils:
                fit = self.fit_stars(
                    sl_cat_pix,
                    local_background=True,
                    multi_fit=False, fix_fwhm=True,
                    no_aperture_photometry=True)
            else:
                fit = orb.utils.astrometry.photutils_fit_stars(
                    self, sl_cat_deg, fwhm=fwhm_arc)
            
            ## remove bad fits
            fit[np.abs(fit.dx) > self.get_fwhm_pix() * fwhm_limit_factor] = np.nan
            fit[np.abs(fit.dy) > self.get_fwhm_pix() * fwhm_limit_factor] = np.nan
            if saturation_threshold is not None and saturation_threshold is not False:
                fit[fit.amplitude > saturation_threshold] = np.nan

            logging.info('{} stars fitted'.format(len(fit.dropna())))


            wcs = orb.utils.astrometry.fit_sip_from_points(
                (fit.x.values, fit.y.values), (sl_cat_deg[:,0], sl_cat_deg[:,1]),
                sip_order=sip_order, proj_point=proj_point)
            
            # update wcs
            self.set_wcs(wcs)
            logging.info('sip after sip fit (A matrix)')
            if sip_order is not None:
                logging.info(str(self.get_wcs().sip.a))
            
        # computing distortion maps
        if return_error_maps or return_error_spl:
            logging.info('Computing distortion maps')
            
            sl_cat_pix = self.world2pix(sl_cat_deg[:,:2])
            logging.info('distortion maps computed with {} stars'.format(sl_cat_pix.shape[0]))
            
            # fit based on SIP corrected parameters
            if not photutils:
                fit = self.fit_stars(
                    sl_cat_pix,
                    local_background=True,
                    multi_fit=False, fix_fwhm=True,
                    no_aperture_photometry=True)
            else:
                fit = orb.utils.astrometry.photutils_fit_stars(
                    self, sl_cat_deg, fwhm=fwhm_arc)

            ## remove bad fits            
            fit[np.abs(fit.dx) > self.get_fwhm_pix()] = np.nan
            fit[np.abs(fit.dy) > self.get_fwhm_pix()] = np.nan
            fit = fit.dropna()

            # avoids duplicate of the same star (singular matrix error
            # with RBF)
            for ix in range(len(fit)):
                if np.nansum(np.isclose(fit.x - fit.iloc[ix].x, 0)) > 1:
                    fit.iloc[ix] = np.nan
                     
            fit = fit.dropna()
            _w = 1./fit.x_err.values
            _x = fit.x.values
            _y = fit.y.values
            _dx = fit.dx.values
            _dy = fit.dy.values

            logging.info('distortion maps computed with {} good stars'.format(_x.shape[0]))
            
            dxrbf = interpolate.Rbf(_x, _y, _dx, epsilon=1, function='linear')
            dyrbf = interpolate.Rbf(_x, _y, _dy, epsilon=1, function='linear')

            # RBF models are converted to pixel maps and fitted with
            # Zernike polynomials
            X, Y = np.mgrid[:self.dimx:400j,:self.dimy:400j]
            dxmap = dxrbf(X, Y)
            dymap = dyrbf(X, Y)

            dxmap_fit, dxmap_res, fit_error = orb.utils.image.fit_map_zernike(
                dxmap, np.ones_like(dxmap), 20)
            dymap_fit, dymap_res, fit_error = orb.utils.image.fit_map_zernike(
                dymap, np.ones_like(dymap), 20)

            # error maps are converted to a RectBivariateSpline instance
            dxspl = interpolate.RectBivariateSpline(
                np.linspace(0, self.dimx, dxmap.shape[0]),
                np.linspace(0, self.dimy, dxmap.shape[1]),
                dxmap_fit, kx=3, ky=3)

            dyspl = interpolate.RectBivariateSpline(
                np.linspace(0, self.dimx, dymap.shape[0]),
                np.linspace(0, self.dimy, dymap.shape[1]),
                dymap_fit, kx=3, ky=3)

            logging.info('computing full sized dxdymaps (error maps)')
            X = np.arange(self.dimx)
            Y = np.arange(self.dimy)    
            dxmap = dxspl(X, Y, grid=True)
            dymap = dyspl(X, Y, grid=True)
            
            self.set_dxdymaps(dxmap, dymap)
            
        ## COMPUTE PRECISION
        if compute_precision:
            logging.info('Computing astrometrical precision')

            if not photutils:
                fit_params = self.fit_stars(
                    self.world2pix(sl_cat_deg[:,:2]),
                    #local_background=True,
                    #multi_fit=False, fix_fwhm=False,
                    no_aperture_photometry=True)
            else:
                fit_params = orb.utils.astrometry.photutils_fit_stars(
                    self, sl_cat_deg, fwhm=fwhm_arc)
            
            # results must be filtered for 'jumping' stars
            # when fitted independantly the most brilliant stars in
            # the fit box gets fitted instead of the star at the
            # center of it. 
            dx = get_filtered_params(
                fit_params, param='dx',
                dist_min=self.get_fwhm_pix()*2.)
            dy = get_filtered_params(
                fit_params, param='dy',
                dist_min=self.get_fwhm_pix()*2.)
            x_err = get_filtered_params(
                fit_params, param='x_err',
                dist_min=self.get_fwhm_pix()*2.)
            y_err = get_filtered_params(
                fit_params, param='y_err',
                dist_min=self.get_fwhm_pix()*2.)

            precision = np.sqrt(dx**2. + dy**2.)
            precision_mean = np.sqrt(np.nanmedian(np.abs(dx))**2.
                                     + np.nanmedian(np.abs(dy))**2.)
            precision_mean_err = np.sqrt(
                (np.nanpercentile(dx, 84) - precision_mean)**2.
                 + (np.nanpercentile(dy, 84) - precision_mean)**2.)

            logging.info(
                "Astrometrical precision [in arcsec]: {:.3f} [+/-{:.3f}] computed over {} stars".format(
                    precision_mean * self.get_scale(),
                    precision_mean_err * self.get_scale(), np.size(dx)))

            fit_params['registration_precision_arcsec'] = precision_mean * self.get_scale()
            fit_params['registration_precision_arcsec_err'] = precision_mean_err * self.get_scale()
            fit_params['registration_precision_starnb'] = np.size(dx)

        logging.info('corrected WCS computed')
        logging.info('internal WCS updated (to update the file on disk use self.writeto function)')
        
        if filter_background:
            logging.info('filter background: restoring original data')
            self.data = original_data
        
        if not return_fit_params:
            if return_error_maps:
                return self.get_wcs(), dxmap, dymap
            elif return_error_spl:
                return self.get_wcs(), dxspl, dyspl
            else:
                return self.get_wcs()
        else:
            return fit_params


    def fit_stars(self, star_list, **kwargs):
        """Fit stars in one frame.

        This function is basically a wrapper around

        :meth:`orb.utils.astrometry.fit_stars_in_frame`.

        .. note:: 2 fitting modes are possible::

            * Individual fit mode [multi_fit=False]
            * Multi fit mode [multi_fit=True]

            see :meth:`orb.utils.astrometry.fit_stars_in_frame` for more
            information.

        :param star_list: Path to a list of stars

        :param kwargs: Same optional arguments as for
          :meth:`orb.utils.astrometry.fit_stars_in_frame`.

        .. warning:: Some optional arguments are taken directly from the
          values computed at the init of the Class. The following
          optional arguments thus cannot be passed::

            * profile_name
            * scale
            * fwhm_pix
            * beta
            * fit_tol

        :return: A pandas.DataFrame with one row by star.
        """
        frame = np.copy(self.data)
        star_list = orb.utils.astrometry.load_star_list(star_list)
        protected_kwargs =['profile_name', 'scale', 'fwhm_pix', 'beta', 'fit_tol']
        for ik in protected_kwargs:
            if ik in kwargs:
                raise Exception('{} should not be passed in kwargs'.format(ik))
        
        kwargs['profile_name'] = self.params.profile_name
        kwargs['scale'] = self.get_scale()
        kwargs['fwhm_pix'] = self.get_fwhm_pix()
        kwargs['beta'] = self.default_beta
        kwargs['fit_tol'] = self.fit_tol

        # fit
        fit_results = orb.utils.astrometry.fit_stars_in_frame(
            frame, star_list, self.get_box_size(), **kwargs)
       
        return orb.utils.astrometry.fit2df(fit_results)
    
    def compute_alignment_parameters(self, image2, xy_range, r_range,
                                     correct_distortion=False,
                                     star_list1=None, fwhm_arc=None,
                                     brute_force=True, coeffs=(0,0,0,0,0,1),
                                     skip_check=False):
        """Return the alignment coefficients that match the stars of this
        image to the stars of the image 2.

        :param image2: Image instance.

        :param xy_range: Range of x, y values to brute force around
          the initial parameters passed in coeffs. if two ranges are
          given (e.g. (np.linspace(-5,5,10), np.linspace(-1,1,10))) a
          second brute force pass is done centered on the values of
          the first pass.

        :param r_range: Range of angles to brute force around the
          initial parameters passed in coeffs. if two ranges are given
          (e.g. (np.linspace(-5,5,10), np.linspace(-1,1,10))) a second
          brute force pass is done centered on the values of the first
          pass.

        :param correct_distortion: (Optional) Must be False: the
          computation of a SIP which matches the stars of frame 2 onto
          the stars of frame 1 is deprecated (default False).

        :param star_list1: (Optional) Path to a list of stars in the
          cube. If given the fwhm_arc must also be set (default None).

        :param fwhm_arc: (Optional) mean FWHM of the stars in
          arcseconds. Must be given if star_list1 is not None
          (default None).

        :param brute_force: (Optional) If True the first step is a
          brute force guess. This is very useful if the initial
          parameters are not well known (default True).

        :param coeffs: (Optional) initial alignement parameters (dx,
          dy, dr, da, db, zoom). If aligning camera 2 on camera 1,
          use self.get_initial_alignment_parameters() to set coeffs.

        :param skip_check: (Optional) If True, no exception is raised if the
          final difference between the star positions is too large (default
          False).

        .. note:: The alignement coefficients are:

          * dx : shift along x axis in pixels

          * dy : shift along y axis in pixels

          * dr : rotation angle between images (the center of rotation
            is the center of the images of the camera 1) in degrees

          * da : tip angle between cameras (along x axis) in degrees

          * db : tilt angle between cameras (along y axis) in degrees

        .. note:: The process tries to find the stars detected in the camera A
          in the frame of the camera B. It goes through 2 steps:

           1. Rough alignment (brute force style) only looking over
              dx, dy. dr is kept to its initial value (init_angle), da
              and db are set to 0.

           2. Fine alignment pass.

        .. warning:: This alignment process do not work if the initial
          parameters are too far from the real value. The angle must
          be known within a few degrees. The shift must be known
          within 4 % of the frame size (The latter can be changed
          using the SIZE_COEFF constant)
        """
        def print_alignment_coeffs():
            """Print the alignement coefficients."""
            logging.info("\n> dx : " + str(coeffs.dx) + "\n" +
                         "> dy : " + str(coeffs.dy) + "\n" +
                         "> dr : " + str(coeffs.dr) + "\n" +
                         "> da : " + str(coeffs.da) + "\n" +
                         "> db : " + str(coeffs.db))

        def match_star_lists(p, slin, slout, rc, zf, sip1, sip2):
            """return the transformation parameters given two list of
            star positions.
            """
            def diff(p, slin, slout, rc, zf, sip1, sip2):
                slin_t = orb.utils.astrometry.transform_star_position_A_to_B(
                    slin, p, rc, zf,
                    sip_A=sip1, sip_B=sip2)
                result = (slin_t - slout).flatten()
                return result[np.nonzero(~np.isnan(result))]

            try:
                fit = optimize.least_squares(
                    diff, p,
                    args=(slin, slout, rc, zf, sip1, sip2),
                    loss='soft_l1')
            except Exception as e:
                raise Exception('No matching parameters found: {}'.format(e))
            
            if fit['status'] > 0:
                if fit['cost'] > 10:
                    logging.warning(
                        'Star lists not well matched (residual {} > 10)'.format(fit['cost']))
                return fit['x']
            
            else:
                raise Exception('No matching parameters found (fit status {})'.format(fit['status']))
            
        def brute_force_alignment(coeffs, xy_range, r_range):
            """Update the shift and the rotation of the alignment coefficients with the
            position of the grid which maximizes the flux of the stars.
            """
            (coeffs.dx, coeffs.dy, coeffs.dr, guess_matrix) = (
                orb.utils.astrometry.brute_force_guess(
                    image2.data.astype(np.float64), star_list1,
                    xy_range + coeffs.dx,
                    xy_range + coeffs.dy,
                    r_range + coeffs.dr,
                    coeffs.rc, coeffs.zoom,
                    image2.get_fwhm_pix() * 3))
                    #init_wcs=self.get_wcs(), 
                    #out_wcs=image2.get_wcs()))
            coeffs.da = 0.
            coeffs.db = 0.

            return coeffs
            
        ERROR_RATIO = 0.2 # Minimum ratio of fitted stars once the
                          # optimization pass has been done. If
                          # the ratio of fitted stars is less than
                          # this ratio an error is raised.

        WARNING_RATIO = 0.5 # If there's less than this ratio of
                            # fitted stars after the 
                            # optimization pass a warning is printed.

        WARNING_DIST = .3 # Max optimized distance in arcsec before a
                          # warning is raised
                          
        ERROR_DIST = 2.* WARNING_DIST # Max optimized distance in
                                      # arcsec before an error is
                                      # raised
        
        MIN_STAR_NB = 30 # Target number of star to detect to find the
                         # transformation parameters

        # Skip fit checking
        SKIP_CHECK = bool(int(self._get_tuning_parameter('SKIP_CHECK', int(skip_check))))

        COEFF_KEYS = 'dx', 'dy', 'dr', 'da', 'db', 'zoom'

        if isinstance(coeffs, dict):
            _coeffs = list()
            for ikey in COEFF_KEYS:
                if ikey in coeffs:
                    _coeffs.append(coeffs[ikey])
                else:
                    raise TypeError('if coeffs is a dict, it must contain {}'.format(ikey))
            coeffs = _coeffs
        
        if len(coeffs) != 6:
            raise TypeError('coeffs must be a tuple (dx, dy, dr, da, db, zoom)')

        if not isinstance(coeffs, orb.core.Params):
            pcoeffs = orb.core.Params()
            pcoeffs.dx = float(coeffs[0])
            pcoeffs.dy = float(coeffs[1])
            pcoeffs.dr = float(coeffs[2])
            pcoeffs.da = float(coeffs[3])
            pcoeffs.db = float(coeffs[4])
            pcoeffs.zoom = float(coeffs[5])
            pcoeffs.rc = [self.dimx/2., self.dimy/2.]
            coeffs = pcoeffs

        
        # check brute force ranges
        if len(xy_range) < 2:
            raise TypeError('xy_range must be an array of more than 5 values or a tuple of 2 arrays each one containing more than 5 values')
        if len(r_range) < 2:
            raise TypeError('r_range must be an array of more than 5 values or a tuple of 2 arrays each one containing more than 5 values')
        
        if len(xy_range) != 2:
            xy_range = (xy_range, None)
        if np.size(xy_range[0]) < 5:
            raise ValueError('xy_range must have a size of minimum 5 values')
        if xy_range[1] is not None:
            if np.size(xy_range[1]) < 5:
                raise ValueError('xy_range must have a size of minimum 5 values')
        
        
        if len(r_range) != 2:
            r_range = (r_range, None)
        if np.size(r_range[0]) < 5:
            raise ValueError('r_range must have a size of minimum 5 values')
        if r_range[1] is not None:
            if np.size(r_range[1]) < 5:
                raise ValueError('r_range must have a size of minimum 5 values')

        if ((xy_range[1] is None and r_range[1] is not None)
            or (xy_range[1] is not None and r_range[1] is None)):
            raise Exception('both xy_range and r_range must have two ranges')
                
        
        if star_list1 is None:
            star_list1, fwhm_pix = self.detect_stars(
                min_star_number=MIN_STAR_NB, saturation_threshold=False)
            if len(star_list1) < 5:
                orb.utils.io.write_fits('detection_frame.debug.fits', self.data, overwrite=True)
                raise Exception('not enough stars detected: {}. detection frame written as detection_frame.debug.fits'.format(len(star_list1)))
            fwhm_arc = self.pix2arc(fwhm_pix)
        else:
            logging.info('external star list used')
            if fwhm_arc is None:
                raise Exception('If a list of stars is given (star_list1) the fwhm in arcsec (fwhm_arc) must also be given.')
            

        star_list1 = orb.utils.astrometry.load_star_list(star_list1)
        star_list1_deg = self.pix2world(star_list1)        
        
        image2.reset_fwhm_arc(fwhm_arc)
        self.reset_fwhm_arc(fwhm_arc)
                
        ##########################################
        ### BRUTE FORCE GUESS (only dx and dy) ###
        ##########################################
        if brute_force:
            logging.info("1st brute force pass")
            coeffs = brute_force_alignment(
                coeffs, xy_range[0], r_range[0])
            logging.info("1st brute force guess:") 
            print_alignment_coeffs()

            if xy_range[1] is not None and r_range[1] is not None:
                logging.info("2nd brute force pass")
                coeffs = brute_force_alignment(
                    coeffs, xy_range[1], r_range[1])
                logging.info("2nd brute force guess:") 
                print_alignment_coeffs()

            
        ##########################
        ## FINE ALIGNMENT STEP ###
        ##########################
        guess = [coeffs.dx, coeffs.dy, coeffs.dr, coeffs.da, coeffs.db]

        # create sip corrected and transformed list
        star_list2 = orb.utils.astrometry.transform_star_position_A_to_B(
            np.copy(star_list1), guess, coeffs.rc, coeffs.zoom,
            sip_A=self.get_wcs(), sip_B=image2.get_wcs())

        fit_results = image2.fit_stars(
            star_list2, no_aperture_photometry=True,
            multi_fit=False, enable_zoom=False,
            enable_rotation=True, fix_fwhm=True)

        if fit_results.empty:
            raise Exception('fit failed. check initial parameters.')

        [coeffs.dx, coeffs.dy, coeffs.dr, coeffs.da, coeffs.db] = match_star_lists(
            guess, np.copy(star_list1), orb.utils.astrometry.df2list(fit_results),
            coeffs.rc, coeffs.zoom, sip1=self.get_wcs(), sip2=image2.get_wcs())

        logging.info("Fine alignment parameters:") 
        print_alignment_coeffs()


        #####################################
        ### COMPUTE DISTORTION CORRECTION ###
        #####################################
        star_list2 = orb.utils.astrometry.transform_star_position_A_to_B(
            np.copy(star_list1),
            [coeffs.dx, coeffs.dy, coeffs.dr, coeffs.da, coeffs.db],
            coeffs.rc, coeffs.zoom,
            sip_A=self.get_wcs(), sip_B=image2.get_wcs())

        if correct_distortion:
            logging.info('Computing distortion correction polynomial (SIP)')



            # fit stars
            fit_results = image2.fit_stars(
                star_list2, no_aperture_photometry=True,
                multi_fit=False, enable_zoom=False,
                enable_rotation=False, 
                fix_fwhm=False)
            err = fit_results['x_err'].values


            ## FIT SIP 
            ## SIP 1 and SIP 2 are replaced by only one SIP that matches the
            ## stars of the frame 2 onto the stars of the frame 1

            raise Exception('deprecated: must be replaced with a call to orb.utils.astrometry.fit_sip_from_points')

        else:
            # fit stars
            fit_results = image2.fit_stars(star_list2)

            fitted_star_nb = float(np.sum(~np.isnan(
                orb.utils.astrometry.df2list(fit_results)[:,0])))
            
            if (fitted_star_nb < ERROR_RATIO * MIN_STAR_NB):
                raise Exception("Not enough fitted stars in both cubes (%d%%). Alignment parameters might be wrong."%int(fitted_star_nb / MIN_STAR_NB * 100.))
                
            if (fitted_star_nb < WARNING_RATIO * MIN_STAR_NB):
                logging.warning("Poor ratio of fitted stars in both cubes (%d%%). Check alignment parameters."%int(fitted_star_nb / MIN_STAR_NB * 100.))

            
            err = fit_results['x_err'].values
            
        
        fwhm_arc2 = orb.utils.stats.robust_mean(
            orb.utils.stats.sigmacut(fit_results['fwhm_arc'].values))
        
        dx_fit = (star_list2[:,0]
                  - orb.utils.astrometry.df2list(fit_results)[:,0])
        dy_fit = (star_list2[:,1]
                  - orb.utils.astrometry.df2list(fit_results)[:,1])
        dr_fit = np.sqrt(dx_fit**2. + dy_fit**2.)
        final_err = np.median(orb.utils.stats.sigmacut(dr_fit))

        if not SKIP_CHECK:
            if final_err < self.arc2pix(WARNING_DIST):
                logging.info('Mean difference on star positions: {} pixels = {} arcsec'.format(final_err, self.pix2arc(final_err)))
            elif final_err < self.arc2pix(ERROR_DIST):
                logging.warning('Mean difference on star positions is bad: {} pixels = {} arcsec'.format(final_err, self.pix2arc(final_err)))
            else:
                raise Exception('Mean difference on star positions is too bad: {} pixels = {} arcsec'.format(final_err, self.pix2arc(final_err)))
        

        return {'coeffs':[coeffs.dx, coeffs.dy, coeffs.dr, coeffs.da, coeffs.db],
                'rc': coeffs.rc,
                'zoom_factor': coeffs.zoom,
                'sip1': self.get_wcs(),
                'sip2': image2.get_wcs(),
                'star_list1': star_list1,
                'star_list2': star_list2,
                'fwhm_arc1': fwhm_arc,
                'fwhm_arc2': fwhm_arc2}


    def transform(self, params, order=1):
        """Return a transformed image.

        :param params: A dictionary containing the keys 'coeffs'=[dx,
          dy, dr, da, db], 'rc', 'zoom_factor'. This is exactly the
          dictionary returned by self.compute_alignment_parameters(image2), with
          image2 the image it is aligned to. may
          optionally contain 'sip1' and 'sip2' where sip1 is the sip
          of the image to transform and sip2 is the sip of the image
          it is aligned to.

        :param order: Interpolation order (default 1)
        """
        keys = 'coeffs', 'rc', 'zoom_factor'
        sip1 = None
        sip2 = None
        if 'sip1' in params: sip1 = params['sip1']
        if 'sip2' in params: sip2 = params['sip2']
        
        if not isinstance(params, dict):
            raise TypeError('params must be a dict')
        for key in keys:
            if key not in params:
                raise TypeError('malformed params dict')

        wcsB = orb.utils.astrometry.transform_wcs(
            self.get_wcs(), params['coeffs'], params['rc'], params['zoom_factor'],
            sip=sip2)
        
        data_t = orb.utils.image.transform_frame(
            np.copy(self.data), 0, self.dimx, 0, self.dimy,
            params['coeffs'], params['rc'], params['zoom_factor'],
            order, sip_A=sip1, sip_B=sip2)

        out = self.copy()
        out.data = data_t
        out.set_wcs(wcsB)
        
        return out


    def compute_panstarrs_photometry(self, star_number=1000, max_xmatch_radius=10,
                                     max_roundness=0.5, eps=None, 
                                     modulated=False, calibrated=False):
        """Compare the photometry of the stars of the image with the Pan-STARRS
        catalog.

        :param star_number: (Optional) Number of stars to detect (default
          1000).

        :param max_xmatch_radius: (Optional) Maximum distance in pixels between a
          star and its counterpart in the catalog (default 10).

        :param max_roundness: (Optional) Maximum roundness of the stars, see
          :py:meth:`~orb.image.Image.detect_stars` (default 0.5).

        :param eps: (Optional) Flux correction factor or vector, see
          :py:meth:`orb.photometry.Photometry.compute_flambda` (default None).

        :param modulated: (Optional) If True, the modulation efficiency is taken
          into account (default False).

        :param calibrated: (Optional) If True, the image is considered to be
          already calibrated in erg/cm2/s/A (default False).

        :return: A pandas.DataFrame: fit results of the matched stars with their
          flux in erg/cm2/s/A (aperture_erg, flux_erg), their AB magnitude
          (aperture_mag, flux_mag) and their Pan-STARRS magnitudes (PS1_g, PS1_r,
          PS1_i, PS1_z, PS1_y).
        """

        STEP_NB = 200
        filter_file = orb.core.FilterFile(self.params.filter_name)
        
        # compute flambda
        if not calibrated:
            photom = orb.photometry.Photometry(
                self.params.filter_name, self.params.camera,
                airmass=self.params.airmass)
            cm1_axis = orb.utils.spectrum.create_cm1_axis(
                STEP_NB, self.params.step, self.params.order,
                orb.utils.spectrum.theta2corr(self.config['OFF_AXIS_ANGLE_CENTER']))
            flam = photom.compute_flambda(cm1_axis, modulated=modulated, eps=eps)
            flam_mean = flam.mean_in_filter() / STEP_NB
        
        # fit stars in image
        starlist, fwhm = self.detect_stars(
            min_star_number=star_number, saturation_threshold=1e99,
            max_roundness=max_roundness)
        starfit = self.fit_stars(starlist)

        # convert measured flux to AB magnitude
        
        if not calibrated:
            starfit['aperture_erg'] = starfit.aperture_flux  / self.params.EXPTIME / self.params.step_nb * flam_mean
        else:
            starfit['aperture_erg'] = starfit.aperture_flux
            
        starfit['aperture_mag'] = orb.utils.photometry.flambda2ABmag(
            starfit.aperture_erg.values,
            filter_file.get_mean_nm() * 10.)

        if not calibrated:
            starfit['flux_erg'] = starfit.flux  / self.params.EXPTIME / self.params.step_nb * flam_mean
        else:
            starfit['flux_erg'] = starfit.flux
            
        starfit['flux_mag'] = orb.utils.photometry.flambda2ABmag(
            starfit.flux_erg.values,
            filter_file.get_mean_nm() * 10.)
        
        # get catalogue
        cat = self.query_vizier(catalog='pan-starrs', as_pandas=True, max_stars=star_number*10)

        # cross-match
        cat['x'], cat['y'] = self.world2pix([cat['ra'], cat['dec']]).T
        xmatch_radius = np.full(len(starfit), np.nan)
        xmatch_index = np.zeros(len(starfit), dtype=int)
        for i in range(len(starfit)):
            try:
                r = (np.sqrt((cat.x.values - starfit.x.values[i])**2
                             + (cat.y.values - starfit.y.values[i])**2))
                xmatch_index[i] = np.nanargmin(r)
                xmatch_radius[i] = r[xmatch_index[i]]
            except ValueError: # all the distances are nans
                pass

        starfit['xmatch_radius'] = xmatch_radius
        starfit['xmatch_index'] = xmatch_index
        starfit = starfit[starfit['xmatch_radius'] < max_xmatch_radius]

        for ifilter_name in ['g', 'r', 'i', 'z', 'y']:
            starfit['PS1_{}'.format(ifilter_name)] = cat['{}mag'.format(ifilter_name)].values[starfit['xmatch_index'].values]
            
        return starfit
        
#################################################
#### CLASS StandardImage ########################
#################################################

class StandardImage(Image):
    """Image of a standard star, used to compute the flux calibration."""

    def __init__(self, data, **kwargs):
        """Init class. The header must contain the keywords OBJECT (name of the
        standard star), DATE-OBS, EXPTIME and AIRMASS.

        :param data: Image (2D array) or path to an image.

        :param kwargs: Kwargs of :py:class:`~orb.image.Image`.
        """

        Image.__init__(self, data, **kwargs)

        radec = self.find_object(is_standard=True, return_radec=True)
        self.params.reset('target_ra', radec[0])
        self.params.reset('target_dec', radec[1])
        self.target_ra = self.params.target_ra
        self.target_dec = self.params.target_dec
        self.params.reset('object_name', ''.join(
            self.params.OBJECT.strip().split()).upper())
        self.params.reset('exposure_time', self.params.EXPTIME) # must be forced
        self.params.reset('airmass', self.params.AIRMASS) # must be forced
        
        
    def compute_flux_correction_factor(self):
        """Compute the flux correction factor that can be used by
        orb.photometry.Photometry.get_flambda()

        :return: The ratio of the measured flux of the standard star over its
          simulated flux.
        """

        std_xy = self.find_object()
        logging.info('Object found at {}'.format(std_xy))
        try:
            orb.utils.validate.index(std_xy[0], 0, self.dimx, clip=False)
            orb.utils.validate.index(std_xy[1], 0, self.dimy, clip=False)
        except orb.utils.err.ValidationError:
            raise Exception('standard star not in the image, check image registration')

        star_list, fwhm = self.detect_stars(
            min_star_number=30, filter_background=True,
            max_roundness=0.6) # used to recompute fwhm properly
        
        std_fit = self.fit_stars([std_xy], aper_coeff=6)
        if std_fit is None:
            raise Exception('standard star could not be fitted, check image registration')
        
        std_flux_im = std_fit['aperture_flux'].values[0] / self.params.exposure_time

        std = orb.photometry.Standard(self.params.object_name,
                                      instrument=self.instrument)

        ff = orb.core.FilterFile(self.params.filter_name)
        cm1_axis = orb.core.Axis(orb.utils.spectrum.create_cm1_axis(
            1000, ff.params.step, ff.params.order,
            corr=orb.utils.spectrum.theta2corr(
                self.config.OFF_AXIS_ANGLE_CENTER)))

        logging.info('correction factor computed from an image from camera {}'.format(self.params.camera))
        std_flux_sim = std.simulate_measured_flux(
            self.params.filter_name, cm1_axis,
            camera_index=self.params.camera,
            modulated=False, airmass=self.params.airmass) 

        eps_mean = std_flux_im / np.nansum(std_flux_sim.data)
        return eps_mean

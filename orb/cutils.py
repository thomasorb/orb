#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: cutils.py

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
Former module of compiled functions.

The functions now live in the modules of :py:mod:`orb.utils` they are
related to. They are written in Python and compiled with Numba_ when it is
needed. This module only gives access to them with their former names, so
that the scripts using it still work. Please do not use it in new code.

.. _Numba: https://numba.pydata.org/
"""

import math
import numpy as np

import orb.utils.astrometry
import orb.utils.fft
import orb.utils.image
import orb.utils.spectrum
import orb.utils.stats
import orb.utils.vector

from orb.utils.astrometry import (
    brute_photometry, gaussian_array2d, moffat_array2d, multi_fit_stars,
    surface_value)

from orb.utils.fft import indft, interf_mean_energy, spectrum_mean_energy

from orb.utils.image import (
    check_cosmic_rays_neighbourhood, create_transform_maps,
    detect_cosmic_rays, gaussian_kernel, get_box_coords,
    low_pass_image_filter, master_combine, sip_im2pix, sip_pix2im,
    transform_A_to_B, transform_B_to_A, unbin_image)
from orb.utils.image import subtract_local_background as filter_background

from orb.utils.spectrum import (
    gaussian1d, get_cm1_axis_max, get_cm1_axis_min, get_cm1_axis_step,
    get_nm_axis_max, get_nm_axis_min, get_nm_axis_step, sinc1d)

from orb.utils.stats import meansigcut2d, part_value


def radians(deg):
    """Convert degrees to radians

    :param deg: Angle in degrees

    :return: Angle in radians
    """
    return math.radians(deg)

def robust_average(x, w):
    """See :py:func:`orb.utils.stats.robust_average`"""
    return orb.utils.stats.robust_average(x, w)

def robust_mean(x):
    """See :py:func:`orb.utils.stats.robust_mean`"""
    return orb.utils.stats.robust_mean(x, warn=False)

def robust_median(x):
    """See :py:func:`orb.utils.stats.robust_median`"""
    return orb.utils.stats.robust_median(x, warn=False)

def robust_std(x):
    """See :py:func:`orb.utils.stats.robust_std`"""
    return orb.utils.stats.robust_std(x, warn=False)

def robust_sum(x):
    """See :py:func:`orb.utils.stats.robust_sum`"""
    return orb.utils.stats.robust_sum(x, warn=False)

def sigmacut(x, central_value, use_central_value, sigma, min_values,
             return_index_list=False):
    """See :py:func:`orb.utils.stats.sigmacut`"""
    return orb.utils.stats._sigmacut(
        np.asarray(x, dtype=float), sigma, min_values,
        central_value=central_value if use_central_value else None,
        return_index_list=return_index_list)

def fft_filter(a, cutoff, width, lowpass):
    """See :py:func:`orb.utils.vector.fft_filter`"""
    return orb.utils.vector.fft_filter(
        a, cutoff, width_coeff=width,
        filter_type='low_pass' if lowpass else 'high_pass')

def mean2d(box):
    """Return the mean of a 2d box (NaNs are skipped)

    :param box: 2d array
    """
    return np.nanmean(box)


##################################################
#### FUNCTIONS WHICH ARE NOT USED BY ORB #########
##################################################

def median2d(box):
    """Return the median of a 2d box (NaNs are skipped). If the number of
    values is even the upper one of the two central values is returned.

    :param box: 2d array
    """
    values = np.sort(box[~np.isnan(box)])
    return values[values.size // 2] if values.size > 0 else np.nan

def sigmaclip(x, sigma, min_values):
    """Return a sorted distribution after a sigma clipping rejection of
    the too deviant values. The minimum and the maximum are not used to
    compute the first median and the first standard deviation.

    :param x: The distribution to sigmaclip

    :param sigma: Number of sigma above which values are considered as
      deviant

    :param min_values: Minimum number of values to return
    """
    x = np.sort(x[~np.isnan(x)])
    center, std = np.median(x[1:-1]), np.std(x[1:-1])
    while True:
        new_x = x[(x > center - sigma * std) & (x < center + sigma * std)]
        if new_x.size == x.size or new_x.size <= min_values:
            return new_x
        x = new_x
        center, std = np.median(x), np.std(x)

def dft(a, x):
    """Discret Fourier Transform of a real vector at any position. See

    :py:func:`orb.utils.fft.indft` for the inverse transform.

    :param a: regularly sampled interferogram.

    :param x: positions of the spectrum samples. If x =
      range(size(a)), this function is equivalent to an fft. Note that
      the fft is of course much faster to compute. This vector may
      have any length.

    :return: Complex spectrum (same size as x)
    """
    return orb.utils.fft._dft(np.ascontiguousarray(a, dtype=float),
                              np.ascontiguousarray(x, dtype=float), -1.)

def complex_dft(a, x):
    """Same as :py:func:`~dft` for a complex vector

    :param a: Complex vector
    :param x: Positions of the output samples

    :return: Complex vector (same size as x)
    """
    angle = -2j * math.pi * np.outer(x, np.arange(a.size)) / a.size
    return np.dot(np.exp(angle), a)

def nanbin_image(im, binning):
    """Mean image binning robust to NaNs. Unlike

    :py:func:`orb.utils.image.nanbin_image` (mean of the means of the
    columns), all the valid pixels of a bin have the same weight.

    :param im: Image to bin

    :param binning: Binning factor (must be an integer)

    :return: Binned image
    """
    dimx, dimy = im.shape[0] // binning, im.shape[1] // binning
    boxes = im[:dimx * binning, :dimy * binning].reshape(
        (dimx, binning, dimy, binning))
    return np.nanmean(boxes.swapaxes(1, 2).reshape((dimx, dimy, -1)), axis=2)

def fast_gaussian_kernel(deg):
    """Return a fast gaussian kernel: the value of each pixel is just the
    value of the gaussian at the center of the pixel. It is not
    normalized.

    :param deg: The degree of the kernel. Must be an integer >= 0. The
      size of the kernel is 2 * deg + 1
    """
    if deg < 0: raise ValueError('deg must be >= 0')
    if deg == 0: return np.ones((1, 1), dtype=float)
    return gaussian_array2d(
        0., 1., deg, deg, deg * math.sqrt(2. * math.log(2.)),
        2 * deg + 1, 2 * deg + 1)

def point_inside_polygon(x, y, poly):
    """Determine if a point is inside a given polygon or not.

    :param x: X position of the point

    :param y: Y position of the point

    :param poly: Polygon, a list of (x,y) pairs.

    :return: True if the point is inside the polygon
    """
    inside = False
    p1x, p1y = poly[-1]
    for p2x, p2y in poly:
        # does the horizontal line on the right of the point cross the side ?
        if (min(p1y, p2y) < y <= max(p1y, p2y)
            and x <= (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x):
            inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def map_me(frame):
    """Create a map of the modulation efficiency from a laser frame.

    The more fringes the best are the results.

    :param frame: laser frame.

    :return: Map of the modulation efficiency. It is estimated between two
      successive extrema along the second axis.
    """
    me = np.full_like(frame, np.nan)
    for ii in range(frame.shape[0]):
        icol = frame[ii,:]
        diff = np.diff(np.sign(np.gradient(icol)))
        diff[np.isnan(diff)] = 0
        extrema = np.append(np.nonzero(diff)[0], icol.size - 1)
        for imin, imax in zip(extrema[:-1], extrema[1:]):
            vmin = np.nanmin(icol[imin:imax])
            vmax = np.nanmax(icol[imin:imax])
            if vmax != 0.:
                me[ii, imin:imax] = (vmax - vmin) / vmax
    return me

def fast_w2pix(w, axis_min, axis_step):
    """Conversion of wavelength/wavenumber to pixel, see
    :py:func:`orb.utils.spectrum.fast_w2pix`"""
    return np.abs(w - axis_min) / axis_step

def fast_pix2w(pix, axis_min, axis_step):
    """Conversion of pixel to wavelength/wavenumber, see
    :py:func:`orb.utils.spectrum.fast_pix2w`"""
    return pix * axis_step + axis_min

def im2rgba(im, mpl_colorbar, vmin, vmax, xmin, xmax, ymin, ymax,
            computed_pixels, last_arr8, res=1000):
    """Compute RGBA from image given a matplotlib colorbar instance.

    :param im: Image
    :param mpl_colorbar: A matplotlib colorbar instance
    :param vmin: min value of the colorbar
    :param vmax: max value of the colorbar
    :param xmin: min x index of the region to compute
    :param xmax: max x index of the region to compute
    :param ymin: min y index of the region to compute
    :param ymax: max y index of the region to compute
    :param computed_pixels: Array giving the already computed pixels
    :param last_arr8: If not None, last computed array (it is modified).
    :param res: (Optional) Lookup table resolution (default 1000)

    :return: RGBA array of shape (dimy, dimx, 4) (8 bits unsigned integers). NaNs are white.
    """
    color_mapper = mpl_colorbar.to_rgba(
        np.linspace(vmin, vmax, res), alpha=None, bytes=True)
    if last_arr8 is None:
        arr8 = np.full((im.shape[1], im.shape[0], 4), 255, dtype=np.uint8)
    else:
        arr8 = last_arr8

    x, y = np.nonzero(computed_pixels[xmin:xmax, ymin:ymax] < 1)
    x, y = x + xmin, y + ymin
    values = im[x, y]
    nans = np.isnan(values)
    index = np.clip((np.where(nans, vmin, values) - vmin) / (vmax - vmin),
                    0, 1) * (res - 1)
    colors = color_mapper[index.astype(int), :3]
    colors[nans] = 255
    arr8[y, x, :3] = colors
    return arr8

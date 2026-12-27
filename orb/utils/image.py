#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: image.py

"""Image processing functions: boxes and binning, combination of frames,
cosmic rays, geometrical transformation between two cameras, fit of phase
maps and calibration laser maps.
"""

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

import logging
import math
import numba
import numpy as np
import scipy
import warnings
from scipy import interpolate, optimize, ndimage, signal

import orb.utils.validate
import orb.utils.stats
import orb.utils.vector
import orb.utils.parallel
import orb.utils.io
import orb.utils.fft

import orb.ext.zern

##################################################
#### COMPILED FUNCTIONS ##########################
##################################################

@numba.njit(cache=True)
def _get_box_coords(ix, iy, box_size, x_lim_min, x_lim_max,
                    y_lim_min, y_lim_max):
    """Compiled core of :py:meth:`~get_box_coords` (same parameters, all of
    them integers).

    :return: x_min, x_max, y_min, y_max
    """
    half_size = box_size // 2
    x_min = max(ix - half_size, x_lim_min)
    x_max = min(ix + half_size + 1, x_lim_max)
    y_min = max(iy - half_size, y_lim_min)
    y_max = min(iy + half_size + 1, y_lim_max)
    if x_max - x_min < 1: x_max = x_min + 1
    if y_max - y_min < 1: y_max = y_min + 1
    return x_min, x_max, y_min, y_max

@numba.njit(cache=True, error_model="numpy")
def _transform_A_to_B(x, y, dx, dy, dr, da, db, xrc, yrc, zx, zy):
    """Compiled core of :py:meth:`~transform_A_to_B` (dr, da and db in
    radians)

    :return: Transformed position (x, y). See :py:meth:`~transform_A_to_B` for
      the definition of the parameters.
    """
    x = x / math.cos(da) / zx - dx
    y = y / math.cos(db) / zy - dy
    return ((x - xrc) * math.cos(-dr) - (y - yrc) * math.sin(-dr) + xrc,
            (y - yrc) * math.cos(-dr) + (x - xrc) * math.sin(-dr) + yrc)

@numba.njit(cache=True, error_model="numpy")
def _transform_maps_A_to_B(x_map, y_map, dx, dy, dr, da, db, xrc, yrc,
                           zx, zy):
    """Apply :py:meth:`~_transform_A_to_B` on two maps of positions, in
    place.

    :param x_map: Map of the X positions (modified in place)
    :param y_map: Map of the Y positions (modified in place)

    .. note:: See :py:meth:`~transform_A_to_B` for the definition of the other parameters.
    """
    for ii in range(x_map.shape[0]):
        for ij in range(x_map.shape[1]):
            x_map[ii,ij], y_map[ii,ij] = _transform_A_to_B(
                x_map[ii,ij], y_map[ii,ij],
                dx, dy, dr, da, db, xrc, yrc, zx, zy)

@numba.njit(cache=True)
def _unbin_image(im, nx, ny):
    """Compiled core of :py:meth:`~unbin_image`

    :param im: Image to unbin (array of floats)
    :param nx: X dimension of the unbinned image
    :param ny: Y dimension of the unbinned image

    :return: Unbinned image (NaN where the bilinear interpolation is not possible).
    """
    out = np.full((nx, ny), np.nan)
    dimx, dimy = im.shape
    binx = nx // dimx
    biny = ny // dimy
    for ii in range(dimx * binx):
        # # position in the binned image, the value of a bin being that of its
        # # center
        x = (ii - (binx / 2. - 0.5)) / binx
        x1 = int(x)
        if x < 0. or x1 + 1 >= dimx: continue
        for ij in range(dimy * biny):
            y = (ij - (biny / 2. - 0.5)) / biny
            y1 = int(y)
            if y < 0. or y1 + 1 >= dimy: continue
            out[ii,ij] = (im[x1, y1] * (x1 + 1 - x) * (y1 + 1 - y)
                          + im[x1 + 1, y1] * (x - x1) * (y1 + 1 - y)
                          + im[x1, y1 + 1] * (x1 + 1 - x) * (y - y1)
                          + im[x1 + 1, y1 + 1] * (x - x1) * (y - y1))
    return out

@numba.njit(cache=True)
def _subtract_local_background(frame, box_size, back_size):
    """Compiled core of :py:meth:`~subtract_local_background`

    :param frame: Frame to filter (array of floats)
    :param box_size: Size of the box used to compute the mean
    :param back_size: Size of the box used to compute the background

    :return: Filtered frame.
    """
    dimx, dimy = frame.shape
    out = np.empty_like(frame)
    values = np.empty((min(back_size + 1, dimx) * min(back_size + 1, dimy)))
    for ii in range(dimx):
        for ij in range(dimy):
            x_min, x_max, y_min, y_max = _get_box_coords(
                ii, ij, box_size, 0, dimx, 0, dimy)
            total = 0.
            nb = 0
            for ik in range(x_min, x_max):
                for il in range(y_min, y_max):
                    if not np.isnan(frame[ik, il]):
                        total += frame[ik, il]
                        nb += 1
            mean_box = total / nb if nb > 0 else np.nan

            # median of the background pixels around the box
            xb_min, xb_max, yb_min, yb_max = _get_box_coords(
                ii, ij, back_size, 0, dimx, 0, dimy)
            nb = 0
            for ik in range(xb_min, xb_max):
                for il in range(yb_min, yb_max):
                    if (x_min <= ik < x_max) and (y_min <= il < y_max):
                        continue
                    if not np.isnan(frame[ik, il]):
                        values[nb] = frame[ik, il]
                        nb += 1
            if nb > 0:
                median_back = np.partition(values[:nb], nb // 2)[nb // 2]
            else:
                median_back = np.nan
            # single precision is enough
            out[ii,ij] = np.float32(mean_box) - np.float32(median_back)
    return out

@numba.njit(cache=True)
def _get_cosmic_ray_threshold(frame, ix, iy, box_size, detect_coeff):
    """Return the level above which a pixel is considered as a cosmic
    ray: median + detect_coeff * std of the box around the pixel.

    :param frame: Image
    :param ix: X position of the pixel

    :param iy: Y position of the pixel

    :param box_size: Size of the box around the pixel

    :param detect_coeff: Number of standard deviations above the median

    :return: threshold, x_min, x_max, y_min, y_max. The threshold is
      NaN if it cannot be computed (box on the border of the frame or
      filled with NaNs).
    """
    x_min, x_max, y_min, y_max = _get_box_coords(
        ix, iy, box_size, 0, frame.shape[0], 0, frame.shape[1])
    threshold = np.nan
    if x_max - x_min == box_size and y_max - y_min == box_size:
        # copied as an array of float64
        box = np.empty(box_size * box_size)
        ik = 0
        for ii in range(x_min, x_max):
            for ij in range(y_min, y_max):
                box[ik] = frame[ii, ij]
                ik += 1
        # note: median and std are NaN if all the values are NaN
        threshold = np.nanmedian(box) + detect_coeff * np.nanstd(box)
    return threshold, x_min, x_max, y_min, y_max

@numba.njit(cache=True)
def _detect_cosmic_rays(frame, workframe, crx, cry, box_size, detect_coeff,
                        cr_map):
    """Compiled core of :py:meth:`~detect_cosmic_rays`.

    :param frame: Image where the pixels are tested

    :param workframe: Image used to compute the threshold

    :param crx: X positions of the tested pixels

    :param cry: Y positions of the tested pixels

    :param box_size: Size of the box around each pixel

    :param detect_coeff: Number of standard deviations above the median

    :param cr_map: Map of the cosmic rays, set to 1 at the position of the
      detected ones (modified in place).
    """
    for icr in range(crx.size):
        threshold = _get_cosmic_ray_threshold(
            workframe, crx[icr], cry[icr], box_size, detect_coeff)[0]
        if frame[crx[icr], cry[icr]] > threshold:
            cr_map[crx[icr], cry[icr]] = 1

@numba.njit(cache=True)
def _check_cosmic_rays_neighbourhood(frame, workframe, crx, cry, box_size,
                                     detect_coeff, cr_map):
    """Compiled core of :py:meth:`~check_cosmic_rays_neighbourhood`.

    :param frame: Image where the pixels are tested

    :param workframe: Image used to compute the threshold

    :param crx: X positions of the known cosmic rays

    :param cry: Y positions of the known cosmic rays

    :param box_size: Size of the box around each cosmic ray, where all the
      pixels are tested.

    :param detect_coeff: Number of standard deviations above the median

    :param cr_map: Map of the cosmic rays, set to 1 at the position of the
      detected ones (modified in place).
    """
    for icr in range(crx.size):
        threshold, x_min, x_max, y_min, y_max = _get_cosmic_ray_threshold(
            workframe, crx[icr], cry[icr], box_size, detect_coeff)
        for ii in range(x_min, x_max):
            for ij in range(y_min, y_max):
                if frame[ii, ij] > threshold:
                    cr_map[ii, ij] = 1

##################################################
#### FUNCTIONS ###################################
##################################################

def correct_cosmic_rays(frame, cr_map):
    """correct cosmic rays in an image

    CRs are replaced by a weighted average of the neighbouring
    region. Weights are calculated from a 2d gaussian kernel.

    :param frame: image

    :param cr_map: cosmic ray map (1 = CR, 0 = NO_CR). must be of
      boolean type.

    :return: The corrected image. Note that frame is modified in place.
    """
    MEDIAN_DEG = 2
    x_range = list(range(MEDIAN_DEG, int(frame.shape[0] - MEDIAN_DEG - 1)))
    y_range = list(range(MEDIAN_DEG, int(frame.shape[1] - MEDIAN_DEG - 1)))
    x_min = np.min(x_range)
    x_max = np.max(x_range) + 1
    y_min = np.min(y_range)
    y_max = np.max(y_range) + 1

    
    orb.utils.validate.is_2darray(frame, object_name='frame')
    orb.utils.validate.is_2darray(cr_map, object_name='cr_map')
    if frame.shape != cr_map.shape:
        raise TypeError('frame and cr_map should have same shape')
    if cr_map.dtype != bool:
        raise TypeError('cr_map must be of boolean type')
    
    bad_pixels = np.nonzero(cr_map)
    
    for ibp in range(len(bad_pixels[0])):
        ix = bad_pixels[0][ibp]
        iy = bad_pixels[1][ibp]
        if (ix < x_max and iy < y_max
            and ix >= x_min and iy >= y_min):
            (med_x_min, med_x_max,
             med_y_min, med_y_max) = orb.utils.image.get_box_coords(
                ix, iy, MEDIAN_DEG*2+1,
                x_min, x_max, y_min, y_max)
            box = frame[med_x_min:med_x_max,
                        med_y_min:med_y_max]

            # definition of the kernel. It must be
            # adjusted to the real box
            ker = gaussian_kernel(MEDIAN_DEG)
            if (box.shape[0] != MEDIAN_DEG*2+1
                or box.shape[1] != MEDIAN_DEG*2+1):
                if ix - med_x_min != MEDIAN_DEG:
                    ker = ker[MEDIAN_DEG - (ix - med_x_min):,:]
                if iy - med_y_min != MEDIAN_DEG:
                    ker = ker[:,MEDIAN_DEG - (iy - med_y_min):]
                if med_x_max - ix != MEDIAN_DEG + 1:
                    ker = ker[:- (MEDIAN_DEG + 1
                                  - (med_x_max - ix)),:]
                if med_y_max - iy != MEDIAN_DEG + 1:
                    ker = ker[:,:- (MEDIAN_DEG + 1
                                    - (med_y_max - iy))]

            # cosmic rays are removed from the
            # weighted average (their weight is set to
            # 0)
            ker *=  1 - cr_map[med_x_min:med_x_max,
                               med_y_min:med_y_max]

            # pixel is replaced by the weighted average
            if np.sum(ker) != 0:
                frame[ix, iy] = np.sum(box * ker)/np.sum(ker)
            else:
                # if no good pixel around can be found
                # the pixel is replaced by the median
                # of the whole box
                frame[ix, iy] = np.median(box)
                
    return frame

def compute_binning(image_shape, detector_shape):
    """Return binning along both axis given the image shape and the
    detector shape.

    :param image_shape: Tuple [x,y] giving the image shape
    
    :param detector_shape: Tuple [x,y] giving the detector shape
      (i.e. maximum numbers of pixels along the x and y axis.)
    """
    binning = np.floor(
        np.array(detector_shape, dtype=float)
        / np.array(image_shape, dtype=float)).astype(int)
    if np.all(binning > 0): return binning
    else: raise Exception('Bad binning value (must be > 0)')


def pp_create_master_frame(frames, combine='average', reject='avsigclip',
                           sigma=3., ncpus=0):
    """Run a parallelized version of :py:meth:`utils.create_master_frame`.

    Use it only for big data set because it can be much slower for a
    small data set (< 500 x 500 x 10).

    :param frames: Frames to combine.

    :param reject: (Optional) Rejection operation. Can be 'sigclip',
      'minmax', 'avsigclip' (default 'avsigclip')

    :param combine: (Optional) Combining operation. Can be
      'average' or 'median' (default 'average')

    :param sigma: (Optional) Sigma factor for pixel rejection
      (default 3.).

    :param ncpus: (Optional) Number of processes. If 0, all the available
      cores are used (default 0).

    .. seealso:: :py:meth:`utils.create_master_frame`

    :return: Master frame
    """
    job_server, ncpus = orb.utils.parallel.init_pp_server(ncpus=ncpus)
    divs = np.linspace(0, frames.shape[0], ncpus + 1).astype(int)
    result = np.empty((frames.shape[0], frames.shape[1]), dtype=float)
    
    frames = check_frames(frames)
    
    jobs = [(ijob, job_server.submit(
        create_master_frame, 
        args=(frames[divs[ijob]:divs[ijob+1],:,:],
              combine, reject, sigma, True, False),
        modules=("import logging",
                 "import numpy as np",
                 "import orb.utils.stats",
                 "import warnings")))
            for ijob in range(ncpus)]
    
    for ijob, job in jobs:
        result[divs[ijob]:divs[ijob+1],:] = job()
        
    orb.utils.parallel.close_pp_server(job_server)
    return result


def check_frames(frames, sigma_reject=2.5):
    """Check and reject deviating frames based on their median level.

    Frames with a too deviant median level are discarded. This
    function is used by :py:meth:`utils.create_master_frame`.

    :param frames: Set of frames to check

    :param sigma_reject: (Optional) Rejection coefficient (default 2.5)

    :return: Set of frames without the rejected ones.

    .. note:: Only the frames which are too bright are rejected.
    """
    z_median = np.array([np.nanmedian(frames[:,:,iframe])
                         for iframe in range(frames.shape[2])])
    z_median_cut = orb.utils.stats.sigmacut(
        z_median, sigma=sigma_reject)
    bad_frames = (z_median > (orb.utils.stats.robust_median(z_median_cut)
                         + sigma_reject * orb.utils.stats.robust_std(
                                  z_median_cut)))
    if np.any(bad_frames):
        logging.warning('Some frames (%d) appear to be much different from the others. They have been removed before being combined. Please check the frames.'%np.sum(bad_frames))
        logging.info('Median levels: %s'%str(z_median))
        logging.info('Rejected: %s'%str(bad_frames))
        frames = np.dstack([frames[:,:,iframe]
                            for iframe in range(frames.shape[2])
                            if not bad_frames[iframe]])
    return frames
        

def create_master_frame(frames, combine='average', reject='avsigclip',
                        sigma=3., silent=False, check=True):
    """Create a master frame from a set a frames.

    This method has been inspired by the **IRAF** function
    combine.

    :param frames: Frames to combine.

    :param reject: (Optional) Rejection operation. Can be 'sigclip',
      'minmax', 'avsigclip' (default 'avsigclip')

    :param combine: (Optional) Combining operation. Can be
      'average' or 'median' (default 'average')

    :param sigma: (Optional) Sigma factor for pixel rejection
      (default 3.).

    :param silent: (Optional) If True no information message are
      displayed.

    :param check: (Optional) If True deviating frames are rejected
      before combination (default True).

    .. note:: Rejection operations:

      * **sigclip**: A Sigma Clipping algorithm is applied for
        each pixel. Min and max values are rejected to estimate
        the mean and the standard deviation at each pixel. Then
        all values over (median + sigma * std) or below (median -
        sigma * std) are rejected. Those steps are repeated (this
        time not excluding the extreme values) while no other
        value is rejected or the minimum number of values to keep
        is reached. Work best with at least 10 frames.

      * **avsigclip**: Average Sigma Clipping algorithm is the
        same as Sigma Clipping algorithm but the standard
        deviation at each pixel is estimated using an averaged
        value of the std over the lines. This work best than sigma
        clipping for a small number of frames. This algorithm is a
        little more time consuming than the others. Works best with
        at least 5 frames.

      * **minmax**: Minimum and maximum values at each pixel are
        rejected.

    .. warning:: No rejection operation can be performed with less
      than 3 frames.

    :return: Master frame
    """
    warnings.simplefilter('ignore', RuntimeWarning)
    
    NKEEP = 2 # Minimum number of values to keep for each pixel

    frames = np.array(frames)

    if len(frames.shape) == 2: # only one image
        if not silent: logging.warning("Only one image to create a master frame. No combining method can be used.")
        return frames

    if frames.shape[2] < 3:
        if frames.shape[2] == 1:
            logging.warning("Only one image to create a master frame. No combining method can be used.")
            return np.squeeze(frames)
        
        if not silent: logging.warning("Not enough frames to use a rejection method (%d < 3)"%frames.shape[2])

        if combine == 'average':
            return np.nanmean(frames, axis=2)
        else:
            return np.nanmedian(frames, axis=2)
        
    if reject not in ['sigclip', 'minmax', 'avsigclip']:
        raise Exception("Rejection operation must be 'sigclip', 'minmax' or 'avsigclip'")
    if combine not in ['median', 'average']:
        raise Exception("Combining operation must be 'average' or 'median'")

    if not silent: logging.info("Rejection operation: %s"%reject)
    if not silent: logging.info("Combining operation: %s"%combine)

    if reject == 'avsigclip':
        reject_mode = 0
    if reject == 'sigclip':
        reject_mode = 1
    if reject == 'minmax':
        reject_mode = 2
        
    if combine == 'average':
        combine_mode = 0
    if combine == 'median':
        combine_mode = 1

    if check:
        frames = check_frames(frames)
    
    master, reject_count_frame, std_frame = master_combine(
        frames, sigma, NKEEP, combine_mode, reject_mode, return_std_frame=True)

    if reject in ['sigclip', 'avsigclip']:
        if not silent: logging.info("Maximum number of rejected pixels: %d"%np.max(reject_count_frame))
        if not silent: logging.info("Mean number of rejected pixels: %f"%np.mean(reject_count_frame))

    logging.info("median std of combined frames: {}".format(
        orb.utils.stats.robust_median(std_frame)))
    
    return master


def master_combine(frames, sigma, nkeep, combine_mode, reject_mode,
                   return_std_frame=False):
    """Create a master frame from a set a frames.

    This method has been inspired by the **IRAF** function
    combine.

    :param frames: Frames to be combined.

    :param sigma: Sigma factor for pixel rejection.

    :param nkeep: Minimum number of values to keep before
      combining operation

    :param combine_mode: 0, mean ; 1, median.

    :param reject_mode: 0, avsigclip ; 1, sigclip ; 2, minmax.

    :param return_std_frame: If True, the std frame is also returned
      (default False).

    .. note:: Rejection operations:

      * **sigclip**: A Sigma Clipping algorithm is applied for
        each pixel. Min and max values are rejected to estimate
        the mean and the standard deviation at each pixel. Then
        all values over (median + sigma * std) or below (median -
        sigma * std) are rejected. Those steps are repeated (this
        time not excluding the extreme values) while no other
        value is rejected or the minimum number of values to keep
        is reached. Work best with at least 10 frames.

      * **avsigclip**: Average Sigma Clipping algorithm is the
        same as Sigma Clipping algorithm but the standard
        deviation at each pixel is estimated using an averaged
        value of the std over the lines. This work best than sigma
        clipping for a small number of frames. This algorithm is a
        little more time consuming than the others. Works best with
        at least 5 frames.

      * **minmax**: Minimum and maximum values at each pixel are
        rejected.

    .. warning:: No rejection operation can be performed with less
      than 3 frames.

    :return: A tuple (master frame, map of the number of rejected values[, map
      of the standard deviation of the combined values]).
    """
    dimx, dimy, dimz = frames.shape
    if dimz < 3: raise Exception('There must be more than 2 frames to combine')
    if reject_mode not in (0, 1, 2):
        raise Exception('Bad rejection mode. Must be 0, 1 or 2.')
    if combine_mode not in (0, 1):
        raise Exception('Bad combining mode. Must be 0 or 1')

    rejects2d = np.zeros((dimx, dimy), dtype=np.uint8)

    # # values are sorted along the 3rd axis (NaNs are placed at the end), so that
    # # the extreme values of each pixel are the first and the last ones
    frames = np.sort(np.asarray(frames, dtype=float), axis=2)

    ## Rejection
    # minmax
    if reject_mode == 2:
        frames = frames[:,:,1:-1]
        rejects2d.fill(2)

    # sigclip or avsigclip
    else:
        # # first estimate of the mean and std without the extreme values
        mean2d = np.nanmean(frames[:,:,1:-1], axis=2)
        std2d = np.nanstd(frames[:,:,1:-1], axis=2)
        while True:
            # # avsigclip: the std is supposed to be proportional to the square root of
            # # the mean (photon noise) with a coefficient which is averaged over the line
            if reject_mode == 0:
                sqrtmean2d = np.sqrt(np.abs(mean2d))
                sqrtmean2d[mean2d == 0] = np.nan
                std2d = (sqrtmean2d.T
                         * np.nanmean(std2d / sqrtmean2d, axis=1)).T

            framesdiff = np.abs(frames - mean2d[:,:,np.newaxis])
            max2d = np.nanmax(framesdiff, axis=2)

            # all-NaN slices cannot be rejected, their values are set to
            # 0 to avoid a ValueError in nanargmax
            nans = np.isnan(max2d)
            framesdiff[nans] = 0.
            max2d[nans] = std2d[nans] * sigma * 2

            mask2d = np.nonzero(np.logical_and(max2d > std2d * sigma,
                                               rejects2d < dimz - nkeep))
            if mask2d[0].size == 0:
                break
            frames[mask2d[0], mask2d[1],
                   np.nanargmax(framesdiff, axis=2)[mask2d]] = np.nan
            rejects2d[mask2d] += 1
            mean2d = np.nanmean(frames, axis=2)
            std2d = np.nanstd(frames, axis=2)

    ## Combination
    if combine_mode == 0:
        result = np.nanmean(frames, axis=2)
    else:
        result = np.nanmedian(frames, axis=2)

    if return_std_frame:
        return result, rejects2d, np.nanstd(frames, axis=2)
    return result, rejects2d


def get_box_coords(ix, iy, box_size,
                   x_lim_min, x_lim_max,
                   y_lim_min, y_lim_max):
    """Return the coordinates of a box given the center of the box,
    its size and the limits of the range along x and y axes.

    :param ix: center of the box along x axis
    :param iy: center of the box along y axis
    
    :param box_size: Size of the box. The final size of the box will
      generally be the same if box_size is odd. Note that the final
      size of the box cannot be guaranteed.

    :param x_lim_min: Minimum limit of the range along x.
    :param x_lim_max: Maximum limit of the range along x.
    :param y_lim_min: Minimum limit of the range along y.
    :param y_lim_max: Maximum limit of the range along y.

    :return: x_min, x_max, y_min, y_max
    """
    return _get_box_coords(int(ix), int(iy), int(box_size),
                           int(x_lim_min), int(x_lim_max),
                           int(y_lim_min), int(y_lim_max))


def correct_map2d(map2d, bad_value=np.nan):
    """Correct a map of values by interpolation along columns.

    The bad value must be specified.

    :param map2d: The map to correct

    :param bad_value: (Optional) Value considered as bad (default
      np.nan).

    :return: Corrected map. Columns with less than 25% of valid values are set to NaN.
    """
    map2d = np.copy(np.array(map2d).astype(float))
    if bad_value != np.nan:
        map2d[np.nonzero(map2d == bad_value)] = np.nan

    for icol in range(map2d.shape[1]):
        column = np.copy(map2d[:,icol])
        good_vals = np.nonzero(~np.isnan(column))[0]
        bad_vals = np.nonzero(np.isnan(column))[0]
        if len(good_vals) > 0.25 * np.size(column):
            interp = interpolate.UnivariateSpline(
                good_vals, column[good_vals], k=5)
            column[bad_vals] = interp(bad_vals)
            map2d[:,icol] = np.copy(column)
        else:
            map2d[:,icol] = np.nan
        
    return map2d

def polar_map2d(f, n, corner=False, circle=True):
    """Map a function over a square matrix in polar coordinates. The
    origin is placed at the center of the map by default.

    :param f: The function to map.

    :param n: Matrix size. Can be a couple of integers (nx, ny).

    :param corner: (Optional) If True, the origin of the coordinates
      becomes the corner (0,0) of the map (default False)

    :param circle: (Optional) If False and if the matrix is not
      squared, the coordinates are those of an ellipsis of the same
      shape as the matrix (default True).

    :return: 2d array. f is called once per row of the matrix with the vector of
      the radii of the row.
    """
    if np.size(n) == 2:
        nx = n[0]
        ny = n[1]
        n = max(nx, ny)
    else:
        nx = n
        ny = n
    hdimx = nx/2. - 0.5
    hdimy = ny/2. - 0.5
    if not corner:
        X,Y = np.mgrid[-hdimx:hdimx+1, -hdimy:hdimy+1]
    else:
        X,Y = np.mgrid[0:nx, 0:ny]
    if circle:
        R = np.sqrt(X**2+Y**2)
    else:
        R = np.sqrt((X/(float(nx)/n))**2+(Y/(float(ny)/n))**2)
    return np.array(list(map(f,R)))


def correct_hot_pixels(im, hp_map, box_size=3, std_filter_coeff=1.5):
    """Correct hot pixels in an image given a map of their position.

    The algorithm used replaces a hot pixel value by the median of the
    pixels in a box around it. Pixels values which are not too much
    different from the values around are not modified.

    :param im: Image to correct

    :param hp_map: Hot pixels map (1 for hot pixels, 0 for normal
      pixel)

    :param box_size: (Optional) Size of the correction box (default
      3).

    :param std_filter_coeff: (Optional) Coefficient on the std used to
      check if the value of a hot pixel must be changed (default 1.5).

    :return: The corrected image. Note that im is modified in place.
    """
    im_temp = np.copy(im)
    hp_list = np.nonzero(hp_map)
    
    for i in range(len(hp_list[0])):
        ix, iy = hp_list[0][i], hp_list[1][i]
        x_min, x_max, y_min, y_max = get_box_coords(ix, iy, box_size,
                                    0, im.shape[0], 0, im.shape[1])
        im_temp[ix,iy] = np.nan
        box = im_temp[x_min:x_max,y_min:y_max]
        std = orb.utils.stats.robust_std(box)
        med = orb.utils.stats.robust_median(box)
        if (im[ix,iy] > med + std_filter_coeff * std
            or im[ix,iy] <  med - std_filter_coeff * std):
            im[ix,iy] = med
    return im

def transform_frame(frame, x_min, x_max, y_min, y_max, 
                    d, rc, zoom_factor, interp_order, 
                    mask=None, fill_value=np.nan,
                    sip_A=None, sip_B=None):
    """Transform one frame or a part of it using transformation
    coefficients.

    :param frame: Frame to transform

    :param x_min: Lower x boundary of the transformed section (can be
      a tuple in order to get multiple sections)

    :param x_max: Upper x boundary of the transformed section (can be
      a tuple in order to get multiple sections)

    :param y_min: Lower y boundary of the transformed section (can be
      a tuple in order to get multiple sections)

    :param y_max: Upper y boundary of the transformed section (can be
      a tuple in order to get multiple sections)

    :param d: Transformation coefficients [dx, dy, dr, da, db]

    :param rc: Rotation center of the frame [rc_x, rc_y]

    :param zoom_factor: Zoom on the image. Can be a couple (zx, zy).

    :param interp_order: Interpolation order

    :param mask: (Optional) If a mask frame is passed it is
      transformed also (default None).

    :param fill_value: (Optional) Fill value for extrapolated points
      (default np.nan).

    :param sip_A: (Optional) pywcs.WCS() instance containing SIP parameters of
      the output image (default None).

    :param sip_B: (Optional) pywcs.WCS() instance containing SIP parameters of
      the input image (default None).

    :return: Transformed frame, or a list of frames if multiple sections are
      asked. If a mask is given, a tuple (frame, mask) is returned.

    .. note:: See :py:meth:`~transform_A_to_B` for the definition of the transformation parameters.
    """

    def mapping(coords, transx, transy, x_min, y_min):
        """Return the position in the input frame of a pixel of the output section"""
        if (x_min + coords[0] < transx.shape[0]
            and y_min + coords[1] < transx.shape[1]):
            return (transx[x_min + coords[0],
                           y_min + coords[1]],
                    transy[x_min + coords[0],
                           y_min + coords[1]])
        else:
            return (np.nan, np.nan)

    if np.size(zoom_factor) == 2:
        zx = zoom_factor[0]
        zy = zoom_factor[1]
    else:
        zx = float(zoom_factor)
        zy = float(zoom_factor)
        
    ## create transform maps for mapping function
    transx, transy = create_transform_maps(
        frame.shape[0], frame.shape[1], d[0], d[1], d[2], d[3], d[4], rc[0],
        rc[1], zx, zy, sip_A, sip_B)

    if frame.dtype != np.dtype(float):
        frame = frame.astype(float)
    
    if mask is not None:
        mask = mask.astype(float)

    if not (isinstance(x_min, tuple) or isinstance(x_min, list)):
        x_min = [x_min]
        y_min = [y_min]
        x_max = [x_max]
        y_max = [y_max]

    if not ((len(x_min) == len(x_max))
            and (len(y_min) == len(y_max))
            and (len(x_min) == len(y_min))):
        raise Exception('x_min, y_min, x_max, y_max must have the same length')
    sections = list()
    sections_mask = list()
    for i in range(len(x_min)):
        x_size = x_max[i] - x_min[i]
        y_size = y_max[i] - y_min[i]
        output_shape = (x_size, y_size) # accelerate the process (unused
                                        # data points are not computed)

        sections.append(ndimage.interpolation.geometric_transform(
            frame, mapping, extra_arguments=(transx, transy,
                                             x_min[i], y_min[i]),
            output_shape=output_shape,
            order=interp_order, mode='constant', cval=fill_value))

        if mask is not None:
            sections_mask.append(ndimage.interpolation.geometric_transform(
                mask, mapping, extra_arguments=(transx, transy,
                                                x_min[i], y_min[i]),
                output_shape=output_shape,
                order=interp_order, mode='constant', cval=fill_value))
            

    if mask is not None:
        if len(x_min) == 1:
            return (sections[0], sections_mask[0])
        else:
            return sections, sections_mask
    else:
        if len(x_min) == 1:
            return sections[0]
        else:
            return sections

def shift_frame(frame, dx, dy, x_min, x_max, 
                y_min, y_max, order, fill_value=np.nan):
    """Return a shifted part of a frame.

    :param frame: Two dimensions array to be shifted

    :param dx: Shift value along the axis 0

    :param dy: Shift value along the axis 1

    :param x_min: Lower boundary of the region to be shifted along x

    :param x_max: Upper boundary of the region to be shifted along x

    :param y_min: Lower boundary of the region to be shifted along y

    :param y_max: Upper boundary of the region to be shifted along y

    :param order: Interpolation order

    :param fill_value: (Optional) Value of the extrapolated points
      (default np.nan).

    :return: Shifted region, which has the dimensions of the region (not
      those of the frame).

    .. note:: To avoid spline interpolation defects around
       stars use order 1 (linear interpolation).
    """
    z = frame[x_min:x_max, y_min:y_max]
    interp = ndimage.interpolation.shift(z, [-dx, -dy], order=order, 
                                         mode='constant', cval=fill_value, 
                                         prefilter=True)
    return interp
        
def high_pass_image_filter(im):
    """Return a high pass filtered image.

    :param im: Image to filter
    """
    kernel = [[-1, -1, -1],
              [-1, 8, -1],
              [-1, -1, -1]]
    kernel = np.array(kernel, dtype=float) / 9.
    return signal.convolve(im, kernel, mode='same')

def high_pass_diff_image_filter(im, deg=1):
    """Return a high pass filtered image using the method of low pass
    diffrence filtering given by Mighell (1999).

    :param im: Image to filter

    :param deg: (Optional) Radius of the kernel of the low pass
      filter. Must be > 0 (default 1).
    """
    lp_im = low_pass_image_filter(im, deg=deg)
    return lp_im - scipy.ndimage.filters.median_filter(lp_im, size=(5,5))

def low_pass_image_filter(im, deg):
    """Return a low pass filtered image using a gaussian kernel.
    
    :param im: Image to filter
    
    :param deg: Radius of the kernel. Must be > 0.
    """
    if not deg > 0:
        raise Exception('Kernel degree must be > 0')

    if 2 * deg >= max(im.shape):
        raise Exception('Kernel degree is too high given the image size')

    deg = int(deg)
    im = np.array(im, dtype=float)
    real_nans = np.isnan(im)
    im[np.isinf(im)] = np.nan
    kernel = gaussian_kernel(deg)
    final_im = ndimage.convolve(im, kernel, mode='nearest')

    # pixels lost because of a NaN in their neighbourhood are computed
    # again without the NaNs
    new_nans = np.nonzero(~np.isfinite(final_im) & ~real_nans)
    for ix, iy in zip(*new_nans):
        if (deg <= ix < im.shape[0] - deg and deg <= iy < im.shape[1] - deg):
            box = im[ix-deg:ix+deg+1, iy-deg:iy+deg+1]
            weight = np.sum(kernel[~np.isnan(box)])
            final_im[ix,iy] = (np.nansum(box * kernel) / weight
                               if weight > 0 else 0.)
    return final_im

def filter_background(im):
    """Filter modulated background

    :param im: Image to filter

    :return: Filtered image. Its median level is that of the input image.
    """
    med = np.nanmedian(im)
    hp_im = high_pass_diff_image_filter(im, deg=1)
    hp_im = low_pass_image_filter(hp_im, deg=1)
    hp_im += med
    return hp_im

def smooth_map(pm, binning=20, smoothdeg=3):
    """Fast map smoothing: the map is binned, filtered (median then low pass)
    and unbinned.

    :param pm: Map to smooth

    :param binning: (Optional) Binning factor (default 20)

    :param smoothdeg: (Optional) Size of the filters, in bins (default 3)

    :return: A tuple (smoothed map, residual).
    """
    pmb = orb.utils.image.nanbin_image(pm, binning)
    pmbs = ndimage.median_filter(pmb, size=smoothdeg, mode='nearest')
    pmbs = orb.utils.image.low_pass_image_filter(pmbs, smoothdeg)
    mod = unbin_image(pmbs, pm.shape[0], pm.shape[1])
    err = pm - mod
    logging.info('smoothing residual std: {}'.format(np.nanstd(err)))
    return mod, err

def gradient_map(dimx, dimy, h, da, db):
    """Simple gradient map model

    :param dimx: X dimension of the map
    :param dimy: Y dimension of the map
    :param h: Value at the center of the map
    :param da: Slope along x (by pixel)
    :param db: Slope along y (by pixel)

    :return: 2d map
    """
    m = np.zeros((dimx, dimy), dtype=float)
    m += ((np.arange(dimx) - dimx/2) * da).reshape((dimx,1))
    m += ((np.arange(dimy) - dimy/2) * db).reshape((1,dimy))
    return m + h

def fit_map_gradient(im, im_err):
    """Fit a map with a plane (see :py:meth:`~gradient_map`). A robust loss
    function is used to limit the effect of the outliers.

    :param im: Map to fit (NaNs are not considered)

    :param im_err: Map of the uncertainty

    :return: A tuple (fitted map, residual).
    """
    
    nonans = ~np.isnan(im) * ~np.isnan(im_err)
    im = np.copy(im)
    im_err = np.copy(im_err)
    
    def diff(p):
        return ((im - gradient_map(im.shape[0], im.shape[1], *p))/im_err)[nonans]
    
    
    fit = scipy.optimize.least_squares(
        diff, (0,0,0), loss='soft_l1')
    mod = gradient_map(im.shape[0], im.shape[1], *fit.x)
    err = im - mod
    logging.info('gradient modeling params: {}'.format(fit.x))
    logging.info('gradient modeling error: {:.2e}'.format(
        orb.utils.stats.unbiased_std(err)))
    return mod, err
 
    

def fit_phase_map(data_map, err_map, theta_map):
    """Fit an order 0 phase map with a simple cos(theta) model

    :param data_map: Phase map in radians. NaN, infinite and null values are
      not considered.
    :param err_map: Map of the uncertainty. If it is constant or
      if it contains only NaNs, it is replaced in place by ones.
    :param theta_map: Incident angle map in degrees

    :return: A tuple (fitted map, residual). The residual is the model minus the data.
    """
    def model(x, *p):
        return p[0] + p[1] * np.cos(np.deg2rad(x))
    
    orb.utils.validate.is_2darray(data_map)
    orb.utils.validate.have_same_shape((data_map, err_map, theta_map))
    okpix = np.zeros_like(data_map, dtype=bool)
    okpix[np.nonzero(data_map)] = True
    okpix[np.nonzero(np.isnan(data_map))] = False
    okpix[np.nonzero(np.isinf(data_map))] = False
    okpix = np.nonzero(okpix)

    if np.all(np.isnan(err_map)) or np.nanmax(err_map) == np.nanmin(err_map):
        err_map.fill(1.)
        
    pfit, pcov = optimize.curve_fit(model, theta_map[okpix], data_map[okpix],
                                    p0=(1,1), sigma=err_map[okpix])

    fitted = model(theta_map, *pfit)
    residual = (fitted - data_map)
    err = orb.utils.stats.sigmacut(residual[okpix], sigma=2.5)
    logging.info('p: {} | modeling error: {} rad'.format(
        pfit, np.nanstd(err)))

    return fitted, residual

def fit_map_theta(data_map, err_map, theta_map):
    """fit any data map with respect to theta. Given the corresponding theta map.

    :param data_map: Data map to fit
    :param err_map: Uncertainty on the data map
    :param theta_map: Theta map (in degree)

    :return: A tuple (theta vector in degrees, function giving the value at any
      theta, function giving the uncertainty at any theta). The functions are
      UnivariateSpline instances.

    .. note:: err_map is only used to check the shape of the input: the
      uncertainty is the dispersion of the data in each theta bin.
    """
    orb.utils.validate.is_2darray(data_map)
    orb.utils.validate.have_same_shape((data_map, err_map, theta_map))
    KNOTS_NB = 100
    # # data is separated in KNOTS_NB theta bins
    thetas = np.linspace(np.nanpercentile(theta_map,.1),
                         np.nanpercentile(theta_map,99.9),
                         KNOTS_NB)
    okpix = np.zeros_like(data_map, dtype=bool)
    okpix[np.nonzero(data_map)] = True
    okpix[np.nonzero(np.isnan(data_map))] = False
    okpix[np.nonzero(np.isinf(data_map))] = False

    means = list()
    sdevs = list()
    okthetas = list()
    
    pixmap = np.zeros_like(data_map, dtype=bool)
    for i in range(thetas.size-1):
        ipix = np.nonzero((theta_map > thetas[i])
                          * (theta_map <= thetas[i+1])
                          * okpix.astype(float))

        pixmap[ipix] = True

        dist = data_map[ipix]
        dist = orb.utils.stats.sigmacut(dist)
        med = np.nanmedian(dist)
        std = np.nanstd(dist)
        if not np.isnan(med) and not np.isnan(std) and not np.isclose(std, 0):
            means.append(med)
            sdevs.append(std)
            okthetas.append(np.nanmedian(theta_map[ipix]))

    w = 1. / np.array(sdevs)
    w /= np.nanmax(w)
    # # note: all the bins have the same weight
    w=None
    model = interpolate.UnivariateSpline(okthetas, means, w=w, ext=0, k=3, s=0)
    model_err = interpolate.UnivariateSpline(okthetas, sdevs, w=w, ext=0, k=3, s=None)   

    err = (model(theta_map) - data_map)[np.nonzero(pixmap)]
    err = orb.utils.stats.sigmacut(err, sigma=2.5)
    logging.info('modeling error: {} (uncertainty on data: {})'.format(
        np.nanstd(err),
        np.nanmedian(sdevs)))


    return okthetas, model, model_err

def fit_map_zernike(data_map, weights_map, nmodes):
    """
    Fit a map with Zernike polynomials.

    Bad values must be set to NaN (not 0.)

    :param data_map: Data map to fit

    :param weights_map: weights map (high weight value stands for high
      precision data)

    :param nmodes: Number of zernike modes to use for fitting.
    
    :return: (fitted data map, error map, fit error)
    
    .. note:: Zernike polynomial fit routine has been written by Tim
      van Werkhoven (werkhoven@strw.leidenuniv.nl) as a part of
      libtim. It can be found in ORB module in ./ext/zern.py.
    """
    # bigger version used to fit corners
    data_map_big = np.zeros(list((np.array(data_map.shape) * np.sqrt(2.) + 1).astype(int)),
                            dtype=float)
    borders = ((np.array(data_map_big.shape) - np.array(data_map.shape))/2.).astype(int)
    data_map_big[borders[0]:borders[0]+data_map.shape[0],
                 borders[1]:borders[1]+data_map.shape[1]] = np.copy(data_map)
    mask = np.zeros_like(data_map_big, dtype=float)
    weights_map = np.abs(weights_map)
    weights_map /= np.nanmax(weights_map) # error map is normalized
    mask[borders[0]:borders[0]+data_map.shape[0],
         borders[1]:borders[1]+data_map.shape[1]] = weights_map

    # nans and 0s are masked
    mask[np.nonzero(np.isnan(data_map_big))] = 0.
    mask[np.nonzero(data_map_big == 0.)] = 0.
    
    # nans are replaced by zeros in the fitted map
    data_map_big[np.nonzero(np.isnan(data_map_big))] = 0. 
    (wf_zern_vec, wf_zern_rec, fitdiff) = orb.ext.zern.fit_zernike(
        data_map_big, fitweight=mask, startmode=1, nmodes=nmodes)

    data_map_fit = wf_zern_rec[borders[0]:borders[0]+data_map.shape[0],
                               borders[1]:borders[1]+data_map.shape[1]]

    res_map = data_map - data_map_fit
    fit_error_map = np.abs(res_map) / np.abs(data_map)
    fit_error_map[np.isinf(fit_error_map)] = np.nan
    fit_res_std = orb.utils.stats.unbiased_std(res_map)
    fit_error = np.nanmedian(fit_error_map)
    logging.info('Standard deviation of the residual: {}'.format(fit_res_std))
    logging.info('Median relative error (err/val)): {:.2f}%'.format(
        fit_error * 100.))

    return data_map_fit, res_map, fit_error

def simulate_theta_map(nx, ny, pixel_size,
                       mirror_distance,
                       theta_cx, theta_cy,
                       phi_x, phi_y, phi_r):
    """Simulate incident angle (theta) map from optical and mechanical
    parameters

    :param nx: Number of pixels along X

    :param ny: Number of pixels along Y

    :param pixel_size: Size of a pixel in microns

    :param mirror_distance: Distance to the mirror in microns on the
      optical axis.

    :param theta_cx: Angle from the optical axis to the mirror
      center in degrees along X axis (in degrees)

    :param theta_cy: Angle from the optical axis to the mirror
      center in degrees along Y axis (in degrees)

    :param phi_x: Tilt of the mirror along X in degrees

    :param phi_y: Tilt of the mirror along Y in degrees

    :param phi_r: Rotation angle of the camera in degrees

    :return: Incident angle map in degrees
    """
    
    def x2theta(x, D, alpha):
        """Incident angle along one axis given the position on the detector (x),
        the distance to the mirror (D) and the tilt (alpha)
        """
        return (np.arctan(
            (x - D) / (x + D)
            / np.tan((alpha + np.pi / 2.)/2.))
                - alpha / 2. + np.pi / 4.)

    def central_angle(phiX, phiY):
        """from Vincenty's formula"""
        return np.arctan2(
            np.sqrt(
                (np.cos(phiY) * np.sin(phiX))**2.
                + np.sin(phiY)**2.),
            np.cos(phiY) * np.cos(phiX))
    
    theta_cx = np.deg2rad(theta_cx)
    theta_cy = np.deg2rad(theta_cy)
    phi_x = np.deg2rad(phi_x)
    phi_y = np.deg2rad(phi_y)
    phi_r = np.deg2rad(phi_r)

    X, Y = np.mgrid[:nx,:ny].astype(float)
    X -= nx / 2. - 0.5
    Y -= ny / 2. - 0.5
    X *= pixel_size
    Y *= pixel_size
    
    Xr = X * np.cos(phi_r) + Y * np.sin(phi_r)
    Yr = Y * np.cos(phi_r) - X * np.sin(phi_r)

    thetax = theta_cx + x2theta(Xr, mirror_distance, phi_x)
    thetay = theta_cy + x2theta(Yr, mirror_distance, phi_y)

    return np.rad2deg(central_angle(thetax, thetay))

    #return np.rad2deg(np.sqrt(thetax**2 + thetay**2))

def simulate_calibration_laser_map(nx, ny, pixel_size,
                                   mirror_distance,
                                   theta_cx, theta_cy,
                                   phi_x, phi_y, phi_r,
                                   calib_laser_nm):

    """Simulate a calibration laser map from optical and mechanical
    parameters

    :param nx: Number of pixels along X

    :param ny: Number of pixels along Y

    :param pixel_size: Size of a pixel in microns

    :param mirror_distance: Distance to the mirror in microns on the
      optical axis.

    :param theta_cx: Angle from the optical axis to the mirror
      center in degrees along X axis (in degrees)

    :param theta_cy: Angle from the optical axis to the mirror
      center in degrees along Y axis (in degrees)

    :param phi_x: Tilt of the mirror along X in degrees

    :param phi_y: Tilt of the mirror along Y in degrees

    :param phi_r: Rotation angle of the camera in degrees

    :param calib_laser_nm: Calibration laser wavelength in nm

    :return: Calibration laser map in nm: observed wavelength of the laser at
      each pixel, i.e. calib_laser_nm / cos(theta).
    """
    return calib_laser_nm / np.cos(np.deg2rad(simulate_theta_map(
        nx, ny, pixel_size, mirror_distance,
        theta_cx, theta_cy, phi_x, phi_y, phi_r)))

def bin_image(a, binning):
    """Return mean binned image. 

    :param a: 2d array to bin.

    :param binning: binning (must be an integer >= 1).

    .. note:: Only the complete sets of rows or columns are binned
      so that depending on the bin size and the image size the
      last columns or rows can be ignored. This ensures that the
      binning surface is the same for every pixel in the binned
      array.
    """
    binning = int(binning)

    if binning < 1: raise Exception('binning must be an integer >= 1')
    if binning == 1: return a

    if a.dtype is not float:
        a = a.astype(float)

    # x_bin
    xslices = np.arange(0, a.shape[0]+1, binning).astype(int)
    a = np.add.reduceat(a[0:xslices[-1],:], xslices[:-1], axis=0)

    # y_bin
    yslices = np.arange(0, a.shape[1]+1, binning).astype(int)
    a = np.add.reduceat(a[:,0:yslices[-1]], yslices[:-1], axis=1)

    return a / (binning**2.)


def nanbin_image(im, binning):
    """Mean image (or cube) binning robust to NaNs.

    :param im: Image or cube to bin
    :param binning: Binning factor (must be an integer)

    .. note:: adapted from
      https://stackoverflow.com/questions/6163334/binning-data-in-python-with-scipy-numpy.

    :return: Binned image or cube. The last rows and columns are ignored if the
      size of the image is not a multiple of the binning.
    """
    if not isinstance(im, np.ndarray): raise ValueError('Image must be a numpy.ndarray')
    if not im.ndim in [2, 3]: raise ValueError('Array dimensions must be 2 or 3')
    s0 = int(im.shape[0]//binning)
    s1 = int(im.shape[1]//binning)
    im_view = np.copy(im[:s0 * binning, :s1 * binning, ...])
    if im_view.size > 0:
        im_view = im_view.reshape(int(im.shape[0]//binning), binning,
                                  int(im.shape[1]//binning), binning,
                                  -1)
        return np.squeeze(np.nanmean(np.nanmean(im_view, axis=3), axis=1))
    else:
        return np.nanmean(im).reshape((1,1))

def pure_unbin_image(im, nx, ny):
    """unbin image without any interpolation

    :param im: Image to unbin
    :param nx: X dimension of the unbinned image
    :param ny: Y dimension of the unbinned image

    :return: Unbinned image: each value is repeated.
    """
    out = np.full((nx, ny), np.nan, dtype=im.dtype)
    binx = nx//im.shape[0]
    biny = ny//im.shape[1]
    for ii in range(im.shape[0]):
        for ij in range(im.shape[1]):
            out[ii*binx:(ii+1)*binx+1, 
                ij*biny:(ij+1)*biny+1] = im[ii, ij]
    return out

def nn_interpolate(A, new_size):
    """Vectorized Nearest Neighbor Interpolation
    adapated from https://gist.github.com/KeremTurgutlu/68feb119c9dd148285be2e247267a203

    :param A: 2d array to interpolate
    :param new_size: Shape of the output (nx, ny). It must be larger than the
      shape of A.

    :return: Interpolated array. If the new size is not a multiple of the old
      one, the last rows and columns are set to NaN.
    """

    old_size = A.shape

    row_ratio, col_ratio = np.array(new_size)//np.array(old_size)

    # row wise interpolation 
    row_idx = (np.ceil(range(1, 1 + int(old_size[0]*row_ratio))/row_ratio) - 1).astype(int)

    # column wise interpolation
    col_idx = (np.ceil(range(1, 1 + int(old_size[1]*col_ratio))/col_ratio) - 1).astype(int)
    
    _matrix = A[row_idx, :][:, col_idx]

    final_matrix = np.full(new_size, np.nan, dtype=A.dtype)
    
    final_matrix[:_matrix.shape[0], :_matrix.shape[1]] = _matrix
    return final_matrix

def fit_calibration_laser_map(calib_laser_map, calib_laser_nm, pixel_size=15.,
                              binning=4, mirror_distance_guess=2.4e5,
                              return_model_fit=False):
    """Fit a calibration laser map.

    Fit an opto-mechanical model first and uses Zernike polynomials to
    fit the residual wavefront error.

    The model is based on optical parameters.

    :param calib_laser_map: Reference calibration laser map.

    :param calib_laser_nm: Wavelength of the calibration laser in nm.

    :param pixel_size: (Optional) Size of the CCD pixels in um
      (default 15).

    :param binning: (Optional) Maps are binned to accelerate the
      process. Set the binning factor (default 4).

    :param mirror_distance_guess: (Optional) Guess on the mirror
      distance in um (default 2.4e5).

    :param return_model_fit: (Optional) If True the optical model fit
      is also returned (i.e. without the wavefront modeling with Zernike
      polynomials) (default False).

    .. note:: Zernike polynomial fit routine has been written by Tim
      van Werkhoven (werkhoven@strw.leidenuniv.nl) as a part of
      libtim. It can be found in ORB module in ./ext/zern.py.

    :return: A tuple (parameters, fitted map[, optical model map]). The
      parameters are: 0, mirror distance (um); 1 and 2, angles from the
      optical axis to the center along X and Y (degrees); 3 and 4, tip-tilt
      angles along X and Y (degrees); 5, rotation angle (degrees); 6,
      wavelength of the laser (nm); 7, incident angle at the center (degrees).

    .. note:: calib_laser_map is modified in place: the borders and the outliers are set to NaN.
    """

    def model_laser_map(p, nx, ny, pixel_size):
        """
        0: mirror_distance
        1: theta_cx
        2: theta_cy
        3: phi_x
        4: phi_y
        5: phi_r    
        """
        return simulate_calibration_laser_map(
            nx, ny, pixel_size,
            p[0], p[1], p[2], p[3], p[4], p[5], p[6])

    def diff_laser_map(p_var, p_fix, p_ind, calib, pixel_size):
        """p_ind = 0: variable parameter, index=1: fixed parameter
        """

        p = get_p(p_var, p_fix, p_ind)
        res = model_laser_map(p, calib.shape[0], calib.shape[1], pixel_size)
        res -= calib
        res = res[np.nonzero(~np.isnan(res))]
        
        #res = orb.utils.stats.sigmacut(res)
        return res

    def get_p(p_var, p_fix, p_ind):
        """Build the complete vector of parameters from the variable and the fixed
        ones.
        """
        p = np.empty_like(p_ind, dtype=float)
        p.fill(np.nan)
        p[np.nonzero(p_ind == 0)] = p_var
        p[np.nonzero(p_ind == 1)] = p_fix
        return p
        

    def print_params(params, fvec, p_ind):
        """Log the parameters of the fit and its residual"""
        def print_fix(index):
            if p_ind[index] : return '(Fixed)'
            else: return ''
        logging.info(('    > Calibration laser map fit parameters:\n'
               + '    distance to mirror: {} cm {}\n'.format(
                   params[0] * 1e-4, print_fix(0))
               + '    X angle from the optical axis to the center: {} degrees {}\n'.format(
                   np.fmod(float(params[1]),360), print_fix(1))
               + '    Y angle from the optical axis to the center: {} degrees {}\n'.format(
                   np.fmod(float(params[2]),360), print_fix(2))
               + '    Tip-tilt angle of the detector along X: {} degrees {}\n'.format(
                   np.fmod(float(params[3]),360), print_fix(3))
               + '    Tip-tilt angle of the detector along Y: {} degrees {}\n'.format(
                   np.fmod(float(params[4]),360), print_fix(4))
               + '    Rotation angle of the detector: {} degrees {}\n'.format(
                   np.fmod(float(params[5]),360), print_fix(5))
               + '    Calibration laser wavelength: {} nm {}\n'.format(
                   params[6], print_fix(6))
               + '    Error on fit: mean {}, std {} (in nm)\n'.format(
                   np.nanmean(fvec), np.nanstd(fvec))
               + '    Error on fit: mean {}, std {} (in km/s)'.format(
                   np.nanmean(fvec)/calib_laser_nm*3e5,
                   np.nanstd(fvec)/calib_laser_nm*3e5)))

    CENTER_COEFF = 0.3
    LARGE_COEFF = 0.5 # 0.95
    ZERN_MODES = 20 # number of Zernike modes to fit 
    BORDER_SIZE = 10 # in pixels
    ANGLE_RANGE = 4 # in degrees

        
    # compute angle at the exact center of the map
    cx = calib_laser_map.shape[0]/2.
    cy = calib_laser_map.shape[1]/2.
    center_calib_nm = np.nanmean(
        calib_laser_map[int(cx-0.5):int(np.ceil(cx-0.5+1)),
                        int(cy-0.5):int(np.ceil(cy-0.5+1))])
    
    theta_c = np.arccos(calib_laser_nm/center_calib_nm) / np.pi * 180.
    logging.info('Angle at the center of the frame: {}'.format(theta_c))
  
    # filter calibration laser map
    value_min = calib_laser_nm / np.cos((theta_c - ANGLE_RANGE)/180.*np.pi)
    value_max = calib_laser_nm / np.cos((theta_c + ANGLE_RANGE)/180.*np.pi)
    calib_laser_map[np.nonzero(calib_laser_map > value_max)] = np.nan
    calib_laser_map[np.nonzero(calib_laser_map < value_min)] = np.nan

    # remove borders
    calib_laser_map[:BORDER_SIZE,:] = np.nan
    calib_laser_map[-BORDER_SIZE:,:] = np.nan
    calib_laser_map[:,:BORDER_SIZE] = np.nan
    calib_laser_map[:,-BORDER_SIZE:] = np.nan
    
    logging.info('> Binning calibration map')

    binning = int(binning)
    if binning > 1:
        calib_laser_map_bin = nanbin_image(calib_laser_map, binning)
    else:
        calib_laser_map_bin = calib_laser_map
    
    logging.info('> Calibration laser map fit')

    ## mirror_dist, Y angle
    ## p_ind = 0: variable parameter, index=1: fixed parameter
    ## 0: mirror_distance
    ## 1: theta_cx
    ## 2: theta_cy
    ## 3: phi_x
    ## 4: phi_y
    ## 5: phi_r    

    
    logging.info('  > First fit on the central portion of the calibration laser map ({:.1f}% of the total size)'.format(CENTER_COEFF*100))
    xmin,xmax,ymin,ymax = get_box_coords(
        calib_laser_map_bin.shape[0]/2,
        calib_laser_map_bin.shape[1]/2,
        int(CENTER_COEFF*calib_laser_map_bin.shape[0]),
        0, calib_laser_map_bin.shape[0],
        0, calib_laser_map_bin.shape[1])
    calib_laser_map_bin_center = calib_laser_map_bin[xmin:xmax,ymin:ymax]

    p_var = np.array([mirror_distance_guess, theta_c])
    p_ind = np.array([0, 1, 0, 1, 1, 1, 1])
    p_fix = np.array([0., 0., 0., 0., calib_laser_nm])
    fit = scipy.optimize.leastsq(diff_laser_map, p_var,
                                 args=(p_fix, p_ind, calib_laser_map_bin_center,
                                       float(pixel_size*binning)),
                                 full_output=True)
    params = get_p(fit[0], p_fix, p_ind)
   
    print_params(params, fit[2]['fvec'], p_ind)

    logging.info('  > Second fit on the central portion of the calibration laser map ({:.1f}% of the total size)'.format(CENTER_COEFF*100))
    p_var = np.array([params[0], 0., params[2], 0., 0.])
    p_ind = np.array([0, 0, 0, 0, 0, 1, 1])
    p_fix = np.array([0., calib_laser_nm])

    fit = scipy.optimize.leastsq(diff_laser_map, p_var,
                                 args=(p_fix, p_ind, calib_laser_map_bin_center,
                                       float(pixel_size*binning)),
                                 full_output=True)
    params = get_p(fit[0], p_fix, p_ind)
   
    print_params(params, fit[2]['fvec'], p_ind)


    logging.info('  > Third fit on a larger portion of the map ({:.1f}% of the total size)'.format(LARGE_COEFF*100))
    xmin,xmax,ymin,ymax = get_box_coords(
        calib_laser_map_bin.shape[0]/2,
        calib_laser_map_bin.shape[1]/2,
        int(LARGE_COEFF*calib_laser_map_bin.shape[0]),
        0, calib_laser_map_bin.shape[0],
        0, calib_laser_map_bin.shape[1])
    calib_laser_map_bin_large = calib_laser_map_bin[xmin:xmax,ymin:ymax]
    p_var = np.array([params[0], 0., params[2], 0., 0.])
    p_ind = np.array([0, 0, 0, 0, 0, 1, 1])
    p_fix = np.array([0., calib_laser_nm])

    
    fit = scipy.optimize.leastsq(diff_laser_map, p_var,
                                 args=(p_fix, p_ind, calib_laser_map_bin_large,
                                       float(pixel_size*binning)),
                                 full_output=True)
    params = get_p(fit[0], p_fix, p_ind)
    print_params(params, fit[2]['fvec'], p_ind)

    new_calib_laser_map = model_laser_map(
        params, calib_laser_map.shape[0], calib_laser_map.shape[1], pixel_size)
    
    model_fit_calib_laser_map = np.copy(new_calib_laser_map)
    
    # Zernike fit of the diff map
    logging.info('  > Zernike polynomials fit of the residual wavefront')
    res_map = calib_laser_map - new_calib_laser_map    
    res_map[np.nonzero(res_map == 0.)] = np.nan
    res_map_fit, _err_map, _fit_error = fit_map_zernike(
        res_map, np.ones_like(res_map), ZERN_MODES)

    new_calib_laser_map += res_map_fit
    
    # final error
    std_err = np.nanstd(
        (calib_laser_map - new_calib_laser_map)[
            xmin:xmax, ymin:ymax])
    
    logging.info('> final error (std on {:.1f}% of the total size): {:.3e} nm, {:.3e} km/s'.format(LARGE_COEFF*100., std_err, std_err/calib_laser_nm*3e5))

    params = np.array(list(params) + list([theta_c]))
    if return_model_fit:
        return params, new_calib_laser_map, model_fit_calib_laser_map
    else:
        return params, new_calib_laser_map

def unwrap_phase_map0(phase_map, bin_size=20, line_size=30):
    """Phase is defined modulo pi. The Unwrapping is a
    reconstruction of the phase so that the distance between two
    neighbour pixels is always less than pi/2. Then the real
    phase pattern can be recovered and fitted easily.

    The idea is the same as with np.unwrap() but in 2D, on a
    possibly very noisy map, where a naive 2d unwrapping cannot
    be done.

    :param phase_map: Order 0 phase map.

    :param bin_size: (Optional) Number of pixels used to compute the median
      phase to which a pixel is compared (default 20).

    :param line_size: (Optional) Number of central columns combined to
      align the lines with each other (default 30).

    :return: Unwrapped phase map (NaNs are replaced by zeros).
    """


    def unwrap(val, target):
        """Add or subtract pi until the value is at less than pi/2 of the target"""
        while abs(val - target) > np.pi / 2.:
            if val  - target > 0. :
                val -= np.pi
            else:
                val += np.pi
        return val

    def unwrap_columns(pm0, bin_size):
        """Unwrap the pixels of each column with respect to the median of the next
        bin_size pixels
        """
        for ii in range(pm0.shape[0]):
            for ij in range(pm0.shape[1]):
                colbin = pm0[ii,ij:ij+bin_size+1]
                colbin_med = np.nanmedian(colbin)
                for ik in range(colbin.shape[0]):
                    colbin[ik] = unwrap(colbin[ik], colbin_med)
                pm0[ii,ij:ij+bin_size+1] = colbin
        return pm0

    def unwrap_all(pm0, bin_size):
        """Align the lines with each other by unwrapping the median of the central
        columns
        """
        test_line = np.nanmedian(
            pm0[:, int(pm0.shape[1]//2-line_size//2):int(pm0.shape[1]//2+line_size//2)],
            axis=1)
        test_line_init = np.copy(test_line)
        for ii in range(0, test_line.shape[0]-bin_size//2):
            linebin = test_line[ii:int(ii+bin_size+1)]
            linebin_med = np.nanmedian(orb.utils.stats.sigmacut(
                linebin, sigma=2))
            for ik in range(linebin.shape[0]):
                linebin[ik] = unwrap(linebin[ik], linebin_med)
            test_line[ii:ii+bin_size+1] = linebin
        diff = test_line - test_line_init
        pm0 = (pm0.T + diff.T).T
        return pm0

    phase_map = orb.utils.stats.robust_modulo(phase_map, np.pi)

    # unwrap pixels along columns
    phase_map = unwrap_columns(phase_map, bin_size)
    # unwrap columns along a line
    phase_map = unwrap_all(phase_map, bin_size)

    phase_map[np.nonzero(np.isnan(phase_map))] = 0.

    return phase_map

        
def interpolate_map(m, dimx, dimy, deg=3):
    """Interpolate 2D data map.

    This function is robust to Nans.

    .. warning:: The interpolation process is much longer if Nans are
       present in the map.

    :param m: Map

    :param dimx: X dimension of the result

    :param dimy: Y dimension of the result

    :param deg: (Optional) Degree of the interpolation spline (default 3)

    :return: Interpolated map of shape (dimx, dimy)
    """
    x_int = np.linspace(0, m.shape[0], dimx,
                        endpoint=False)
    y_int = np.linspace(0, m.shape[1], dimy,
                        endpoint=False)

    x_map = np.arange(m.shape[0])
    y_map = np.arange(m.shape[1])
    interp = interpolate.RectBivariateSpline(x_map, y_map, m, kx=deg, ky=deg)
    return interp(x_int, y_int)

def on_ellipse(x, y, x0, y0, rX, rY, theta, e=0.5):
    """Tell whether a pixel is on the ellipse or not.

    :param x: X position of the point
    :param y: Y position of the point
    :param x0: X position of the center
    :param y0: Y position of the center
    :param theta: Angle of the ellipse (in deg)
    :param rX: Radius of the X axis
    :param rY: Radius of the Y axis
    :param e: (Optional) Not used: the precision is always the
      ellipticity rX / rY (default 0.5).

    :return: True if the pixel is on the ellipse
    """
    a = theta / 180 * np.pi
    e = float(rX) / float(rY) # ellipticity
    X = (x - x0) * np.cos(a) + (y - y0) * np.sin(a)
    Y = (x - x0) * np.sin(a) - (y - y0) * np.cos(a)
    return np.abs(np.sqrt(X**2. + (e*Y)**2.) - rX) <= e


def in_ellipse(x, y, x0, y0, rX, rY, theta):
    """Tell whether a pixel is in the ellipse or not.

    :param x: X position of the point
    :param y: Y position of the point
    :param x0: X position of the center
    :param y0: Y position of the center
    :param theta: Angle of the ellipse (in deg)
    :param rX: Radius of the X axis
    :param rY: Radius of the Y axis

    :return: True if the pixel is in the ellipse
    """
    a = theta / 180. * np.pi
    e = float(rX) / float(rY) # ellipticity
    X = (x - x0) * np.cos(a) + (y - y0) * np.sin(a)
    Y = (x - x0) * np.sin(a) - (y - y0) * np.cos(a)
    return np.sqrt(X**2. + (e*Y)**2.) < rX

def extract_elliptical_profile(im, x0, y0, rX, rY, theta, n=20, percentile=None):
    """Extract the elliptical profile of a source

    :param im: Image
    :param x0: X position of the center
    :param y0: Y position of the center
    :param theta: Angle of the ellipse (in deg)
    :param rX: Radius of the X axis
    :param rY: Radius of the Y axis
    :param n: (Optional) Number of divisions (default 20)
    
    :param percentile: (Optional) percentile instead of std. Return
      (r, lmedian, [lmin, lmax]). Remember that the 1-sigma percentile
      is 15.865 for a gaussian distribution (default None).
    

    :return: a tuple (r, l, lerr) where r is the list of radiuses
      along rX, l the mean luminosity in the ellipse portion
      corresponding to the radius, lerr the standard deviation of the
      luminosity in the same portion of the ellipse.
    """
    X, Y = np.mgrid[0:im.shape[0],0:im.shape[1]]
    l = list()
    lerr = list()
    r = list()
    coeffs = np.linspace(0, 1, n+1)[1:]
    for i in range(n):
        mask = in_ellipse(X, Y, x0, y0, coeffs[i]*rX, coeffs[i]*rY, theta)
        if i > 0:
            mask &= ~in_ellipse(X, Y, x0, y0, coeffs[i-1]*rX, coeffs[i-1]*rY, theta)
            r.append((coeffs[i] + coeffs[i-1])/2. * rX)
        else: r.append(coeffs[i]/2. * rX)
        l.append(np.nanmedian(im[mask]))
        if percentile is None:
            lerr.append(np.nanstd(im[mask]))
        else:
            lerr.append([
                np.nanpercentile(im[mask], percentile),
                np.nanpercentile(im[mask], 100. - percentile)])
    return np.array(r), np.array(l), np.array(lerr)

def bf_laser_aligner(im1, im2, init_dx, init_dy, init_angle, zf,  binning=4):
    """Align two complementary laser frames (i.e. cam1 and cam2) with
    a brute force algorithm.

    :param im1: frame 1
    
    :param im2: frame 2
    
    :param init_dx: Initial alignement parameter along X axis
    
    :param init_dy: Initial alignement parameter along Y axis
    
    :param init_angle: Initial angle

    :param zf: Zoom factor

    :param binning: Binning of the data for the first pass

    .. warning:: This function returns parameters much different that
      the alignement parameters we get from stars... I don't know why
      !
    """

    def model(p, im2, xmin, xmax, ymin, ymax, zf):
        """Transform the second frame with the parameters p = [dx, dy, dr]. Only the
        given boxes are computed.
        """
        d = np.array([p[0], p[1], p[2], 0, 0])
        
        iarr = orb.utils.image.transform_frame(
            im2, xmin, xmax, ymin, ymax,
            d, (im2.shape[0]/2., im2.shape[1]/2.), zf, 1)
        im2_t = np.empty_like(im2, dtype=float)
        im2_t.fill(np.nan)
        if np.size(xmin) < 2:
            im2_t[xmin:xmax, ymin:ymax] = iarr
        else:
            for i in range(len(iarr)):
                im2_t[xmin[i]:xmax[i], ymin[i]:ymax[i]] = iarr[i]
                    
        return im2_t


    def diff(p, *args):
        """Return the std of the sum of both frames: the fringes of the two cameras
        are complementary, so they vanish when the frames are aligned.
        """
        im1, im2, xmin, xmax, ymin, ymax, zf = args
        res = np.nanstd(im1 + model(p, im2, xmin, xmax, ymin, ymax, zf))
        return res
    
    def get_coords(grid_len, box_size, im1):
        """Return the limits of grid_len x grid_len boxes regularly placed in the
        frame.
        """
        coords = list()

        ixs = np.linspace(0, im1.shape[0], grid_len + 2)
        ixs = ixs[1:-1]
        iys = np.linspace(0, im1.shape[1], grid_len + 2)
        iys = iys[1:-1]

        for ix in ixs:
            for iy in iys:
                coords.append(
                    orb.utils.image.get_box_coords(
                        ix, iy, box_size,
                        0, im1.shape[0],
                        0, im1.shape[1]))
        coords = np.array(coords)
        xmin = list(coords[:,0])
        xmax = list(coords[:,1])
        ymin = list(coords[:,2])
        ymax = list(coords[:,3])
        return xmin, xmax, ymin, ymax

    def bf_by_angle(im1_mod, im2, init_dx, init_dy, iangle, xmin, xmax, ymin, ymax, bf_range, zf):
        """Try all the shifts in a range of +/- bf_range pixels at a given angle.
        Return a list of (std, dx, dy, angle).
        """

        _xmin, _xmax, _ymin, _ymax = orb.utils.image.get_box_coords(
            im2.shape[0]/2, im2.shape[0]/2, min(im2.shape) - 2 * bf_range -1,
            0, im2.shape[0],
            0, im2.shape[1])

        _res = list()        
        for idx in range(-bf_range, bf_range+1):
            test = list()
            for idy in range(-bf_range, bf_range+1):
                imod = model([init_dx + idx, init_dy + idy, iangle],
                     im2, xmin, xmax, ymin, ymax, zf)
                _imod = imod[_xmin:_xmax, _ymin:_ymax]
                _std = np.nanstd(im1_mod +_imod)
                _res.append((_std, idx, idy, iangle))
                test.append(_std)
        return _res    
        
    BF_RANGE = int(10 / float(binning)) + 1
    BF_R_RANGE = 1.
    BF_R_STEPS = (int(BF_R_RANGE) + 1) * 32

    BF2_RANGE = 1 * binning
    BF2_R_RANGE = 2 * BF_R_RANGE / float(BF_R_STEPS)
    BF2_R_STEPS = 16

    GRID_LEN = 5
    BOX_SIZE = 100
    XY_RANGE = 1
    XY_STEPS = 3 * XY_RANGE
    R_RANGE = 0.2
    R_STEPS = 5

    # first pass on binned data
    im1_full = np.copy(im1)
    im1 = nanbin_image(im1, binning)
    im2_full = np.copy(im2)
    im2 = nanbin_image(im2, binning)
    
    xmin, xmax, ymin, ymax = 0, im2.shape[0], 0, im2.shape[1]
    
    angles = np.linspace(init_angle - BF_R_RANGE, init_angle + BF_R_RANGE, BF_R_STEPS)
    
    job_server, ncpus = orb.utils.parallel.init_pp_server()

    _xmin, _xmax, _ymin, _ymax = orb.utils.image.get_box_coords(
        im1.shape[0]/2, im1.shape[0]/2, min(im1.shape) - 2 * BF_RANGE - 1,
        0, im1.shape[0],
        0, im1.shape[1])
    im1_mod = im1[_xmin:_xmax, _ymin:_ymax]

    res = list()
    for ik in range(0, len(angles), ncpus):
        
        # no more jobs than frames to compute
        if (ik + ncpus >= len(angles)):
            ncpus = len(angles) - ik

        logging.info('computing angles from {} to {}'.format(
            angles[ik], angles[ik + ncpus - 1]))
        logging.info(' > computing dx from {} to {}'.format(
            (init_dx / float(binning) - BF_RANGE) * binning,
            (init_dx / float(binning) + BF_RANGE + 1) * binning))
        logging.info(' > computing dy from {} to {}'.format(
            (init_dy / float(binning) - BF_RANGE) * binning,
            (init_dy / float(binning) + BF_RANGE + 1) * binning))

        jobs = [(ijob, job_server.submit(
            bf_by_angle, 
            args=(im1_mod, im2, init_dx / float(binning),
                  init_dy / float(binning),
                  angles[ik + ijob], xmin, xmax, ymin, ymax, BF_RANGE, zf),
            modules=("import logging",
                     "numpy as np", 
                     "import orb.utils.image"),
            depfuncs=(model,)))
                for ijob in range(ncpus)]
        
        for ijob, job in jobs:
            res += job()
   
    orb.utils.parallel.close_pp_server(job_server)
    
    res = np.array(res)
    
    _min = np.nanargmin(res[:,0])
    best_init = res[_min,1:]

    init_dx = init_dx / float(binning) + best_init[0]
    init_dy = init_dy / float(binning) + best_init[1]
    init_angle = best_init[2]

    im1 = im1_full
    im2 = im2_full
    init_dx *= binning
    init_dy *= binning

    logging.info('first pass best init parameters: ', init_dx, init_dy, init_angle)

    # second pass on non-binnned data    
    xmin, xmax, ymin, ymax = 0, im2.shape[0], 0, im2.shape[1]
    
    angles = np.linspace(init_angle - BF2_R_RANGE, init_angle + BF2_R_RANGE, BF2_R_STEPS)
    
    job_server, ncpus = orb.utils.parallel.init_pp_server()

    _xmin, _xmax, _ymin, _ymax = orb.utils.image.get_box_coords(
        im1.shape[0]/2, im1.shape[0]/2, min(im1.shape) - 2 * BF2_RANGE - 1,
        0, im1.shape[0],
        0, im1.shape[1])
    im1_mod = im1[_xmin:_xmax, _ymin:_ymax]

    res = list()
    for ik in range(0, len(angles), ncpus):
        
        # no more jobs than frames to compute
        if (ik + ncpus >= len(angles)):
            ncpus = len(angles) - ik

        logging.info('computing angles from {} to {}'.format(
            angles[ik], angles[ik + ncpus - 1]))
        logging.info(' > computing dx from {} to {}'.format(
            init_dx - BF2_RANGE, init_dx + BF2_RANGE + 1))
        logging.info(' > computing dy from {} to {}'.format(
            init_dy - BF2_RANGE, init_dy + BF2_RANGE + 1))

        jobs = [(ijob, job_server.submit(
            bf_by_angle, 
            args=(im1_mod, im2, init_dx,
                  init_dy,
                  angles[ik + ijob], xmin, xmax, ymin, ymax, BF2_RANGE, zf),
            modules=("import logging",
                     "numpy as np", 
                     "import orb.utils.image"),
            depfuncs=(model,)))
                for ijob in range(ncpus)]
        
        for ijob, job in jobs:
            res += job()
    orb.utils.parallel.close_pp_server(job_server)
    
    res = np.array(res)
    
    _min = np.nanargmin(res[:,0])
    best_init = res[_min,1:]
    
    init_dx += best_init[0]
    init_dy += best_init[1]
    init_angle = best_init[2]

    logging.info('second pass best init parameters: ', init_dx, init_dy, init_angle)
    
    # finer pass
    xmin, xmax, ymin, ymax = get_coords(GRID_LEN, BOX_SIZE, im1)
    logging.info('finer brute force optimization')

    return scipy.optimize.brute(
        diff,
        (slice(init_dx - XY_RANGE, init_dx + XY_RANGE, XY_STEPS * 1j),
         slice(init_dy - XY_RANGE, init_dy + XY_RANGE, XY_STEPS * 1j),
         slice(init_angle - R_RANGE, init_angle + R_RANGE, R_STEPS * 1j)),
        args=(im1, im2, xmin, xmax, ymin, ymax, zf))

            
def crop_pixel_positions(pixs, xmin, xmax, ymin, ymax):
    """Return a cropped list of pixel positions, relative to the lower corner
    of the region.

    :param pixs: Tuple (X positions, Y positions) as returned by np.nonzero

    :param xmin: Lower X boundary of the region

    :param xmax: Upper X boundary of the region (excluded)

    :param ymin: Lower Y boundary of the region

    :param ymax: Upper Y boundary of the region (excluded)

    :return: List [X positions, Y positions] of the pixels which are in the
      region.
    """
    bounds = (int(xmin), int(xmax), int(ymin), int(ymax))
    pixs = [np.copy(pixs[0]), np.copy(pixs[1])]
    pixs[1] = pixs[1][(pixs[0] >= bounds[0]) * (pixs[0] < bounds[1])]
    pixs[0] = pixs[0][(pixs[0] >= bounds[0]) * (pixs[0] < bounds[1])]
    pixs[0] = pixs[0][(pixs[1] >= bounds[2]) * (pixs[1] < bounds[3])]
    pixs[1] = pixs[1][(pixs[1] >= bounds[2]) * (pixs[1] < bounds[3])]
    pixs[0] -= bounds[0]
    pixs[1] -= bounds[2]
    return pixs

def get_quadrant_dims(quad_number, dimx, dimy, div_nb):
    """Return the indices of a quadrant along x and y axes.

    :param quad_number: Quadrant number

    :param dimx: X axis dimension.

    :param dimy: Y axis dimension.

    :param div_nb: Number of divisions along x and y axes. (e.g. if
      div_nb = 3, the number of quadrant is 9 ; if div_nb = 4, the
      number of quadrant is 16)
    """
    quad_nb = div_nb**2

    if (quad_number < 0) or (quad_number > quad_nb - 1):
        raise Exception("quad_number out of bounds [0," + str(quad_nb- 1) + "]")

    index_x = quad_number % div_nb
    index_y = (quad_number - index_x) // div_nb
    x_min = int(index_x * np.ceil(dimx // div_nb))
    if (index_x != div_nb - 1):            
        x_max = int((index_x  + 1) * np.ceil(dimx // div_nb))
    else:
        x_max = dimx

    y_min = int(index_y * np.ceil(dimy // div_nb))
    if (index_y != div_nb - 1):            
        y_max = int((index_y  + 1) * np.ceil(dimy // div_nb))
    else:
        y_max = dimy

    return x_min, x_max, y_min, y_max

def bilinear_interpolation(c, x, y):
    """Bilinear interpolation in a 2x2xN cube

    :param c: 2x2xN cube
    :param x: position in the cube along x between 0 and 1
    :param y: position in the cube along y between 0 and 1

    :return: Interpolated vector of length N
    """
    if not isinstance(c, np.ndarray): raise TypeError('c must be a numpy.ndarray')
    if len(c.shape) != 3: raise TypeError('c must be a cube')
    if c.shape[:2] != (2,2): raise TypeError('c must have shape (2,2,N)') 
    if not 0 <= x <= 1: raise ValueError('x must be between 0 and 1')
    if not 0 <= y <= 1: raise ValueError('y must be between 0 and 1')
    return c[0,0,:] + (c[1,0,:] - c[0,0,:]) * x + (c[0,1,:] - c[0,0,:]) * y + (c[0,0,:] + c[1,1,:] - c[1,0,:] - c[0,1,:]) * x * y

def transform_A_to_B(x1, y1, dx, dy, dr, da, db, xrc, yrc, zx, zy,
                     x1_err=0., y1_err=0., dx_err=0., dy_err=0.,
                     dr_err=0., zx_err=0., zy_err=0., return_err=False):
    """Transform star positions in camera A to the same star position
    in camera B given the transformation parameters

    :param x1: x coordinate to transform
    :param y1: y coordinate to transform
    :param dx: translation along x
    :param dy: translation along y
    :param dr: rotation in the plane of the image (in degrees)
    :param da: tip angle (in degrees)
    :param db: tilt angle (in degrees)
    :param xrc: x coordinate of the rotation center
    :param yrc: y coordinate of the rotation center
    :param zx: zoom coefficient along x
    :param zy: zoom coefficient along y
    :param x1_err: (Optional) Error on x1 estimate (default 0.)
    :param y1_err: (Optional) Error on y1 estimate (default 0.)
    :param dx_err: (Optional) Error on dx estimate (default 0.)
    :param dy_err: (Optional) Error on dy estimate (default 0.)
    :param dr_err: (Optional) Error on dr estimate (default 0.)
    :param zx_err: (Optional) Error on zx estimate (default 0.)
    :param zy_err: (Optional) Error on zy estimate (default 0.)
    :param return_err: (Optional) If True, the error on the estimate
      of x2 and y2 is returned.

    :return: (x2, y2) = f(x1, y1). (x2, y2, x2_err, y2_err) if
      return_err is True.
    """
    dr = math.radians(dr)
    da = math.radians(da)
    db = math.radians(db)

    x2, y2 = _transform_A_to_B(
        float(x1), float(y1), float(dx), float(dy), dr, da, db,
        float(xrc), float(yrc), float(zx), float(zy))
    if not return_err:
        return x2, y2

    x = x1 / math.cos(da) / zx
    y = y1 / math.cos(db) / zy
    x_err = math.hypot(x * math.hypot(zx_err / zx, x1_err / x1), dx_err)
    y_err = math.hypot(y * math.hypot(zy_err / zy, y1_err / y1), dy_err)

    # rotation
    x = x - dx - xrc
    y = y - dy - yrc
    cosr = math.cos(-dr)
    sinr = math.sin(-dr)
    cosr_err = math.radians(dr_err) * sinr
    sinr_err = math.radians(dr_err) * cosr
    x2_err = math.sqrt((x_err * cosr)**2 + (cosr_err * x)**2
                       + (y_err * sinr)**2 + (sinr_err * y)**2)
    y2_err = math.sqrt((y_err * cosr)**2 + (cosr_err * y)**2
                       + (x_err * sinr)**2 + (sinr_err * x)**2)
    return x2, y2, x2_err, y2_err

def transform_B_to_A(x1, y1, dx, dy, dr, da, db, xrc, yrc, zx, zy):
    """Transform star positions in camera B to the same star position
       in camera A given the transformation parameters.

    .. warning:: this function is meant to be the inverse of
      transform_A_to_B. Given the output of transform_A_to_B and the
      **SAME transformation parameters** the initial positions must be
      returned by this function within the numerical error. i.e. if
      (Xb, Yb) = A_to_B(Xi,Yi,p) and (Xa, Ya) = B_to_A(Xb, Yb, p) then
      Xa - Xi ~ 1e-13 and Ya - Yi ~ 1e-13 (for float64 numbers)

    See :py:meth:`~transform_A_to_B` for the definition of the parameters.

    :return: Position in the camera A (x, y)
    """
    dr = math.radians(dr)
    x2 = ((x1 - xrc) * math.cos(dr) - (y1 - yrc) * math.sin(dr) + xrc
          + dx) * math.cos(math.radians(da)) * zx
    y2 = ((y1 - yrc) * math.cos(dr) + (x1 - xrc) * math.sin(dr) + yrc
          + dy) * math.cos(math.radians(db)) * zy
    return x2, y2

def sip_im2pix(im_coords, sip, tolerance=1e-8):
    """Transform perfect pixel positions to distorded pixels positions

    :param im_coords: perfect pixel positions as an Nx2 array of floats.
    :param sip: pywcs.WCS() instance containing SIP parameters.
    :param tolerance: tolerance on the iterative method.

    :return: Distorded pixel positions as an Nx2 array.
    """
    xcoord, ycoord = sip.wcs_pix2world(im_coords[:,1], im_coords[:,0], 0)
    xcoord, ycoord = sip.all_world2pix(xcoord, ycoord, 0, tolerance=tolerance)
    return np.array([ycoord, xcoord]).T

def sip_pix2im(pix_coords, sip):
    """Transform distorded pixel positions to perfect pixels positions

    :param pix_coords: distorded pixel positions as an Nx2 array of floats.
    :param sip: pywcs.WCS() instance containing SIP parameters.

    :return: Perfect pixel positions as an Nx2 array.
    """
    xcoord, ycoord = sip.all_pix2world(pix_coords[:,1], pix_coords[:,0], 0)
    xcoord, ycoord = sip.wcs_world2pix(xcoord, ycoord, 0)
    return np.array([ycoord, xcoord]).T

def create_transform_maps(nx, ny, dx, dy, dr, da, db, xrc, yrc, zx, zy,
                          sip_A, sip_B):
    """Create the 2 transformation maps used to compute the
    geometrical transformation.

    :param nx: size of the frame along x axis
    :param ny: size of the frame along y axis

    :param sip_A: pywcs.WCS() instance containing SIP parameters of
      the output image (or None).
    :param sip_B: pywcs.WCS() instance containing SIP parameters of
      the input image (or None).

    See :py:meth:`~transform_A_to_B` for the definition of the other
    parameters.

    :return: A tuple (map of the X positions, map of the Y positions): position
      in the input image of each pixel of the output image.
    """
    def apply_sip(func, outx, outy, sip):
        """Apply a SIP conversion function on two maps of positions"""
        coords = func(np.array([outx.flatten(), outy.flatten()]).T, sip)
        return (np.ascontiguousarray(coords[:,0]).reshape(outx.shape),
                np.ascontiguousarray(coords[:,1]).reshape(outy.shape))

    outx, outy = np.mgrid[0:nx, 0:ny].astype(float)
    # # 1. the distortion of the output image is removed
    if sip_A is not None:
        outx, outy = apply_sip(sip_pix2im, outx, outy, sip_A)

    # # 2. geometrical transformation between the two perfect images
    _transform_maps_A_to_B(
        outx, outy, float(dx), float(dy),
        math.radians(dr), math.radians(da), math.radians(db),
        float(xrc), float(yrc), float(zx), float(zy))

    # # 3. the distortion of the input image is applied
    if sip_B is not None:
        outx, outy = apply_sip(sip_im2pix, outx, outy, sip_B)

    return outx, outy

def gaussian_kernel(deg):
    """Return a gaussian kernel.

    The value of each pixel is the integral of the gaussian over the
    whole pixel because the shape of the gaussian is not linear at
    all. The estimation is done by subdividing each pixel in 9x9
    sub-pixels.

    The degree gives the size of the kernel's side : size = 2 * deg + 1

    :param deg: The degree of the kernel. Must be >= 0.
    """
    PRECISION_COEFF = 9 # must be odd and >= 3
    if deg < 0: raise Exception('deg must be >= 0')

    sz = 2 * int(deg) + 1
    # sub-pixels positions, the gaussian is separable
    x = np.arange(sz * PRECISION_COEFF) - (sz * PRECISION_COEFF / 2. - 0.5)
    with np.errstate(divide='ignore', invalid='ignore'):
        profile = np.exp(-x**2 / (2. * (deg / 2. * PRECISION_COEFF)**2))
    profile = np.sum(profile.reshape((sz, PRECISION_COEFF)), axis=1)
    kernel = np.outer(profile, profile)
    return kernel / np.nansum(kernel)

def unbin_image(im, nx, ny):
    """Unbin a binned image (restore the image binned with the
    function :py:func:`~orb.utils.image.nanbin_image`) with a bilinear
    interpolation. Pixels on the borders are set to NaN.

    :param im: Image to unbin.

    :param nx: X dimension of the unbinned image.

    :param ny: Y dimension of the unbinned image.

    :return: Unbinned image
    """
    return _unbin_image(np.ascontiguousarray(im, dtype=float),
                        int(nx), int(ny))

def subtract_local_background(frame, box_size, big_box_coeff):
    """Replace each pixel by the mean value in a box around it minus the
    median of the background.

    :param frame: Frame to filter

    :param box_size: Size of the box

    :param big_box_coeff: Coeff by which the box size is multiplied to
      get the background box size.

    :return: Filtered frame
    """
    return _subtract_local_background(
        np.ascontiguousarray(frame, dtype=float),
        int(box_size), int(box_size) * int(big_box_coeff))

def detect_cosmic_rays(frame, crs_list, box_size, detect_coeff):
    """Check if a given pixel is a cosmic ray (classic detection).

    classic detection: pixel value is checked against standard
    deviation of values in a box around the pixel.

    :param frame: Frame to check

    :param crs_list: List of pixels to check (same format as the output
      of np.nonzero)

    :param box_size: Size of the box in pixels

    :param detect_coeff: Coefficient of detection (number of sigmas
      threshold)

    :return: Map of the cosmic rays (1 for a cosmic ray, else 0)
    """
    frame = np.ascontiguousarray(frame, dtype=np.float32)
    crx, cry = (np.array(crs, dtype=np.int64) for crs in crs_list)
    workframe = np.copy(frame)
    workframe[(crx, cry)] = np.nan
    cr_map = np.zeros(frame.shape, dtype=np.uint8)
    _detect_cosmic_rays(
        frame, workframe, crx, cry, int(box_size), float(detect_coeff), cr_map)
    return cr_map

def check_cosmic_rays_neighbourhood(frame, cr_map, box_size, detect_coeff):
    """Check the neighbourhood around detected cosmic rays in a frame.

    :param frame: Frame to check

    :param cr_map: Map of the cosmic-rays positions (boolean map, 1
      is a cosmic ray). It is updated in place.

    :param box_size: Size of the box checked around each cr.

    :param detect_coeff: Coefficient of detection (number of sigmas
      threshold)

    :return: The updated map
    """
    frame = np.ascontiguousarray(frame, dtype=np.float32)
    crx, cry = np.nonzero(cr_map)
    workframe = np.copy(frame)
    workframe[(crx, cry)] = np.nan
    new_crs = np.zeros(frame.shape, dtype=np.uint8)
    _check_cosmic_rays_neighbourhood(
        frame, workframe, crx, cry, int(box_size), float(detect_coeff),
        new_crs)
    cr_map[np.nonzero(new_crs)] = 1
    return cr_map

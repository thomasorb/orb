#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: fft.py

"""Classes related to the Fourier transform: interferograms, phases and
spectra, in one dimension.

An :py:class:`Interferogram` is transformed into a :py:class:`Spectrum`,
which can be corrected with a :py:class:`Phase` and fitted with
:py:meth:`Spectrum.fit`.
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
## or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public
## License for more details.
##
## You should have received a copy of the GNU General Public License
## along with ORB.  If not, see <http://www.gnu.org/licenses/>.

import logging
import numpy as np
import warnings
import time
import scipy
import gvar

import orb.utils.image
import orb.utils.spectrum
import orb.utils.validate
import orb.utils.fft
import orb.utils.vector
import orb.utils.err
import orb.utils.stats
import orb.core
import orb.fit
import orb.photometry



#################################################
#### CLASS Interferogram ########################
#################################################

class Interferogram(orb.core.Vector1d):

    """Interferogram class.
    """
    needed_params = 'step', 'order', 'zpd_index', 'calib_coeff', 'filter_name', 'exposure_time'
        
    def __init__(self, interf, err=None, axis=None, params=None, **kwargs):
        """Init method.


        :param interf: A 1d numpy.ndarray interferogram in counts (not
          counts/s)

        :param err: (Optional) Error vector. A 1d numpy.ndarray (default None).

        :param axis: (optional) A 1d numpy.ndarray axis (default None)
          with the same size as vector.

        :param params: (Optional) A dict containing observation
          parameters (default None).

        :param kwargs: (Optional) Keyword arguments, can be used to
          supply observation parameters not included in the params
          dict. These parameters take precedence over the parameters
          supplied in the params dictionnary.

        """       
        orb.core.Vector1d.__init__(self, interf, axis=axis, err=err, params=params, **kwargs)

        if self.params.zpd_index < 0 or self.params.zpd_index >= self.dimx:
            raise ValueError('zpd must be in the interferogram')

        # opd axis (in cm) is automatically computed from the parameters
        opdaxis = 1e-7 * (np.arange(self.dimx) * self.params.step
                - (self.params.step * self.params.zpd_index)) * self.params.calib_coeff
        if self.axis is None:
            self.axis = orb.core.Axis(opdaxis)
        elif not np.allclose(opdaxis, self.axis.data):
            raise Exception('provided axis is inconsistent with the opd axis computed from the observation parameters')
        
        if self.axis.dimx != self.dimx:
            raise ValueError('axis must have the same size as the interferogram')
        
    def crop(self, xmin, xmax):
        """Crop data. see Vector1d.crop()

        :param xmin: First channel.
        :param xmax: Last channel (not included).

        :return: A new interferogram. Its parameter zpd_index is updated. The
          ZPD must be in the cropped range.
        """
        out = orb.core.Vector1d.crop(self, xmin, xmax, returned_class=orb.core.Vector1d)
        
        if out.axis.data.size <= 1:
            raise ValueError('cropping cannot return an interferogram with less than 2 samples. Use self.data[index] instead.')
        
        if out.params.zpd_index < xmin or out.params.zpd_index >= xmax:
            raise RuntimeError('ZPD is not anymore in the returned interferogram')

        zpd_index = out.params.zpd_index - xmin
        out.params.reset('zpd_index', zpd_index)
        return self.__class__(out)
        
        
    def subtract_mean(self, inplace=False):
        """substraction of the mean of the interferogram where the
        interferogram is not nan

        :param inplace: (Optional) If True, the interferogram is modified. If
          False a copy is made (default False).

        :return: The modified interferogram.
        """
        if not inplace:
            spec = self.copy()
        else:
            spec = self
        spec.data[~np.isnan(spec.data)] -= np.nanmean(spec.data)
        return spec

    def subtract_low_order_poly(self, order=3, inplace=False):
        """low order polynomial substraction to suppress low
        frequency noise

        :param order: (Optional) Polynomial order (beware of high
          order polynomials, default 3).
        :param inplace: (Optional) If True, the interferogram is modified. If
          False a copy is made (default False).

        :return: The modified interferogram.
        """
        if not inplace:
            spec = self.copy()
        else:
            spec = self
        
        spec.data[~np.isnan(spec.data)] -= orb.utils.vector.polyfit1d(
            spec.data, order)[~np.isnan(spec.data)]
        return spec


    def apodize(self, window_type, inplace=False):
        """Apodization of the interferogram

        :param window_type: Name of the apodization function (can be
          'learner95' or a float > 1.)
        :param inplace: (Optional) If True, the interferogram is modified. If
          False a copy is made (default False).

        :return: The apodized interferogram.

        .. warning:: Nothing is done and None is returned if window_type is
          None or the string '1.0'.
        """
        self.assert_params()
        
        if not (0 <= self.params.zpd_index <= self.dimx):
            raise ValueError('zpd index must be >= 0 and <= interferogram size')
        
        # the window is centered on the ZPD and reaches 1 at the longest side
        x = np.arange(self.dimx, dtype=float) - self.params.zpd_index
        x /= max(np.abs(x[0]), np.abs(x[-1]))

        if window_type is None: return
        elif window_type == '1.0' : return
        elif window_type == 'learner95':
            window = orb.utils.fft.learner95_window(x)
        else:
            window = orb.utils.fft.gaussian_window(window_type, x)

        if not inplace:
            spec = self.copy()
        else:
            spec = self
        
        spec.data *= window
        if spec.has_err():
            spec.err *= window

        return spec


    def is_right_sided(self):
        """Check if interferogram is right sided (left side wrt zpd
        shorter than right side)

        :return: True if the ZPD is in the first half of the interferogram.
        """
        return (self.params.zpd_index < self.dimx / 2) # right sided
        

    def symmetric(self):
        """Return an interferogram which is symmetric around the zpd"""
        if self.is_right_sided():
            return self.crop(0, self.params.zpd_index * 2 - 1)
        else:
            shortlen = self.dimx - self.params.zpd_index
            return self.crop(max(self.params.zpd_index - shortlen, 0), self.dimx)

    def multiply_by_mertz_ramp(self, inplace=False):
        """Multiply by Mertz (1976) ramp function to avoid counting
        symmetric samples twice and reduce emission lines contrast wrt
        the background.

        :param inplace: (Optional) If True, the interferogram is modified. If
          False a copy is made (default False).

        :return: The modified interferogram.
        """
        # create ramp
        zeros_vector = np.zeros(self.dimx, dtype=self.data.dtype)

        # the ramp goes from 0 to 2 over the symmetric part (centered on the
        # ZPD) and is equal to 2 over the samples measured only once
        if self.is_right_sided():        
            sym_len = self.params.zpd_index * 2
            zeros_vector[:sym_len] = np.linspace(0,2,sym_len)
            zeros_vector[sym_len:] = 2.
        else:
            sym_len = (self.dimx - self.params.zpd_index) * 2
            zeros_vector[-sym_len:] = np.linspace(0,2,sym_len)
            zeros_vector[:-sym_len] = 2.

        if sym_len > self.dimx / 2.:
            logging.debug('interferogram is mostly symmetric. The use of Mertz ramp should be avoided.')

        if not inplace:
            spec = self.copy()
        else:
            spec = self
        
        spec.data *= zeros_vector
        if spec.has_err():
            spec.err *= zeros_vector

        return spec

    def transform(self):
        """zero padded fft.
          
        :return: A Spectrum instance (or a core.Vector1d instance if
          interferogram is full of zeros or nans)

        .. note:: no phase correction is made here.
        """
        if np.any(np.isnan(self.data)):
            logging.debug('Nan detected in interferogram')
            return orb.core.Vector1d(np.zeros(
                self.dimx, dtype=self.data.dtype) * np.nan)
        if len(np.nonzero(self.data)[0]) == 0:
            logging.debug('interferogram is filled with zeros')
            return orb.core.Vector1d(np.zeros(
                self.dimx, dtype=self.data.dtype))
        
        # zero padding
        zp_nb = self.dimx * 2
        zp_interf = np.zeros(zp_nb, dtype=float)
        zp_interf[:self.dimx] = np.copy(self.data)

        # dft
        interf_fft = scipy.fft.fft(zp_interf)
        
        interf_fft = interf_fft[:self.dimx]
                                    
        # create axis
        if self.has_params():
            axis = orb.core.Axis(orb.utils.spectrum.create_cm1_axis(
                self.dimx, self.params.step, self.params.order,
                corr=self.params.calib_coeff))

        else:
            axis_step = (self.dimx - 1) / 2. / self.dimx
            axis_max = (self.dimx - 1) * axis_step
            axis = orb.core.Axis(np.linspace(0, axis_max, self.dimx))

        # compute err (photon noise)
        if self.has_err():
            err = np.ones_like(self.data, dtype=float) * np.sqrt(np.sum(self.err**2))
        else: err = None
            
        spec = Spectrum(interf_fft, err=err, axis=axis.data, params=self.params)

        # spectrum is flipped if order is even
        if self.has_params():
            if int(self.params.order)&1:
                spec.reverse()

        # zpd shift phase correction. The sign depends on even or odd order.
        if self.has_params():
            if int(self.params.order)&1:
                spec.zpd_shift(-self.params.zpd_index)
            else:
                spec.zpd_shift(self.params.zpd_index)

        return spec

    def get_spectrum(self, mertz=True):
        """Classical spectrum computation method. Returns a Spectrum instance.

        :param mertz: If True, multiply by Mertz ramp. Must be used for assymetric interferograms.
        """
        new_interf = self.copy()
        new_interf.subtract_mean(inplace=True)
        if mertz:
            new_interf.multiply_by_mertz_ramp(inplace=True)
        return new_interf.transform()

    def get_phase(self):
        """Classical phase computation method. Returns a Phase instance."""
        new_interf = self.copy()
        new_interf = new_interf.symmetric()
        new_interf.subtract_mean(inplace=True)
        new_interf.apodize('1.5', inplace=True)
        new_spectrum = new_interf.transform()
        return new_spectrum.get_phase().cleaned()

#################################################
#### CLASS RealInterferogram ####################
#################################################

class RealInterferogram(Interferogram):
    """Class used for an observed interferogram in counts"""
    
    def __init__(self, *args, **kwargs):
        """.. warning:: in principle data unit should be counts (not
          counts / s) so that computed noise value and helpful methods
          keep working. The sky interferogram should not be subtracted
          from the input interferogram. It can be done once the
          interferogram is initialized with the method subtract_sky().

        parameters are the same as the parent Interferogram
        class. Note that, if not supplied in the arguments, the error
        vector (err) which gives the photon noise will be computed as
        sqrt(data)

        important parameters that must supplied in params:

        - pixels: number of integrated pixels (default 1). Must be an
          integer.

        - source_counts: total number of counts in the source. Must be
          a float. Used to estimate the modulation
          efficiency. It the given interferogram is raw (no sky
          subtraction, no combination, no stray light removal...) the
          total number of counts of the source is bascally
          np.sum(data). This raw number will be actualized when
          sky/stray light will be subtracted.

        :param args: Args of :py:class:`~orb.fft.Interferogram`.
        :param kwargs: Kwargs of :py:class:`~orb.fft.Interferogram`.
        """
        Interferogram.__init__(self, *args, **kwargs)

        # check if integrated
        if 'pixels' not in self.params:
            self.params.reset('pixels', 1)
        elif not isinstance(self.params.pixels, int):
            logging.debug('pixels converted to an integer')
            self.params['pixels'] = int(self.params.pixels)

        # check source_counts
        if 'source_counts' not in self.params:
            if np.nanmin(self.data) < 0:
                logging.warning('interferogram may be a combined interferogram. source_counts can be wrong')
            self.params.reset('source_counts', np.sum(np.abs(self.data)))
        elif not isinstance(self.params.source_counts, float):
            raise TypeError('source_counts must be a float')
            
        # compute photon noise
        if not self.has_err(): # supplied err argument should have been
                               # read during Vector1d init. Only
                               # self.err is tested
            if np.nanmin(self.data) < 0:
                logging.warning('interferogram may be a combined interferogram. photon noise can be wrong.')
            
            self.err = np.sqrt(np.abs(self.data))
            

    def math(self, opname, arg=None):
        """Do math operations and update the 'source_counts' value.

        :param opname: math operation, must be a numpy.ufuncs.

        :param arg: If None, no argument is supplied. Else, can be a
          float or a Vector1d instance.

        :return: A new interferogram.
        """
        out = Interferogram.math(self, opname, arg=arg)

        if arg is None:
            source_counts = getattr(np, opname)(self.params.source_counts)
        else:
            try:
                _arg = arg.params.source_counts
            except Exception:
                _arg = arg    
            source_counts = getattr(np, opname)(self.params.source_counts, _arg)
            
        out.params.reset('source_counts', source_counts)
        return out
            
    def subtract_sky(self, sky):
        """Subtract sky interferogram (or any background interferogram). 

        The values of the parameter 'pixels' in both this
        interferogram and the sky interferogram should be set to the
        number of integrated pixels.

        :param sky: Sky interferogram. Must be a RealInterferogram
          instance. It is scaled by the ratio of the numbers of pixels.

        :return: A new interferogram: this interferogram is not modified.
        """
        sky = sky.copy()
        sky.data *= float(self.params.pixels) / float(sky.params.pixels)
        return self.subtract(sky)
        
        
    def combine(self, interf, transmission=None, ratio=None):
        """Combine two interferograms (one from each camera) and return the result

        :param interf: Another Interferogram instance coming from the
          complementary camera.

        :param transmission: (Optional) Must be a Vector1d instance. if None
          supplied, transmission is computed from the combined
          interferogram which may add some noise (default None).

        :param ratio: (Optional) optical transmission ratio self /
          interf. As the beamsplitter and the differential gain of the
          cameras produce a difference in the number of counts
          collected in one camera or the other, the interferograms
          must be corrected for this ratio before being combined. If
          None, this ratio is computed from the provided
          interferograms.
        """
        # project interf
        interf = interf.project(self.axis)

        # compute ratio
        if ratio is None:
            ratio = np.mean(self.data) / np.mean(interf.data)

        corr = 1. - (1. - ratio) / 2.

        comb = self.copy()

        # compute transmission and correct for it
        if transmission is None:
            transmission = self.compute_transmission(interf)

        # combine interferograms
        _comb = (self.get_gvar() / corr - interf.get_gvar() * corr) / transmission.get_gvar()
        
        comb.data = gvar.mean(_comb)
        comb.err = gvar.sdev(_comb)

        del _comb

        # compute photon_noise
        comb.params.reset('source_counts', interf.params.source_counts
                          + self.params.source_counts)
        
        return comb

    def compute_transmission(self, interf):
        """Return the transmission vector computed from the combination of two
        complementary interferograms.

        :param interf: Another Interferogram instance coming from the
          complementary camera.
        """
        NORM_PERCENTILE = 99

        transmission = self.add(interf)
        transmission.data /= np.nanpercentile(transmission.data, NORM_PERCENTILE)
        return transmission                

    def transform(self):
        """Zero padded fft. See Interferogram.transform()

        :return: An orb.fft.RealSpectrum instance.
        """
        out = Interferogram.transform(self)

        return RealSpectrum(out)        


#################################################
#### CLASS Phase ################################
#################################################

class Phase(orb.core.Cm1Vector1d):
    """Phase class
    """
    def cleaned(self, border_ratio=0.):
        """Return a cleaned phase vector with values out of the filter set to
        nan and a median around 0 (modulo pi).
        
        :param border_ratio: (Optional) Relative portion of the phase
          in the filter range removed (can be a negative float,
          default 0.)

        :return: A Phase instance
        """
        zmin, zmax = self.get_filter_bandpass_pix(border_ratio=border_ratio)
        data = np.empty_like(self.data)
        data.fill(np.nan)
        data[zmin:zmax] = orb.utils.fft.clean_phase(self.data[zmin:zmax])
                    
        return Phase(data, axis=self.axis, params=self.params)        

        
    def polyfit(self, deg,
                amplitude=None,
                coeffs=None,
                return_coeffs=False,
                border_ratio=0.1):
        """Polynomial fit of the phase
   
        :param deg: Degree of the fitting polynomial. Must be >= 0.

        :param amplitude: (Optional) Amplitude of the spectrum. Used
          to weight the phase data (default None).

        :param coeffs: (Optional) Used to fix some coefficients to a
          given value. If not None, must be a list of length =
          deg. set a coeff to a np.nan or a None to let the parameter
          free (default None).

        :param return_coeffs: (Optional) If True return (fit
          coefficients, error on coefficients) else return a Phase
          instance representing the fitted phase (default None).

        :param border_ratio: (Optional) relative width on the
          borders of the filter range removed from the fitted values
          (default 0.1)

        """
        self.assert_params()

        if amplitude is not None:
            assert len(amplitude) == self.dimx, 'amplitude vector must have same shape as phase vector'
            
        sigmaref = orb.core.get_shared_filter_file(
            self.params.filter_name).get_phase_fit_ref()
        
        deg = int(deg)
        if deg < 0: raise ValueError('deg must be >= 0')

        if not 0 <= border_ratio < 0.5:
            raise ValueError(
                'border_ratio must be between 0 and 0.5')
            
        cm1_min, cm1_max = self.get_filter_bandpass_cm1()
        
        cm1_border = np.abs(cm1_max - cm1_min) * border_ratio
        cm1_min += cm1_border
        cm1_max -= cm1_border
        
        phase = np.copy(self.data).astype(float)
        ok_phase = phase[int(self.axis(cm1_min)):int(self.axis(cm1_max))]
        if np.any(np.isnan(ok_phase)):
            raise orb.utils.err.FitError('phase contains nans in the filter passband')
        
        ok_axis = self.axis.data.astype(float)[int(self.axis(cm1_min)):int(self.axis(cm1_max))]
        if amplitude is not None:
            ok_amp = amplitude[int(self.axis(cm1_min)):int(self.axis(cm1_max))]
            if np.any(np.isnan(ok_amp)):
                raise orb.utils.err.FitError('amplitude contains nans in the filter passband')
        else:
            ok_amp = np.full_like(ok_phase, 1)
        
            
        # create guess
        guesses = list()
        guess0 = np.nanmean(ok_phase)
        guess1 = np.nanmean(np.diff(ok_phase))
        guesses.append(guess0)
        guesses.append(guess1)        
        if deg > 1:
            for i in range(deg - 1):
                guesses.append(0)
        guesses = np.array(guesses)
        
        if coeffs is not None:
            orb.utils.validate.has_len(coeffs, deg + 1)
            coeffs = np.array(coeffs, dtype=float) # change None by nan
            new_guesses = list()
            for i in range(guesses.size):
                if np.isnan(coeffs[i]):
                    new_guesses.append(guesses[i])
            guesses = np.array(new_guesses)

        # polynomial fit
        # # put the variable parameters at the position of the non fixed
        # # coefficients
        def format_guess(p):
            if coeffs is not None:
                all_p = list()
                ip = 0
                for icoeff in coeffs:
                    if not np.isnan(icoeff):
                        all_p.append(icoeff)
                    else:
                        all_p.append(p[ip])
                        ip += 1
            else:
                all_p = p
            return np.array(all_p)
        
        def model(x, p):
            p = format_guess(p)
            return orb.utils.fft.phase_model(x, sigmaref, p)

        def diff(p):
            # weight = snr = amplitude because in this case noise is
            # distributed, i.e. snr is propto signal
            return (ok_phase - model(ok_axis, p)) * ok_amp

        try:
            _fit = scipy.optimize.leastsq(
                diff, guesses,
                full_output=True)
            pfit = _fit[0]
            pcov = _fit[1]
            perr = np.sqrt(np.diag(pcov) * np.std(_fit[2]['fvec'])**2)
            
        except Exception as e:
            raise orb.utils.err.FitError('Exception occured during phase fit: {}'.format(e))
        
        all_pfit = format_guess(pfit)
        all_perr = format_guess(perr)
        if coeffs is not None:
            all_perr[np.nonzero(~np.isnan(coeffs))] = np.nan
        
        logging.debug('fitted coeffs: {} ({})'.format(all_pfit, all_perr))
        if return_coeffs:
            return all_pfit, all_perr
        else:
            return self.__class__(model(self.axis.data.astype(float), pfit),
                                  self.axis, params=self.params)

    def subtract_low_order_poly(self, deg, border_ratio=0.1):
        """low order polynomial substraction to suppress low
        frequency noise

        :param deg: Degree of the fitting polynomial. Must be >= 0.

        :param border_ratio: (Optional) relative width on the
          borders of the filter range removed from the fitted values
          (default 0.1)

        :return: The residual phase, an orb.fft.Phase instance.
        """
        return self.subtract(orb.core.Vector1d(self.polyfit(deg, border_ratio=border_ratio).project(self.axis)))

#################################################
#### CLASS Spectrum #############################
#################################################

class Spectrum(orb.core.Cm1Vector1d):
    """Spectrum class
    """
    def __init__(self, spectrum, err=None, axis=None, params=None, **kwargs):
        """Init method.

        :param spectrum: A 1d numpy.ndarray vector or the path to a
          file. It is converted to complex if needed.

        :param err: (Optional) A 1d numpy.ndarray with the uncertainties
          (default None).

        :param axis: (optional) A 1d numpy.ndarray axis (default None)
          with the same size as spectrum.
        
        :param params: (Optional) A dict containing additional
          parameters giving access to more methods. The needed params
          are 'step', 'order', 'zpd_index', 'calib_coeff' (default
          None).

        :param kwargs: (Optional) Keyword arguments, can be used to
          supply observation parameters not included in the params
          dict. These parameters take precedence over the parameters
          supplied in the params dictionnary.    
        """
        orb.core.Cm1Vector1d.__init__(self, spectrum, err=err, axis=axis,
                                      params=params, **kwargs)
        
        if not np.iscomplexobj(self.data):
            logging.debug('input spectrum is not complex')
            self.data = self.data.astype(complex)

                   
    def get_phase(self):
        """return phase"""
        nans = np.isnan(self.data)
        _data = np.copy(self.data)
        _data[nans] = 0
        _phase = np.unwrap(np.angle(_data))
        _phase[nans] = np.nan
        return Phase(_phase, axis=self.axis, params=self.params)

    def get_amplitude(self):
        """return amplitude"""
        return np.abs(self.data)

    def get_real(self):
        """Return the real part"""
        return np.copy(self.data.real)

    def get_imag(self):
        """Return the imaginary part"""
        return np.copy(self.data.imag)

    def apodize(self, coeff):
        """Return an apodized spectrum (works well only if spectrum is complex)

        :param coeff: Apodization coefficient (ratio of the FWHM of the
          apodized lines over the original one). Must be > 1.

        :return: A new spectrum. Nans are replaced by 0.
        """
        spec = self.copy()
        if not np.any(np.iscomplex(self.data)):
            logging.warning('spectrum is not complex. Apodizing will not give ideal results')
        spec.data[np.isnan(spec.data)] = 0.
        # the spectrum is mirrored to avoid a discontinuity at the borders,
        # transformed to the interferogram space, multiplied by the window and
        # transformed back
        zp_spec = np.concatenate([spec.data, spec.data[::-1]])
        spec_ifft = scipy.fft.ifft(zp_spec)
        x = np.linspace(0, 1, spec.dimx)
        x = np.concatenate([x, x[::-1]])
        w = orb.utils.fft.gaussian_window(coeff, x)
        spec.data = scipy.fft.fft(spec_ifft * w)[:spec.dimx]
        if not np.any(np.iscomplex(self.data)):
            spec.data.imag.fill(0.)
        return spec


    def get_fwhm(self):
        """Return the estimate of the FWHM based on the observation parameters"""
        return orb.utils.spectrum.compute_line_fwhm(
            self.dimx - self.params['zpd_index'],
            self.params['step'], self.params['order'],
            self.params['calib_coeff_orig'],
            wavenumber=self.params['wavenumber'])

    
    def inverse_transform(self):
        """Return the inverse transform of the spectrum. This should be the
        exact inverse transform of Interferogram.transform()

        Only spectra with a null imaginary part are handled.
        """
        spec = self.copy()
        spec.data[np.isnan(spec.data)] = 0.
        if np.any(np.iscomplex(spec.data)):
            raise NotImplementedError(
                'inverse transform of a complex spectrum is not implemented')

        # spectrum is flipped if order is even
        if self.has_params():
            if int(self.params.order)&1:
                spec.reverse()

        spec.data = spec.data.astype(np.complex128)
        
        a = np.concatenate((spec.data, np.zeros(spec.dimx)))
        a_ifft = scipy.fft.ifft(a)
        a_interf = np.concatenate(
            (a_ifft[-self.params.zpd_index:], 
             a_ifft[:self.params.step_nb - self.params.zpd_index]))

        # compensate energy lost in the imaginary part !
        a_interf = a_interf.real.astype(float) * 2.
        
        interf = Interferogram(a_interf, params=self.params)
        return interf

    def zpd_shift(self, shift):
        """correct spectrum phase from shifted zpd

        :param shift: Shift of the ZPD in number of samples.

        .. note:: The spectrum is modified in place.
        """
        self.correct_phase(
            np.arange(self.dimx, dtype=float)
            * -1. * shift * np.pi / self.dimx)
        
    def correct_phase(self, phase):
        """Correct spectrum phase

        :param phase: can be a 1d array or a Phase instance.
        """
        if isinstance(phase, Phase):
            phase = phase.project(self.axis).data
        else:
            orb.utils.validate.is_1darray(phase, object_name='phase')
            phase = orb.core.Vector1d(phase, axis=self.axis).data
            
        if phase.shape[0] != self.dimx:
            logging.warning('phase does not have the same size as spectrum. It will be interpolated.')
            phase = orb.utils.vector.interpolate_size(phase, self.dimx, 1)
            
        self.data *= np.exp(-1j * phase)

    def interpolate(self, axis, quality=10, timing=False):
        """Resample spectrum by interpolation over the given axis

        This is a simple wrapper around core.Vector1d.project which
        now integrates all the fft interpolation method when data is
        complex.

        It has been kept for backward compatibility. Please use the
        project method.

        :param axis: New axis. See :py:meth:`orb.core.Vector1d.project`.
        :param quality: (Optional) Zero padding factor, see
          :py:meth:`orb.core.Vector1d.project` (default 10).
        :param timing: (Optional) If True, the computation times are also
          returned (default False).

        :return: A new spectrum
        """
        return self.project(axis, quality=quality, timing=timing)        

    def prepare_fit(self, lines, fmodel='sinc', nofilter=True, **kwargs):
        """Return the input parameters, which can be reused to accelerate
        similar fits.

        :param lines: List of lines to fit: names or wavenumbers in cm-1.
        :param fmodel: (Optional) Line model: 'sinc', 'gaussian',
          'sincgauss', 'sincabs', 'sincphased', 'sincgaussphased' or
          'mertz' (default 'sinc').
        :param nofilter: (Optional) If True, the filter is not part of the
          model and the fit is restricted to the bandpass of the filter. If
          False, the transmission of the filter is added to the model (default
          True).
        :param kwargs: Parameters of the models (e.g. pos_def, pos_cov,
          sigma_guess), see :py:func:`orb.fit._prepare_input_params`. The
          keyword signal_range, in cm-1, restricts the fitted range.

        :return: A tuple (input parameters, kwargs). Both must be passed to
          :py:meth:`~orb.fft.Spectrum.prepared_fit`.
        """
        input_params_start_time = time.time()

        try:
            lines = list(lines)
        except Exception:
            raise TypeError("lines should be a list of lines, e.g. ['Halpha'] or [15534.25] but has type {}".format(type(lines)))

        # compute incident angle theta
        theta = orb.utils.spectrum.corr2theta(
            self.params['calib_coeff'])

        theta_orig = orb.utils.spectrum.corr2theta(
            self.params['calib_coeff_orig'])

        # fmodel
        kwargs['fmodel'] = fmodel

        # signal_range
        if nofilter:
            filter_name = None
            if 'signal_range' in kwargs:
                signal_range = kwargs['signal_range']
                del kwargs['signal_range']
            else:
                signal_range = self.get_filter_bandpass_cm1()

        else:
            filter_name = self.params.filter_name
            if 'signal_range' in kwargs:
                signal_range = kwargs['signal_range']
                del kwargs['signal_range']
            else:
                signal_range = None

        # check kwargs formatting
        def to_tuple(ikey, length=1):
            if isinstance(kwargs[ikey], str):
                kwargs[ikey] = tuple([kwargs[ikey],])
            elif np.isscalar(kwargs[ikey]):
                kwargs[ikey] = tuple([kwargs[ikey],])
            

        for ikey in kwargs:
            if '_def' in ikey:
                to_tuple(ikey)
                # one single definition is shared by all the lines
                if len(kwargs[ikey]) <= 1:
                    kwargs[ikey] = kwargs[ikey] * len(lines)
                
            if '_cov' in ikey:
                to_tuple(ikey)
                
                
        inputparams = orb.fit._prepare_input_params(
            self.params.step_nb,
            lines,
            self.params.step,
            self.params.order,
            self.params.nm_laser,
            theta,
            self.params.zpd_index,
            theta_orig=theta_orig,
            wavenumber=True,
            filter_name=filter_name,
            apodization=self.params.apodization,
            signal_range=signal_range,
            **kwargs)
        
        logging.debug('prepare_fit timing: {}'.format(time.time() - input_params_start_time))
        
        return inputparams.convert(), kwargs

    def prepared_fit(self, inputparams, max_iter=None, nogvar=False,
                     force_positive_flux=True, nofit=False, **kwargs):
        """Run a fit already prepared with prepare_fit() method.

        :param inputparams: Input parameters returned by
          :py:meth:`~orb.fft.Spectrum.prepare_fit`.
        :param max_iter: (Optional) Maximum number of evaluations of the
          model. If None, 300 per line with a minimum of 1000 (default None).
        :param nogvar: (Optional) If True, the results which are
          gvar.GVar instances are not returned, which is faster (default
          False).
        :param force_positive_flux: (Optional) If True, the amplitudes of the
          lines are constrained to be positive (default True).
        :param nofit: (Optional) If True, the parameters are not fitted: the
          results are computed from the guess (default False).
        :param kwargs: Parameters which replace the prepared parameters. Use
          the kwargs returned by :py:meth:`~orb.fft.Spectrum.prepare_fit`.

        :return: The fit results (see
          :py:func:`orb.fit._fit_lines_in_spectrum`), or an empty list if the
          fit failed.

        .. note:: If the broadening obtained with a sincgauss model has no
          valid uncertainty, the spectrum is fitted again with a sinc
          model. In this second fit, force_positive_flux and nofit have their
          default values.
        """
        start_time = time.time()
        kwargs_orig = dict(kwargs)
        
        # compute incident angle theta
        theta = orb.utils.spectrum.corr2theta(
            self.params['calib_coeff'])

        theta_orig = orb.utils.spectrum.corr2theta(
            self.params['calib_coeff_orig'])
        
        # recompute the fwhm guess
        if 'calib_coeff_orig' not in self.params:
            self.params['calib_coeff_orig'] = self.params['calib_coeff']
            
        fwhm_guess_cm1 = self.get_fwhm()

        fwhm_guess = [fwhm_guess_cm1] * inputparams['allparams']['line_nb']
        if not 'fwhm_guess' in kwargs:
            kwargs['fwhm_guess'] = fwhm_guess
        else:
            if 'sinc' in kwargs['fmodel']:
                raise ValueError('fwhm_guess must not be in kwargs. It must be set via theta_orig parameter.')
            if isinstance(kwargs['fwhm_def'], str):
                kwargs['fwhm_def'] = list([kwargs['fwhm_def']]) * inputparams['allparams']['line_nb']
            if np.size(np.squeeze(kwargs['fwhm_guess'])) <= 1:
                kwargs['fwhm_guess'] = np.squeeze(list([np.squeeze(kwargs['fwhm_guess'])]) * inputparams['allparams']['line_nb'])
                
        logging.debug('recomputed fwhm guess: {}'.format(kwargs['fwhm_guess']))
        
        if max_iter is None:
            max_iter = max(300 * inputparams['allparams']['line_nb'], 1000)

        spectrum = np.copy(self.data)
        spectrum[np.isnan(spectrum)] = 0

        err = None
        if self.has_err():
            err = np.copy(self.err)
            err[np.isnan(err)] = 0.
        try:
            warnings.simplefilter('ignore')
            _fit = orb.fit._fit_lines_in_spectrum(
                spectrum, inputparams,
                fit_tol=1e-10,
                compute_mcmc_error=False,
                max_iter=max_iter,
                nogvar=nogvar,
                vector_err=err,
                force_positive_flux=force_positive_flux,
                nofit=nofit,
                **kwargs)
            warnings.simplefilter('default')

        except Exception as e:
            logging.warning('Exception occured during fit: {}'.format(e))
            import traceback
            print((traceback.format_exc()))

            return []

        # handle sincgauss unstability when broadening is too small or SNR is too low

        # check if model is sincgauss
        is_sincgauss = False
        if 'fmodel' in kwargs_orig:
            if kwargs_orig['fmodel'] == 'sincgauss':
                is_sincgauss = True
        else:                        
            for imodel in range(len(inputparams['models'])):
                if inputparams['models'][imodel][0] == orb.fit.Cm1LinesModel:                    
                    if inputparams['params'][imodel]['fmodel'] == 'sincgauss':
                        is_sincgauss = True

        # check fixed sigma parameters
        is_fixed = False
        if is_sincgauss:
            for imodel in range(len(inputparams['models'])):
                if inputparams['models'][imodel][0] == orb.fit.Cm1LinesModel:
                    is_fixed = np.array(inputparams['params'][imodel]['sigma_def']) == 'fixed'
                        
        if (_fit != []
            and is_sincgauss
            and np.any(np.isnan(_fit['broadening_err']) * ~is_fixed)):
            logging.debug('bad sigma value for sincgauss model, fit recomputed with a sinc model')

            # clean kwargs from sigma related params
            new_kwargs = dict(kwargs_orig)
            for ikey in list(new_kwargs.keys()):
                if 'sigma_' in ikey:
                    del new_kwargs[ikey]
                    
            new_kwargs['fmodel'] = 'sinc'

            try:
                new_inputparams = inputparams.convert()
            except AttributeError:
                import copy
                new_inputparams = copy.deepcopy(inputparams)

            # clean inputparams
            for imodel in range(len(new_inputparams['models'])):    
                if new_inputparams['models'][imodel][0] == orb.fit.Cm1LinesModel:
                    for ikey in list(new_inputparams['params'][imodel].keys()):
                        if 'sigma_' in ikey:
                            del new_inputparams['params'][imodel][ikey]

            # force_positive_flux and nofit are not transmitted to this fit
            return self.prepared_fit(
                new_inputparams, max_iter=max_iter,
                nogvar=nogvar, **new_kwargs)


        del spectrum
                
        logging.debug('total fit timing: {}'.format(time.time() - start_time))
        
        return _fit
        
    def fit(self, lines, fmodel='sinc', nofilter=True,
            max_iter=None, nogvar=False, force_positive_flux=True,
            nofit=False, **kwargs):
        """Fit lines in a spectrum

        Wrapper around orb.fit.fit_lines_in_spectrum.

        :param lines: lines to fit.

        :param fmodel: (Optional) Line model, see
          :py:meth:`~orb.fft.Spectrum.prepare_fit` (default 'sinc').

        :param nofilter: (Optional) If False, the filter transmission is part
          of the model (default True).

        :param max_iter: (Optional) Maximum number of iterations (default None)

        :param nogvar: (Optional) If True, the results which are gvar.GVar
          instances are not returned (default False).

        :param force_positive_flux: (Optional) If True, the amplitudes of the
          lines are constrained to be positive (default True).

        :param nofit: (Optional) If True, the parameters are not fitted: the
          results are computed from the guess (default False).

        :param kwargs: kwargs used by orb.fit.fit_lines_in_spectrum.

        :return: The fit results (see
          :py:func:`orb.fit._fit_lines_in_spectrum`), or an empty list if the
          fit failed, for instance when max_iter is reached.
        """
        if 'snr_guess' in kwargs:
            logging.warning(
                "snr_guess is deprecated. It's value is not used anymore")
            kwargs.pop('snr_guess')
        
        kwargs_orig = dict(kwargs)

        # prepare input params
        kwargs_orig = dict(kwargs)
        inputparams, kwargs = self.prepare_fit(
            lines, fmodel=fmodel, nofilter=nofilter, **kwargs)

        fit = self.prepared_fit(
            inputparams, max_iter=max_iter, nogvar=nogvar,
            force_positive_flux=force_positive_flux, nofit=nofit,
            **kwargs)
        
        return fit


    def _get_lines_cm1(self, lines):
        """Return the wavenumbers of a line or a list of lines.

        :param lines: Line names or wavenumbers in cm-1 (or a list of them).

        :return: An array of wavenumbers in cm-1.
        """
        try:
            orb.utils.validate.is_iterable(lines)
        except Exception:
            lines = [lines,]

        lines_cm1 = list()
        for iline in lines:
            if isinstance(iline, str):
                iline = orb.core.Lines().get_line_cm1(iline)
            lines_cm1.append(iline)

        return np.array(lines_cm1, dtype=float)

    def prepare_velocity_estimate(self, lines, vel_range, precision=10):
        """Compute the parameters of
        :py:meth:`~orb.fft.Spectrum.estimate_velocity_prepared`. They depend
        only on the lines and on the axis of the spectrum and can be reused.

        :param lines: List of lines: names or wavenumbers in cm-1.

        :param vel_range: A tuple (vel_min, vel_max) of the range of
          velocities to try in km/s.

        :param precision: (Optional) Number of tested velocities by channel
          (default 10).

        :return: A tuple (combs, velocities, filter range in pixels,
          wavenumbers of the lines, oversampling ratio, precision).

        .. note:: The attribute `oversampling_ratio`, needed by the other
          estimation methods, is set by this method.
        """

        lines_cm1 = self._get_lines_cm1(lines)
        
        self.oversampling_ratio = (self.params.zpd_index
                                   / (self.params.step_nb - self.params.zpd_index) + 1)
        combs, vels = orb.utils.fit.prepare_combs(lines_cm1, self.axis.data, vel_range,
                                                  self.oversampling_ratio, precision)
        return combs, vels, self.axis(self.params.filter_range).astype(int), lines_cm1, self.oversampling_ratio, precision

    def estimate_velocity_prepared(self, combs, vels, precision, filter_range_pix,
                                   lines_cm1, max_comps=1, threshold=1, prod=True,
                                   return_score=False, clean=False):
        """Estimate the velocities of the emission components from the parameters
        computed with :py:meth:`~orb.fft.Spectrum.prepare_velocity_estimate`.

        :param combs: List of combs, one by tested velocity.

        :param vels: Tested velocities in km/s.

        :param precision: Number of tested velocities by channel.

        :param filter_range_pix: Range of the filter in pixels.

        :param lines_cm1: Wavenumbers of the lines.

        :param max_comps: (Optional) Maximum number of components to detect
          (default 1).

        :param threshold: (Optional) Detection threshold as a factor of the
          std of the score (default 1).

        :param prod: (Optional) If True, the score is the product of the
          scores of the lines. If False, it is their sum (default True).

        :param return_score: (Optional) If True, the scores of the components
          are also returned (default False).

        :param clean: (Optional) If True, unresolved components are removed
          (default False).

        :return: See :py:func:`orb.utils.fit.estimate_velocity_prepared`.
        """
        return orb.utils.fit.estimate_velocity_prepared(
            self.data.real, vels, combs, precision, filter_range_pix, max_comps,
            lines_cm1, self.axis.data, self.oversampling_ratio,
            threshold=threshold, prod=prod, return_score=return_score, clean=clean)

    def estimate_parameters(self, lines=None, vel_range=(-2000,2000), max_comps=1, precision=10,
                            threshold=1, prod=True, return_score=False, clean=False,
                            return_fit=False):

        """Detect and estimate the most probable velocities and
        fluxes of a set of emission lines. Multiple components (same
        set of emission lines, different velocities) can be detected

        :param lines: Emission lines to fit (must be in cm-1 if the
          cube is in wavenumber. must be in nm otherwise).

        :param vel_range: A tuple (vel_min, vel_max) of the range of
          velocities to try.

        :param max_comps: Maximum number of components to detect. The
          number of detected components can be lower.

        :param precision: (Optional) Number of tested velocities by channel
          (default 10).

        :param threshold: Detection threshold as a factor of the std
          of the calculated score.

        :param prod: (Optional) If True, the score of a velocity is the
          product of the scores of the lines (all the lines must be present).
          If False, it is their sum (default True).

        :param return_score: (Optional) If True, the scores of the components
          are also returned (default False).

        :param clean: (Optional) If True, unresolved components are removed
          (default False).

        :param return_fit: (Optional) If True, the result of a fit with fixed
          velocities, equal to the estimated ones, is returned instead of the
          estimated parameters (default False).

        :return: A tuple (velocities in km/s, fluxes), or (velocities, fluxes,
          scores) if return_score is True. The velocities of the components
          which are not detected are set to nan.
        """
        Lines = orb.core.Lines()

        if lines is None:
            lines = Lines.get_lines_in_filter(self.params.filter_nm_min,
                                              self.params.filter_nm_max)
        if np.all([isinstance(lines, str)]):
            lines = Lines.convert_lines_name(lines)
        else:
            logging.warning('lines passed as float')

        
        (combs, vels, filter_range_pix,
         lines_cm1, oversampling_ratio, precision) = self.prepare_velocity_estimate(
             lines, vel_range, precision=precision)

        vel = self.estimate_velocity_prepared(combs, vels, precision, filter_range_pix,
                                              lines_cm1,
                                              max_comps=max_comps, threshold=threshold,
                                              prod=prod, return_score=return_score, clean=clean)
        if return_score:
            vel, score = vel

        # fit the amplitudes only: the lines are shifted at the estimated
        # velocities and their positions are fixed
        if return_fit:
            _, params = self.get_autofit_parameters(velocities=vel, lines=lines)

            fluxes = self.estimate_flux(lines, vel, max_comps=max_comps, return_amp=True)
            fluxes = np.concatenate(fluxes)
            params['pos_def'] = 'fixed'
            params.pop('pos_cov')
            lines_cm1 = list()
            ilines_cm1 = Lines.get_line_cm1(lines)
            for ivel in vel:
                lines_cm1.append(ilines_cm1 + orb.utils.spectrum.line_shift(
                    ivel, ilines_cm1, wavenumber=True, relativistic=False))
            params['lines'] = np.concatenate(lines_cm1)
            fit = self.fit(fmodel='sinc', nofit=False, **params)
            
            return fit
        
        fluxes = self.estimate_flux(lines, vel, max_comps=max_comps)

        if return_score:
            return vel, fluxes, score
        
        return vel, fluxes


    
    def get_autofit_parameters(self, velocities=None, lines=None, fmodel='sinc'):
        """Return a set of common fit definitions for multiple components.

        :param velocities: Tuple of velocities (the number of
          velocities defines the number of components)

        :param lines: If None, lines are automatically choosen in the
          filter range. Lines must be passed as a list of strings.

        :param fmodel: (Optional) Line model. If 'sincgauss' the definition of
          the broadening is added: one value shared by all the lines, with a
          guess at 10 km/s (default 'sinc').

        :return: A tuple (lines, params) where lines is the list of lines of
          one component and params a dict of keyword arguments for
          :py:meth:`~orb.fft.Spectrum.fit`.

        .. note:: The lines of a component share the same velocity. The flux
          ratios [NII]6583/[NII]6548 and [OIII]5007/[OIII]4959 are fixed to
          their theoretical values if both lines are passed.
        """
        params = dict()
        Lines = orb.core.Lines()

        # check velocities
        if velocities is None:
            velocities = tuple((0., ))
            
        velocities = np.atleast_1d(velocities)

        oks = ~np.isnan(velocities)
        
        if np.sum(oks) == 0: raise Exception('all velocity components are NaN')
        ncomp = np.sum(oks)
        velocities = velocities[oks]

            
        # find lines in filter
        if lines is None:
            lines = Lines.get_lines_in_filter(self.params.filter_nm_min,
                                              self.params.filter_nm_max)

        check_amp = False
        
        _lines = list()
        for iline in lines:
            if isinstance(iline, str):
                _lines.append(Lines.convert_lines_name([iline,])[0])
                check_amp = True
            else:
                _lines.append(iline)
                logging.warning(f'{iline} passed as float')
        lines = _lines

        if not check_amp:
            logging.warning('all lines passed as float: amplitude constraints on known doublets cannot be set automatically')

        lines_cm1 = self._get_lines_cm1(lines)
        
        if 'filter_name' not in self.params:
            filter_name = 'unknown_filter'
        else:
            filter_name = self.params.filter_name

        # check for doublet with known ratios
        amp_def = list()
        amp_guess = list()
        
        for i, ivel in zip(range(ncomp), velocities):
            # one independent amplitude by line and by component
            _amp_def = np.arange(len(lines)) + i * 100
            _amp_guess = np.ones(len(lines), dtype=float)

            if check_amp:
                if ('[NII]6548' in lines) & ('[NII]6583' in lines):
                    line6548 = lines_cm1[lines.index('[NII]6548')]
                    line6548 += orb.utils.spectrum.line_shift(
                        ivel, line6548, wavenumber=True,
                        relativistic=False)
                    line6583 = lines_cm1[lines.index('[NII]6583')]
                    line6583 += orb.utils.spectrum.line_shift(
                        ivel, line6583, wavenumber=True,
                        relativistic=False)

                    _amp_def[lines.index('[NII]6548')] = lines.index('[NII]6583') + i * 100
                    _amp_guess[lines.index('[NII]6583')] = orb.utils.spectrum.amp_ratio_from_flux_ratio(line6583, line6548, 3.071) # Storey and Zeipen (2000)

                if ('[OIII]4959' in lines) & ('[OIII]5007' in lines):
                    line4959 = lines_cm1[lines.index('[OIII]4959')]
                    line4959 += orb.utils.spectrum.line_shift(
                        ivel, line4959, wavenumber=True,
                        relativistic=False)
                    line5007 = lines_cm1[lines.index('[OIII]5007')]
                    line5007 += orb.utils.spectrum.line_shift(
                        ivel, line5007, wavenumber=True,
                        relativistic=False)

                    _amp_def[lines.index('[OIII]4959')] = lines.index('[OIII]5007') + i * 100
                    _amp_guess[lines.index('[OIII]5007')] = orb.utils.spectrum.amp_ratio_from_flux_ratio(line5007, line4959, 3.013) # Storey and Zeipen (2000)
                
            amp_def.append(_amp_def)
            amp_guess.append(_amp_guess)
        amp_def = np.concatenate(amp_def).astype(str)
        amp_guess = np.concatenate(amp_guess)


        # define wavenumbers for every lines
        pos_def = list()
        for i in range(ncomp):
            pos_def += (str(i),) * len(lines)
        
        # add sigma definition if sincgauss
        all_lines = self._get_lines_cm1(lines * ncomp)
        
        if fmodel == 'sincgauss':
            params['sigma_def'] = list(['1', ]) * len(all_lines)
            params['sigma_guess'] = list([10., ]) * len(all_lines)
                        
        params['lines'] =  all_lines
        params['amp_def'] =  amp_def
        params['amp_guess'] =  amp_guess
        params['pos_def'] = pos_def
        params['pos_cov'] = np.array(velocities)
        params['fwhm_def'] = 'fixed'

        return lines, params
        

    def autofit(self, lines=None, vel_range=[-2000,2000], fmodel='sinc',
                max_comps=1, precision=10,
                threshold=1, prod=True, return_score=False,
                clean=False, **kwargs):
        """Automatic fit of a spectrum.

        Estimate the velocity of the different emission components and fit the spectrum.

        :param lines: Set the lines to fit (for one velocity
          component). If None, common emission lines in the filter are
          automatically choosen.

        :param vel_range: A tuple (vel_min, vel_max) of the range of
          velocities to try.

        :param fmodel: (Optional) Line model (default 'sinc').

        :param max_comps: Maximum number of components to detect. The
          number of detected components can be lower.

        :param precision: (Optional) Number of tested velocities by channel
          (default 10).

        :param threshold: Detection threshold as a factor of the std
          of the calculated score.

        :param prod: (Optional) If True, the score of a velocity is the
          product of the scores of the lines. If False, it is their sum
          (default True).

        :param return_score: (Optional) Not used (default False).

        :param clean: (Optional) If True, unresolved components are removed
          (default False).

        :param kwargs: Kwargs of :py:meth:`~orb.fft.Spectrum.fit`. They
          replace the automatic parameters.

        .. note:: Other parameters are the same as in fit().

        :return: The fit results, see :py:meth:`~orb.fft.Spectrum.fit`.
        """

        if lines is None:
            lines = orb.core.Lines().get_lines_in_filter(
                self.params.filter_nm_min, self.params.filter_nm_max)

        
        vels, fluxes = self.estimate_parameters(lines, vel_range=vel_range,
                                                max_comps=max_comps, precision=precision,
                                                threshold=threshold, prod=prod, clean=clean)
        logging.info('lines: {}'.format(lines))
        logging.info('estimated velocities: {}'.format(vels))

        
        lines, params = self.get_autofit_parameters(
            velocities=vels,
            lines=lines,
            fmodel=fmodel)

        params['fmodel'] = fmodel

        # update params with kwargs
        for ikey in params:
            if ikey in kwargs:
                params[ikey] = kwargs.pop(ikey)
        
        return self.fit(**params, **kwargs)

    
    def estimate_flux(self, lines, vel, max_comps=1, return_amp=False):
        """Provide a fast estimate of the flux of the lines from the estimated
        velocities. See :py:func:`orb.utils.fit.estimate_flux`.

        :param lines: List of lines: names or wavenumbers in cm-1.

        :param vel: List of velocities in km/s, one by component.

        :param max_comps: (Optional) Number of components (default 1).

        :param return_amp: (Optional) If True, amplitudes are returned instead
          of fluxes (default False).

        :return: A list with, for each component, the list of the fluxes of
          the lines. Nans are returned if the velocity of the component is nan.
        """

        lines_cm1 = self._get_lines_cm1(lines)
        
        oversampling_ratio = (self.params.zpd_index
                              / (self.params.step_nb - self.params.zpd_index) + 1)
        fluxes = list()
        for icomp in range(max_comps):
            if np.isnan(vel[icomp]):
                fluxes.append(list([np.nan]) * len(lines))
            else:
                fluxes.append(orb.utils.fit.estimate_flux(
                    self.data.real, self.axis.data, lines_cm1, vel[icomp],
                    self.axis(self.params.filter_range).astype(int), oversampling_ratio, return_amp=return_amp))
        return fluxes

    def clean(self, threshold=None, precision=10, max_iter=1000, cleaned_ils='gaussian', damp=1, oversampling=2, snr_coeff=3):
        """Implementation of the CLEAN algorithm for emission lines spectra.

        Please note that it must be used with great care and is only
        useful to help visual inspection of emission lines spectra, in
        particular to help discover multiple components by eye. It
        does not give more information. On the contrary, it may
        introduce errors and cannot recover absorptions lines since it
        assumes that 1) the background can be modeled as a low order
        polynomial and 2) that the spectrum contains only emission
        lines. It does not recover low SNR lines.

        This implementation is flux conservative.

        :param threshold: indicate a threshold below which the
          remaining lines are not considered. If None, with a real
          spectrum, the SNR is computed from off band data and used as
          a limit: threshold = SNR x snr_coeff.

        :param precision: oversampling factor during peak detection

        :param max_iter: Maximum number of iterations

        :param cleaned_ils: ILS of the cleaned emission lines. Can be 'gaussian' or 'sinc'.

        :param damp: Dampening factor on emission line replacement, must be <= 1.

        :param oversampling: oversampling factor of the resulting
          spectrum. The FWHM of the cleand ILS is reduced by the same
          factor. Help detection of multiple components, but may
          leaves strange results if higher than 2. Note that it does
          not enhance the real resolution and must be used with care.
        
        :param snr_coeff: Used to compute threshold if threshold is
          set to None. See threshold parameter.
        """

        if oversampling == 1:
            spectrum = self.copy()
        else:
            if oversampling < 1: raise Exception('oversampling must be >= 1')
            spectrum = self.project(np.linspace(self.axis.data.min(), self.axis.data.max(),
                                                self.data.size * oversampling))
            spectrum.data = spectrum.data.astype(np.complex128)
            spectrum.axis.data = spectrum.axis.data.astype(np.float64)
            
        original_data = np.copy(spectrum.data)
        xmin, xmax = spectrum.get_filter_bandpass_pix()

        # threshold
        if threshold is None:
            threshold = orb.utils.stats.unbiased_std(
                np.concatenate([spectrum.data[10:xmin-int(spectrum.data.size*0.1)],
                                spectrum.data[xmax+int(spectrum.data.size*0.1):-10]])) * snr_coeff

        # background estimation and subtraction
        background = np.copy(spectrum.data[xmin:xmax].real)
        x = np.arange(background.size)
        ok = np.ones_like(x, dtype=bool)
        for i in range(4):
            c = np.polyfit(x[ok], background[ok], 3)
            ifit = np.polyval(c, x)
            ok = np.abs(background - ifit) < threshold

        background = np.polyval(c, x)
        spectrum.data[xmin:xmax] -= background

        # off-filter regions are removed
        spectrum.data[:xmin] = 0
        spectrum.data[xmax:] = 0


        hr_axis = np.linspace(spectrum.axis.data.min(), spectrum.axis.data.max(), precision*spectrum.axis.data.size)
        hr_spec = spectrum.project(hr_axis)
        data = hr_spec.data.real
        axis = hr_spec.axis.data
        fwhm = spectrum.get_fwhm()

        def get_ils(axis, wave, a, fmodel='sinc'):
            if fmodel == 'gaussian':
                # flux must be conserved
                _fwhm = fwhm / oversampling
                a *= orb.utils.spectrum.sinc1d_flux(a, fwhm) / orb.utils.spectrum.gaussian1d_flux(a, _fwhm)
                return orb.utils.spectrum.gaussian1d(axis, 0, a, wave, _fwhm)

            elif fmodel == 'sinc':
                return orb.utils.spectrum.sinc1d(axis, 0, a, wave, fwhm)
            else: raise Exception("cleaned_ils must be 'gaussian' or 'sinc'")

        data = np.copy(data.real)

        if threshold > data.max(): raise Exception('threshold should be lower than data.max()')

        iloop = 0
        cleaned_spectrum = np.zeros_like(spectrum.data)
        while data.max() > threshold:
            iloop += 1
            if iloop > max_iter:
                logging.warning('maximum number of iterations reached')
                break


            imax = np.argmax(data)
            iamp = data[imax]
            iwave = hr_axis[imax]
            cleaned_spectrum += damp * get_ils(spectrum.axis.data, iwave, iamp, fmodel=cleaned_ils)
            data -= damp * get_ils(axis, iwave, iamp, fmodel='sinc')

        spectrum.data.real = cleaned_spectrum.real
        spectrum.data.real[xmin:xmax] += background
        if np.iscomplexobj(spectrum.data):
            spectrum.data.imag = 0

        return spectrum

#################################################
#### CLASS RealSpectrum #########################
#################################################

class RealSpectrum(Spectrum):
    """Spectrum class computed from real interferograms (in counts)
    """
    def __init__(self, *args, **kwargs):
        """Init method.

        Important parameters that must be supplied in params (if the
        spectrum does not come from Interferogram.transform()):

        - pixels: number of integrated pixels (default 1)

        - source_counts: total number of counts in the source. Must be
          a float. Used to estimate the modulation
          efficiency.

        :param args: Args of :py:class:`~orb.fft.Spectrum`.
        :param kwargs: Kwargs of :py:class:`~orb.fft.Spectrum`.
        """
        Spectrum.__init__(self, *args, **kwargs)
        
        # check if integrated
        if 'pixels' not in self.params:
            self.params.reset('pixels', 1)

        # recompute counts in the original interferogram if needed
        if 'source_counts' not in self.params:
            logging.debug('source_counts not set, computed from spectrum, me computation will be wrong')
            self.params['source_counts'] = self.compute_counts_in_spectrum()
            
        # compute photon noise
        if not self.has_err():
            logging.debug('err vector not supplied, this RealSpectrum, is not real :)')
            #np.ones_like(self.data) * np.sqrt(self.params.source_counts)
            
    def compute_counts_in_spectrum(self):
        """Return the number of counts in the spectrum
        """
        if self.has_err():
            _data = gvar.gvar(np.abs(self.data), np.abs(self.err))
        else:
            _data = np.abs(self.data)
            
        xmin, xmax = self.get_filter_bandpass_pix(border_ratio=-0.05)
        _data[:xmin] = 0
        _data[xmax:] = 0
        counts =  np.sum(_data)
        del _data
        return counts
    
    def compute_me(self):
        """Return the modulation efficiency, computed from the ratio between
        the number of counts in the original interferogram and the
        number of counts in the spectrum.
        """
        _source_counts = gvar.gvar(self.params.source_counts,
                                   np.sqrt(self.params.source_counts))
        _counts_in_spec = self.compute_counts_in_spectrum()
        me = _counts_in_spec / _source_counts
        del _counts_in_spec
        del _source_counts
        return me

    
    def subtract_sky(self, sky):
        """Subtract spectrum interferogram (or any background spectrum).

        :param sky: A spectrum instance.

        The values of the parameter 'pixels' in both this
        interferogram and the sky interferogram should be set to the
        number of integrated pixels.

        :return: A new spectrum: this spectrum is not modified.
        """
        sky = sky.copy()
        sky.data *= float(self.params.pixels) / float(sky.params.pixels)
        return self.subtract(sky)

#################################################
#### CLASS StandardSpectrum #####################
#################################################

class StandardSpectrum(RealSpectrum):
    """Spectrum class for standard spectrum computed from real
    interferograms (in counts).
    
    Spectrum unit should be in counts.
    """

    convert_params = {'AIRMASS':'airmass',
                      'EXPTIME':'exposure_time',
                      'FILTER':'filter_name',
                      'INSTRUME':'instrument',
                      'CAMERA': 'camera'}
    
    def __init__(self, *args, **kwargs):
        """Init method. The parameters are the parameters of
        :py:class:`~orb.fft.RealSpectrum`.

        The following parameters must be defined: OBJECT (name of the standard
        star), instrument and camera. If airmass is not defined it is set to 1.

        :param args: Args of :py:class:`~orb.fft.RealSpectrum`.

        :param kwargs: Kwargs of :py:class:`~orb.fft.RealSpectrum`.
        """
        RealSpectrum.__init__(self, *args, **kwargs)
        self.params.reset('object_name', ''.join(
            self.params.OBJECT.strip().split()).upper())
        self.params.reset('instrument', self.params.instrument.lower())
        
        self.params.reset(
            'camera', orb.utils.misc.convert_camera_parameter(
                self.params.camera))

        if not self.has_param('airmass'):
            logging.debug('airmass not set, automatically set to 1')
            self.params['airmass'] = 1.
    

    def get_standard(self):
        """Return the standard spectrum
        """
        std = orb.photometry.Standard(self.params.object_name,
                                      instrument=self.params.instrument)
        airmass = self.params.airmass
        if np.size(airmass) > 1:
            airmass = np.nanmedian(airmass)
        else:
            airmass = float(airmass)
            
        sim = std.simulate_measured_flux(
            self.params.filter_name, self.axis,
            camera_index=self.params.camera,
            modulated=True, airmass=airmass)

        assert np.all(np.isclose(sim.axis.data - self.axis.data, 0)), 'axes must be equal'
        
        sim.data[np.isnan(sim.data)] = 0

        return sim

    def to_counts_s(self):
        """Return spectrum in counts/s
        """
        spe = self.copy()
        spe.data /= self.dimx * self.params.exposure_time # data unit changed to counts/s
        spe.data[np.isnan(spe.data)] = 0
        return spe

    def compute_flux_correction_vector(self, deg=None, resolution=None, return_residual=False):
        """Compute flux correction vector by fitting a simulated model of the
        standard star on the observed spectrum.

        :param deg: (Optional) Degree of the fitted polynomial. If None, it is
          read in the filter file (default None).
        :param resolution: (Optional) Resolution at which both spectra are
          compared. If None, it is read in the filter file (default None).
        :param return_residual: (Optional) If True, the normalized ratio of
          the observed spectrum over the simulated one is also returned
          (default False).

        :return: The correction vector, an orb.core.Cm1Vector1d instance with a
          mean of 1 in the filter, or a tuple (vector, ratio) if
          return_residual is True.
        """
        def model(_sim, *p):
            m = _sim * np.polynomial.polynomial.polyval(np.arange(_sim.size), p)
            return np.array(m, dtype=float)

        ff = orb.core.FilterFile(self.params.filter_name)
        
        if deg is None:
            deg = int(ff.params.flux_correction_order)
        logging.info('flux correction fitted with an order {} polynomial'.format(deg))
        
        if resolution is None:
            resolution = int(ff.params.flux_correction_resolution)
        logging.info('flux correction fitted with a resolution R={}'.format(resolution))
            
        sim = self.get_standard().change_resolution(resolution) # standard flux in counts/s
               
        spe = self.to_counts_s().change_resolution(resolution)

        
        xmin, xmax = self.get_filter_bandpass_pix(
            border_ratio=0.1)
        
        sim.data[:xmin] = sim.data[xmin]
        sim.data[xmax:] = sim.data[xmax]
        spe.data[:xmin] = sim.data[xmin]
        spe.data[xmax:] = sim.data[xmax]

        # channels out of the filter have no weight in the fit
        sigma = np.ones_like(spe.data, dtype=float)
        sigma[:xmin] = 1e7
        sigma[xmax:] = 1e7
        
        fit = scipy.optimize.curve_fit(
            model, sim.data, spe.data,
            p0=np.ones(deg+1, dtype=float)/10.,
            sigma=sigma)
        
        poly = np.polynomial.polynomial.polyval(
            np.arange(sim.dimx), fit[0])

        # this is not a real residual but the fitted data so that both
        # the residual and the fitted polynomial can be plotted
        # together directly.
        if return_residual: 
            residual = spe.copy()
            residual.data /= sim.data
            residual.data[:xmin] = np.nan
            residual.data[xmax:] = np.nan
            residual.data /= np.nanmean(poly[xmin:xmax])

        poly /= np.nanmean(poly[xmin:xmax])
        poly[:xmin] = poly[xmin]
        poly[xmax:] = poly[xmax]

        # smooth polynomial on the borders
        poly = orb.utils.vector.smooth(poly, deg=int(0.10*poly.size))
        
        eps = orb.core.Cm1Vector1d(
            poly, axis=self.axis, params=self.params)

        if not return_residual:
            return eps
        else:
            return eps, residual

#################################################
#### CLASS PhaseMaps ############################
#################################################
class PhaseMaps(orb.core.Tools):
    """Manage the phase maps computed by ORBS, i.e. the maps of the
    coefficients of the polynomial fitted on the phase of each pixel.

    The phase maps may be binned. The attributes `phase_maps` and
    `phase_maps_err` contain the maps as they were computed. The unbinned
    maps are obtained by interpolation.
    """

    phase_maps = None

    def __init__(self, phase_maps_path,
                 overwrite=False, indexer=None, **kwargs):
        """Initialize PhaseMaps class.

        :param phase_maps_path: path to the hdf5 file containing the
          phase maps.
      
        :param overwrite: (Optional) If True existing FITS files will
          be overwritten (default False).

        :param indexer: (Optional) Must be a :py:class:`core.Indexer`
          instance. If not None created files can be indexed by this
          instance.    

        :param kwargs: Kwargs are :meth:`core.Tools` properties.
        """
        with orb.utils.io.open_hdf5(phase_maps_path, 'r') as f:
            if 'instrument' not in f.attrs:
                raise Exception('instrument not in cube attributes')
            
            instrument = f.attrs['instrument']
            if not isinstance(instrument, str):
                instrument = instrument.decode()
                
            kwargs['instrument'] = instrument

        orb.core.Tools.__init__(self, **kwargs)
        self.params = orb.core.ROParams()
        
        self.overwrite = overwrite
        self.indexer = indexer

        self.dimx_unbinned = self.config['CAM1_DETECTOR_SIZE_X']
        self.dimy_unbinned = self.config['CAM1_DETECTOR_SIZE_Y']

        self.phase_maps = list()
        self.phase_maps_err = list()
        with orb.utils.io.open_hdf5(phase_maps_path, 'r') as f:
            self.phase_maps_path = phase_maps_path
            if 'calibration_coeff_map' in f:
                self.calibration_coeff_map = f['calibration_coeff_map'][:]
            else: 
                self.calibration_coeff_map = f['phase_maps_coeff_map'][:]
            if 'cm1_axis' in f:
                self.axis = f['cm1_axis'][:]
            else:
                self.axis = f['phase_maps_cm1_axis'][:]
                
            self.theta_map = orb.utils.spectrum.corr2theta(
                self.calibration_coeff_map)
            
            loaded = False
            iorder = 0
            while not loaded:
                ipm_path ='phase_map_{}'.format(iorder)
                ipm_path_err ='phase_map_err_{}'.format(iorder)
                if ipm_path in f:
                    ipm_mean = f[ipm_path][:]
                    if ipm_path_err in f:
                        ipm_sdev = f[ipm_path_err][:]
                        self.phase_maps.append(ipm_mean)
                        self.phase_maps_err.append(ipm_sdev)
                        
                    else: raise ValueError('Badly formatted phase maps file')
                else:
                    loaded = True
                    continue
                iorder += 1

            if len(self.phase_maps) == 0: raise ValueError('No phase maps in phase map file')

            # add params
            for ikey in list(f.attrs.keys()):
                self.params[ikey] = f.attrs[ikey]


        self.sigmaref = orb.core.FilterFile(str(self.params.filter_name)).get_phase_fit_ref()
        
        # detect binning
        self.dimx = self.phase_maps[0].shape[0]
        self.dimy = self.phase_maps[0].shape[1]
        
        binx = int(self.dimx_unbinned/self.dimx)
        biny = int(self.dimy_unbinned/self.dimy)
        if binx != biny: raise Exception('Binning along x and y axes is different ({} != {})'.format(binx, biny))
        else: self.binning = binx

        logging.info('Phase maps loaded : order {}, shape ({}, {}), binning {}'.format(
            len(self.phase_maps) - 1, self.dimx, self.dimy, self.binning))

        self._compute_unbinned_maps()

    def _compute_unbinned_maps(self):
        """Compute unbinnned maps"""
        # unbin maps
        self.unbinned_maps = list()
        self.unbinned_maps_err = list()
        
        for iorder in range(len(self.phase_maps)):
            self.unbinned_maps.append(orb.utils.image.unbin_image(
                gvar.mean(self.phase_maps[iorder]),
                self.dimx_unbinned, self.dimy_unbinned))
            self.unbinned_maps_err.append(orb.utils.image.unbin_image(
                gvar.sdev(self.phase_maps[iorder]),
                self.dimx_unbinned, self.dimy_unbinned))

        self.unbinned_calibration_coeff_map = orb.utils.image.unbin_image(
            self.calibration_coeff_map,
            self.dimx_unbinned, self.dimy_unbinned)
        
    def _isvalid_order(self, order):
        """Validate order

        :param order: Polynomial order

        :return: True. An exception is raised if the order is not valid.
        """
        if not isinstance(order, int): raise TypeError('order must be an integer')
        order = int(order)
        if order in range(len(self.phase_maps)):
            return True
        else:
            raise ValueError('order must be between 0 and {}'.format(len(self.phase_maps)))

    def get_map(self, order):
        """Return map of a given order

        :param order: Polynomial order
        """
        if self._isvalid_order(order):
            return np.copy(self.phase_maps[order])

    def get_map_err(self, order):
        """Return map uncertainty of a given order

        :param order: Polynomial order
        """
        if self._isvalid_order(order):
            return np.copy(self.phase_maps_err[order])

    def get_mapped_model(self, order):
        """Return mapped model

        :param order: Polynomial order of the map

        :return: A tuple (model, error) where model is the map fitted with
          Zernike polynomials of degree 5.
        """
        import orb.utils.stats
        warnings.simplefilter("ignore", category=RuntimeWarning)
        _phase_map = self.get_map(order)
        _phase_map_err = self.get_map_err(order)
        _phase_map_err[_phase_map_err > np.nanmedian(_phase_map_err)
                       + 3 * orb.utils.stats.unbiased_std(
                           _phase_map_err)] = np.nan
        # pixels with a large uncertainty are ignored, the others have all the
        # same weight
        _phase_map[np.isnan(_phase_map_err)] = np.nan
        _phase_map_err[~np.isnan(_phase_map_err)] = 1
        _phase_map_err.fill(1.)

        model, err, _ = orb.utils.image.fit_map_zernike(_phase_map, 1/_phase_map_err, 5)
        
        return model, err

    def modelize(self):
        """Replace phase maps by their model inplace
        """
        model, err = self.get_mapped_model(0)
        self.phase_maps[0] = model
        
        model, err = self.get_mapped_model(1)
        self.phase_maps[1] = model

        for iorder in range(2, len(self.phase_maps)):
            self.phase_maps[iorder] = (np.ones_like(self.phase_maps[iorder])
                                       * np.nanmean(self.phase_maps[iorder]))
        self._compute_unbinned_maps()


    def reverse_polarity(self):
        """Add pi to the order 0 phase map to reverse polarity of the
        corrected spectrum.
        """
        self.phase_maps[0] += np.pi
        self._compute_unbinned_maps()


    def get_coeffs(self, x, y, unbin=False):
        """Return coeffs at position x, y in the maps. x, y are binned
        position by default (set unbin to True to get real positions
        on the detector)

        :param x: X position (dectector position)
        :param y: Y position (dectector position)

        :param unbin: If True, positions are unbinned position
          (i.e. real positions on the detector) (default False).
        """
        x, y = self.validate_xy(x, y, unbin=unbin)
        
        coeffs = list()
        for iorder in range(len(self.phase_maps)):
            if unbin:
                coeffs.append(self.unbinned_maps[iorder][x, y])
            else:
                coeffs.append(self.phase_maps[iorder][x, y])
                
        return coeffs

    def validate_xy(self, x, y, unbin=False):
        """Check that a position is in the phase maps.

        :param x: X position

        :param y: Y position

        :param unbin: (Optional) If True, the position is given in unbinned
          pixels (default False).

        :return: A tuple (x, y) of integers. An exception is raised if the
          position is not valid.
        """
        x = int(x)
        y = int(y)
        if unbin:
            orb.utils.validate.index(x, 0, self.dimx_unbinned, clip=False)
            orb.utils.validate.index(y, 0, self.dimy_unbinned, clip=False)
        else:
            orb.utils.validate.index(x, 0, self.dimx, clip=False)
            orb.utils.validate.index(y, 0, self.dimy, clip=False)
        return x, y
    
    def get_phase(self, x, y, unbin=False, coeffs=None):
        """Return a phase instance at position x, y in the maps. x, y are
        binned position by default (set unbin to True to get real
        positions on the detector)
        
        :param x: X position (dectector position)
        :param y: Y position (dectector position)

        :param unbin: If True, positions are unbinned position
          (i.e. real positions on the detector) (default False).

        :param coeffs: Used to set some coefficients to a given
          value. If not None, must be a list of length = order. set a
          coeff to a np.nan to use the phase map value.
        """
        _coeffs = self.get_coeffs(x, y, unbin=unbin)
        if coeffs is not None:
            orb.utils.validate.has_len(coeffs, len(self.phase_maps))
            for i in range(len(coeffs)):
                if coeffs[i] is not None:
                    if not np.isnan(coeffs[i]):
                        _coeffs[i] = coeffs[i]

        x, y = self.validate_xy(x, y, unbin=unbin)
        if unbin:
            ctheta = 1. / self.unbinned_calibration_coeff_map[x, y]
        else:
            ctheta = 1. / self.calibration_coeff_map[x, y]


        model = orb.utils.fft.phase_model(self.axis, self.sigmaref, _coeffs)
        return Phase(
            model.astype(float),
            axis=self.axis, params=self.params)
        
    def get_phase_column(self, x, y_min, y_max, unbin=False):
        """Return the phase of all the pixels of a part of a column as an
        array of shape (y_max - y_min, axis size).

        This is much faster than calling :py:meth:`~get_phase` for each
        pixel.

        :param x: X position (detector position)

        :param y_min: First Y position

        :param y_max: Last Y position (excluded)

        :param unbin: If True, positions are unbinned position
          (i.e. real positions on the detector) (default False).
        """
        self.validate_xy(x, y_min, unbin=unbin)
        self.validate_xy(x, y_max - 1, unbin=unbin)
        maps = self.unbinned_maps if unbin else self.phase_maps
        coeffs = np.array([imap[int(x), int(y_min):int(y_max)] for imap in maps])
        return orb.utils.fft.phase_model(
            self.axis, self.sigmaref, coeffs).astype(float)

    def generate_phase_cube(self, path, coeffs=None, x_range=None, y_range=None, silent=False):
        """Generate a phase cube from the given phase maps.

        :param path: Path to the output FITS file. If None, no file is
          written.
        :param coeffs: Used to set some coefficients to a given
          value. If not None, must be a list of length = order. set a
          coeff to a np.nan to use the phase map value.
        :param x_range: (Optional) A tuple (xmin, xmax) in binned pixels. If
          None, all the pixels are computed (default None).
        :param y_range: (Optional) A tuple (ymin, ymax) in binned pixels. If
          None, all the pixels are computed (default None).
        :param silent: (Optional) If True, no progress bar is displayed
          (default False).

        :return: The phase cube, a numpy.ndarray.
        """
        
        if x_range is None:
            x_range = (0, self.dimx)
        if y_range is None:
            y_range = (0, self.dimy)

        phase_cube = np.empty((x_range[1] - x_range[0],
                               y_range[1] - y_range[0],
                               self.axis.size), dtype=float)
        phase_cube.fill(np.nan)


        if not silent:
            progress = orb.core.ProgressBar(self.dimx)
            
        for ii in range(x_range[0],  x_range[1]):
            if not silent:
                progress.update(
                    ii, info="computing column {}/{}".format(ii, self.dimx))
                
            for ij in range(y_range[0],  y_range[1]):
                phase_cube[ii - x_range[0], ij - y_range[0], :] = self.get_phase(
                    ii, ij, coeffs=coeffs).data
                
        if not silent:
            progress.end()

        if path is not None:
            orb.utils.io.write_fits(path, phase_cube, overwrite=True)
            
        return phase_cube
        
    
    def unwrap_phase_map_0(self):
        """Unwrap order 0 phase map.


        Phase is defined modulo pi/2. The Unwrapping is a
        reconstruction of the phase so that the distance between two
        neighboor pixels is always less than pi/4. Then the real phase
        pattern can be recovered and fitted easily.
    
        The idea is the same as with np.unwrap() but in 2D, on a
        possibly very noisy map, where a naive 2d unwrapping cannot be
        done.
        """
        self.phase_map_order_0_unwraped = orb.utils.image.unwrap_phase_map0(
            np.copy(self.phase_maps[0]))
        
        # Save unwraped map
        phase_map_path = self._get_phase_map_path(0, phase_map_type='unwraped')

        orb.utils.io.write_fits(phase_map_path,
                            orb.utils.image.unbin_image(
                                np.copy(self.phase_map_order_0_unwraped),
                                self.dimx_unbinned,
                                self.dimy_unbinned), 
                            fits_header=self._get_phase_map_header(
                                0, phase_map_type='unwraped'),
                            overwrite=True)
        if self.indexer is not None:
            self.indexer['phase_map_unwraped_0'] = phase_map_path


#################################################
#### CLASS HighOrderPhaseMaps ###################
#################################################

class HighOrderPhaseCube(orb.core.Data):
    """Manage the high order phase of a filter.

    The data is a cube of shape (dimx, dimy, number of coefficients): each
    layer is a low resolution map of a coefficient of the phase polynomial,
    highest order first. The maps are interpolated at any position of the
    detector of the camera 1 (in unbinned pixels).

    .. seealso:: :py:meth:`orb.core.FilterFile.get_high_order_phase`
    """
    
    
    def __init__(self, *args, **kwargs):
        """Init the cube and the interpolation functions of the maps. The
        parameters are the parameters of :py:class:`orb.core.Data`.

        :param args: Args of :py:class:`orb.core.Data`.

        :param kwargs: Kwargs of :py:class:`orb.core.Data`.
        """
        super().__init__(*args, **kwargs)
        self.config = orb.core.Tools(self.params.instrument).config
        self.full_shape = (self.config['CAM1_DETECTOR_SIZE_X'],
                           self.config['CAM1_DETECTOR_SIZE_Y'])
        
        # position of the centers of the binned pixels in the detector frame
        self.x_map = np.linspace(0, self.full_shape[0], self.dimx, endpoint=False)
        self.x_map += np.diff(self.x_map)[0] / 2.
        self.y_map = np.linspace(0, self.full_shape[1], self.dimy, endpoint=False)
        self.y_map += np.diff(self.y_map)[0] / 2.
        self.maps = list()
        for i in range(self.dimz):
            self.maps.append(orb.utils.vector.Interp2d(
                self.x_map, self.y_map, self.data[:,:,i]))
            
        
    def get_phase_coeffs(self, x, y):
        """Return the coefficients of the phase polynomial at a given position,
        highest order first (as expected by numpy.polyval).

        :param x: X position in unbinned pixels

        :param y: Y position in unbinned pixels
        """
        return [imap(x, y) for imap in self.maps]
            
    def get_phase(self, x, y, asarr=False, axis=None):
        """Return the phase at a given position.

        :param x: X position in unbinned pixels

        :param y: Y position in unbinned pixels

        :param asarr: (Optional) If True, a numpy.ndarray is returned instead
          of an orb.fft.Phase instance (default False).

        :param axis: (Optional) Axis in cm-1 on which the phase is computed
          (numpy.ndarray or orb.core.Axis). If None, the axis stored in the
          parameter phase_axis is used (default None).

        :return: An orb.fft.Phase instance or a numpy.ndarray.
        """
        if axis is None:
            axis = self.params.phase_axis.astype(float)
        else:
            if isinstance(axis, orb.core.Axis):
                axis = axis.data
            assert isinstance(axis, np.ndarray), 'axis must be a numpy.ndarray or a orb.core.Axis instance'
            axis = axis.astype(float)
            
        arr = np.polyval(self.get_phase_coeffs(x, y), axis).astype(float)
        if asarr:
            return arr
        else:
            return orb.fft.Phase(arr, axis=axis, params=self.params)
        
    def get_map(self, order):
        """Return the map of a coefficient of the phase polynomial.

        :param order: Order of the coefficient (0 is the constant term).
        """
        return self.maps[-(order+1)](self.x_map, self.y_map)
    
    def generate_phase_cube(self, path, dimx, dimy, axis=None):
        """Generate a phase cube which covers the whole detector.

        :param path: Path to the output FITS file. If None, no file is
          written.

        :param dimx: Number of pixels of the cube along the X axis

        :param dimy: Number of pixels of the cube along the Y axis

        :param axis: (Optional) Axis in cm-1 (numpy.ndarray). If None, the
          axis stored in the parameter phase_axis is used (default None).

        :return: The phase cube, a numpy.ndarray.
        """
        if axis is None:
            axis = self.params.phase_axis.astype(float)
            
        x_map = np.linspace(0, self.full_shape[0], dimx, endpoint=False)
        x_map += np.diff(x_map)[0] / 2.
        y_map = np.linspace(0, self.full_shape[1], dimy, endpoint=False)
        y_map += np.diff(y_map)[0] / 2.
        
        phase_cube = np.empty((x_map.size, y_map.size, axis.shape[0]), dtype=float)
        phase_cube.fill(np.nan)
        progress = orb.core.ProgressBar(x_map.size)
        for ii in range(x_map.size):
            progress.update(ii)
            for ij in range(y_map.size):
                phase_cube[ii,ij] = self.get_phase(x_map[ii], y_map[ij], asarr=True, axis=axis)
        progress.end()
        if path is not None:
            orb.utils.io.write_fits(path, phase_cube, overwrite=True)
        return phase_cube

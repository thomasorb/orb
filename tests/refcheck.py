"""Numerical reference ("golden values") helper shared by the ORB, ORBS and
ORCS test suites.

Each test computes a few numbers or small arrays and hands them to the
``ref`` fixture::

    def test_something(ref):
        ref.check('velocity', fit['velocity'], rtol=1e-4)

The first time (or when run with ``pytest --update-reference``) the value is
stored in ``tests/reference/<test module>.npz``. On the following runs the
computed value is compared to the stored one. This fixes the numerical
results of the code so that any refactoring, optimization or library update
can be checked against the previous behaviour.

The same file is copied verbatim in the ``tests`` folder of the three
packages.
"""
import os

import numpy as np
import pytest


def _to_array(value):
    """Convert a value (scalar, sequence, array, string) to a numpy array
    that can be stored in a npz file without pickling."""
    if isinstance(value, (str, bytes)):
        return np.array(value)
    arr = np.asarray(value)
    if arr.dtype == object:
        arr = np.array(arr.tolist(), dtype=float)
    if arr.dtype.kind in 'US':
        return arr
    if arr.dtype.kind == 'b':
        return arr
    if arr.dtype.kind == 'c':
        return arr.astype(np.complex128)
    return arr.astype(np.float64)


def _assert_close(key, value, expected, rtol, atol):
    """Like numpy.testing.assert_allclose but atol can be an array (not
    supported by all the versions of numpy) and NaNs/infs must match."""
    atol = np.broadcast_to(np.asarray(atol, dtype=float), expected.shape)
    finite = np.isfinite(expected) & np.isfinite(value)
    same_special = np.zeros(expected.shape, dtype=bool)
    special = ~finite
    with np.errstate(invalid='ignore'):
        same_special[special] = (
            (np.isnan(expected[special]) & np.isnan(value[special]))
            | (expected[special] == value[special]))
    diff = np.zeros(expected.shape, dtype=float)
    diff[finite] = np.abs(value[finite] - expected[finite])
    tol = np.zeros(expected.shape, dtype=float)
    tol[finite] = atol[finite] + rtol * np.abs(expected[finite])
    bad = (finite & (diff > tol)) | (special & ~same_special)
    if np.any(bad):
        index = np.unravel_index(np.argmax(np.where(bad, diff + 1., 0.)),
                                 expected.shape)
        pytest.fail(
            '{}: {} / {} values differ from the reference (rtol={:g}). '
            'Worst at index {}: {!r} instead of {!r} (tolerance {:g})'.format(
                key, int(np.sum(bad)), expected.size, rtol,
                tuple(int(i) for i in index), value[index], expected[index],
                tol[index]), pytrace=False)


class ReferenceStore(object):
    """Store and compare the reference values of one test module."""

    def __init__(self, path, update):
        self.path = path
        self.update = bool(update)
        self.stored = dict()
        self.modified = False
        if os.path.exists(self.path):
            with np.load(self.path, allow_pickle=False) as data:
                self.stored = {key: data[key] for key in data.files}

    def check(self, key, value, rtol=1e-7, atol=None):
        value = _to_array(value)
        if self.update:
            self.stored[key] = value
            self.modified = True
            return
        if key not in self.stored:
            pytest.fail('no reference value for {} in {}: run pytest '
                        '--update-reference with the reference version of '
                        'the code'.format(key, os.path.basename(self.path)))
        expected = self.stored[key]
        if value.dtype.kind in 'USb' or expected.dtype.kind in 'USb':
            np.testing.assert_array_equal(value, expected, err_msg=key)
        else:
            assert value.shape == expected.shape, (
                '{}: shape {} differs from reference shape {}'.format(
                    key, value.shape, expected.shape))
            if atol is None:
                # values much smaller than the scale of the array are
                # numerical noise (e.g. 1e-15 instead of 0)
                finite = np.abs(expected[np.isfinite(expected)])
                scale = np.max(finite) if finite.size else 0.
                atol = rtol * 1e-3 * scale
            _assert_close(key, value, expected, rtol, atol)

    def get(self, key):
        """Return the stored reference value (None if it does not exist)."""
        return self.stored.get(key, None)

    def save(self):
        if self.update and self.modified:
            dirname = os.path.dirname(self.path)
            if not os.path.exists(dirname):
                os.makedirs(dirname)
            np.savez_compressed(self.path, **self.stored)


class Reference(object):
    """Reference checker bound to one test."""

    def __init__(self, store, test_name):
        self.store = store
        self.test_name = test_name

    def check(self, key, value, rtol=1e-7, atol=None):
        """Compare value to the stored reference (or store it when pytest
        is run with --update-reference).

        :param key: Name of the value (unique in the test).
        :param value: Scalar, sequence, array or string.
        :param rtol: Relative tolerance.
        :param atol: Absolute tolerance (scalar or array). By default it is set to
          rtol * 1e-3 * max(abs(reference)) so that numerical noise around
          zero is ignored.
        """
        self.store.check('{}::{}'.format(self.test_name, key), value,
                         rtol=rtol, atol=atol)

    def get(self, key):
        """Return the stored reference value of key (None if it does not
        exist yet)."""
        return self.store.get('{}::{}'.format(self.test_name, key))


def add_option(parser):
    parser.addoption(
        '--update-reference', action='store_true', default=False,
        help='(re)write the numerical reference values instead of '
        'checking against them')


@pytest.fixture(scope='module')
def _reference_store(request):
    module_path = str(request.fspath)
    name = os.path.splitext(os.path.basename(module_path))[0]
    path = os.path.join(os.path.dirname(module_path), 'reference',
                        name + '.npz')
    store = ReferenceStore(path, request.config.getoption('--update-reference'))
    yield store
    store.save()


@pytest.fixture
def ref(request, _reference_store):
    """Numerical reference checker (see module documentation)."""
    return Reference(_reference_store, request.node.name)


# fitted parameters and their uncertainty
FIT_PARAMS = (('velocity', 'velocity_err'), ('flux', 'flux_err'),
              ('broadening', 'broadening_err'),
              ('lines_params', 'lines_params_err'))
FIT_SCALAR_KEYS = ('chi2', 'rchi2', 'BIC')


@pytest.fixture
def check_fit(ref):
    """Compare the main outputs of a fit (orb.fit.OutputParams) to the
    reference.

    The result of a minimization is not reproducible at the machine
    precision when the libraries (or the implementation of the models)
    change. A fitted parameter is thus considered as unchanged if it is
    reproduced within a small fraction (sigma_tol) of its own uncertainty or
    within a relative tolerance rtol.
    """
    def _check_fit(fit, prefix='', rtol=1e-4, sigma_tol=0.02, err_rtol=2e-2):
        assert isinstance(fit, dict) and len(fit) > 0, 'fit failed'
        for key, err_key in FIT_PARAMS:
            if key not in fit:
                continue
            atol = None
            if err_key in fit:
                ref.check(prefix + err_key, fit[err_key], rtol=err_rtol)
                ref_err = ref.get(prefix + err_key)
                if ref_err is not None:
                    atol = sigma_tol * np.nan_to_num(np.abs(ref_err))
                    scale = np.nanmax(np.abs(np.asarray(fit[key], dtype=float)))
                    atol = atol + rtol * 1e-3 * scale
            ref.check(prefix + key, fit[key], rtol=rtol, atol=atol)
        if 'fitted_vector' in fit:
            ref.check(prefix + 'fitted_vector', fit['fitted_vector'],
                      rtol=1e-3, atol=1e-3 * np.nanmax(np.abs(fit['fitted_vector'])))
        if 'snr' in fit:
            ref.check(prefix + 'snr', fit['snr'], rtol=err_rtol)
        for key in FIT_SCALAR_KEYS:
            if key in fit:
                ref.check(prefix + key, fit[key], rtol=err_rtol)
    return _check_fit

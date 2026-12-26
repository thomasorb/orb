"""Tests of orb.core: configuration, lines, filters, data containers."""
import os

import numpy as np
import pytest
import gvar

import orb.core
import orb.constants
import orb.utils.io
import orb.utils.spectrum as us


# ---------------------------------------------------------------- Tools
@pytest.mark.parametrize('instrument', ['sitelle', 'spiomm', 'thesee'])
def test_tools_config(ref, instrument):
    tools = orb.core.Tools(instrument=instrument)
    assert tools.instrument == instrument
    keys = sorted(tools.config.keys())
    ref.check('keys', ' '.join(keys))
    numeric = list()
    for key in keys:
        value = tools.config[key]
        if isinstance(value, (bool, str, bytes)) or value is None:
            continue
        try:
            numeric.append(np.atleast_1d(np.array(value, dtype=float)).flatten())
        except (TypeError, ValueError):
            pass
    ref.check('values', np.concatenate(numeric))


def test_tools_no_instrument():
    tools = orb.core.Tools()
    assert tools.instrument is None
    assert os.path.isdir(os.path.dirname(tools._get_orb_data_file_path('x')))


def test_tools_data_files():
    tools = orb.core.Tools(instrument='sitelle')
    for filter_name in tools.filters:
        if 'SPIOMM' in filter_name:
            continue
        assert os.path.exists(tools._get_filter_file_path(filter_name)), filter_name
    for filter_name in ('SN1', 'SN2', 'SN3', 'C1', 'C2', 'C3', 'C4'):
        assert os.path.exists(tools._get_phase_file_path(filter_name))
        assert os.path.exists(tools._get_optics_file_path(filter_name))
    assert os.path.exists(tools._get_sip_file_path(1))
    assert os.path.exists(tools._get_sip_file_path(2))
    assert os.path.exists(tools._get_atmospheric_extinction_file_path())
    assert os.path.exists(tools._get_mirror_transmission_file_path())
    assert os.path.exists(tools._get_quantum_efficiency_file_path(1))
    assert os.path.exists(tools._get_standard_table_path('std_table.orb'))
    standards = tools._get_standard_list()
    assert len(standards) > 10
    for name in standards:
        path, std_type = tools._get_standard_file_path(name)
        assert os.path.exists(path), name
        assert std_type in ('MASSEY', 'CALSPEC', 'MISC', 'OKE'), name


def test_tools_quadrants(ref):
    tools = orb.core.Tools(instrument='sitelle')
    ref.check('quads', np.array([tools._get_quadrant_dims(i, 2048, 2064, 3)
                                 for i in range(9)], dtype=float))


def test_tools_tuning_parameters():
    tools = orb.core.Tools(instrument='sitelle')
    assert tools._get_tuning_parameter('UNKNOWN_PARAM', 12.5) == 12.5


def test_constants(ref):
    names = sorted(name for name in dir(orb.constants) if name.isupper()
                   and isinstance(getattr(orb.constants, name), (int, float)))
    assert len(names) > 5
    ref.check('names', ' '.join(names))
    ref.check('values', [float(getattr(orb.constants, name)) for name in names])


# ---------------------------------------------------------------- Params
def test_params():
    p = orb.core.Params()
    p['a'] = 1
    p.b = 2.5
    assert p.a == 1 and p['b'] == 2.5
    with pytest.raises(KeyError):
        p.unknown
    ro = orb.core.ROParams()
    ro['a'] = 1
    with pytest.raises(Exception):
        ro.a = 2  # attributes are read-only
    ro['a'] = 2  # items can be redefined (only a debug message is logged)
    assert ro.a == 2
    ro.reset('a', 3)
    assert ro.a == 3


def test_params_io(tmp_path):
    p = orb.core.Params()
    p['step'] = 2943.
    p['name'] = 'SN3'
    path = str(tmp_path / 'params')
    p.save(path)
    back = orb.core.Params()
    back.load(path)
    assert back['step'] == 2943.
    name = back['name']  # note: strings are read back as bytes
    assert (name.decode() if isinstance(name, bytes) else name) == 'SN3'


# ---------------------------------------------------------------- Lines
def test_lines(ref):
    lines = orb.core.Lines()
    names = ['Halpha', '[NII]6548', '[NII]6584', '[SII]6717', '[SII]6731',
             'Hbeta', '[OIII]5007', '[OIII]4959', '[OII]3726', '[OII]3729']
    nm = lines.get_line_nm(names)
    ref.check('nm', nm)
    np.testing.assert_allclose(lines.get_line_cm1(names), us.nm2cm1(np.array(nm)))
    assert lines.get_line_nm('Halpha') == nm[0]
    assert lines.get_line_name(nm[0]) == 'Halpha'
    ref.check('all_names', ' '.join(sorted(lines.air_lines_nm.keys())))
    ref.check('all_nm', [lines.air_lines_nm[key]
                         for key in sorted(lines.air_lines_nm.keys())])
    ref.check('round', lines.round_nm2ang(656.2801))


def test_sky_lines(ref):
    lines = orb.core.Lines()
    sky = lines.get_sky_lines(647., 685., 0.5)
    assert len(sky) > 5
    ref.check('sky', np.array(sky, dtype=float))
    ref.check('in_filter', ' '.join(sorted(lines.get_lines_in_filter(647., 685.))))


def test_waves(ref):
    waves = orb.core.Waves(['Halpha', '[NII]6584'], velocity=300.)
    ref.check('nm', waves.get_nm())
    ref.check('cm1', waves.get_cm1())
    ref.check('nm_rest', waves.get_nm_rest())
    ref.check('cm1_rest', waves.get_cm1_rest())


# ---------------------------------------------------------------- FilterFile
@pytest.mark.parametrize('filter_name', [
    'SN1', 'SN2', 'SN3', 'C1', 'C2', 'C3', 'C4', 'FULL'])
def test_filter_file(ref, filter_name):
    ff = orb.core.FilterFile(filter_name)
    ref.check('obs_params', np.array(ff.get_observation_params(), dtype=float))
    ref.check('bandpass', np.array(ff.get_filter_bandpass(), dtype=float))
    ref.check('bandpass_cm1', np.array(ff.get_filter_bandpass_cm1(), dtype=float))
    ref.check('mean', [ff.get_mean_cm1(), ff.get_mean_nm()])
    ref.check('me', ff.get_modulation_efficiency())
    ref.check('phase_fit_order', ff.get_phase_fit_order())
    if filter_name != 'FULL':
        ref.check('phase_fit_ref', ff.get_phase_fit_ref())
    trans = ff.get_transmission(200)
    assert trans.dimx == 200
    ref.check('transmission', trans.data, rtol=1e-6)
    ref.check('transmission_axis', trans.axis.data)
    ref.check('transmission_corr', ff.get_transmission(200, corr=1.04).data,
              rtol=1e-6)
    ref.check('data', ff.data[::25], rtol=1e-6)


def test_filter_file_sky_lines(ref):
    ff = orb.core.FilterFile('SN3')
    sky = ff.get_sky_lines(400)
    ref.check('sky', np.array(sky, dtype=float))


def test_filter_high_order_phase(ref):
    for filter_name in ('SN1', 'SN2', 'SN3'):
        phase = orb.core.FilterFile(filter_name).get_high_order_phase()
        if phase is None:
            ref.check(filter_name, 'none')
            continue
        ref.check(filter_name, phase.data[::20], rtol=1e-6)


# ---------------------------------------------------------------- Data
def _vector(rng, n=60):
    axis = np.linspace(14500., 15500., n)
    data = us.gaussian1d(axis, 1., 5., 15000., 80.) + rng.standard_normal(n) * 0.05
    return orb.core.Vector1d(
        data, axis=axis, err=np.full(n, 0.05),
        params=dict(filter_name='SN3', step=2943., order=8))


def test_data_basics(rng):
    vec = _vector(rng)
    assert vec.dimx == 60 and vec.shape == (60,)
    assert vec.has_err() and vec.has_axis() and vec.has_params()
    assert vec.get_param('step') == 2943.
    assert vec.has_param('order') and not vec.has_param('unknown')
    vec.set_param('new', 3)
    assert vec.params.new == 3
    vec.update_params(dict(other='x'))
    assert vec.params.other == 'x'
    copy = vec.copy()
    copy.data[0] = 1e6
    assert vec.data[0] != 1e6
    g = vec.get_gvar()
    np.testing.assert_allclose(gvar.mean(g), vec.data)
    np.testing.assert_allclose(gvar.sdev(g), vec.err)
    assert vec[3] == vec.data[3]
    mask = np.zeros(60, dtype=bool)
    mask[10:20] = True
    vec.set_mask(mask)
    np.testing.assert_array_equal(vec.get_mask(), mask)
    with pytest.raises(TypeError):
        orb.core.Vector1d(np.zeros((3, 3)))


def test_data_io(tmp_path, rng):
    vec = _vector(rng)
    path = str(tmp_path / 'vector.hdf5')
    vec.writeto(path)
    back = orb.core.Vector1d(path)
    np.testing.assert_allclose(back.data, vec.data)
    np.testing.assert_allclose(back.axis.data, vec.axis.data)
    np.testing.assert_allclose(back.err, vec.err)
    assert back.params.step == 2943. and back.params.filter_name == 'SN3'
    bundle = vec.to_bundle()
    again = orb.core.Vector1d(bundle)
    np.testing.assert_allclose(again.data, vec.data)
    np.testing.assert_allclose(again.axis.data, vec.axis.data)
    fits_path = str(tmp_path / 'vector.fits')
    vec.to_fits(fits_path)
    np.testing.assert_allclose(orb.utils.io.read_fits(fits_path), vec.data)


def test_vector1d_operations(ref, rng):
    vec = _vector(rng)
    other = _vector(rng)
    np.testing.assert_allclose(vec.add(other).data, vec.data + other.data)
    np.testing.assert_allclose(vec.subtract(other).data, vec.data - other.data)
    np.testing.assert_allclose(vec.multiply(other).data, vec.data * other.data)
    np.testing.assert_allclose(vec.multiply(2.).data, vec.data * 2.)
    np.testing.assert_allclose(vec.math('divide', other).data,
                               vec.data / other.data)
    ref.check('add_err', vec.add(other).err)
    ref.check('multiply_err', vec.multiply(other).err, rtol=1e-6)
    ref.check('divide_err', vec.math('divide', other).err, rtol=1e-6)
    ref.check('sum', vec.sum())
    cropped = vec.crop(10, 30)
    assert cropped.dimx == 20
    np.testing.assert_allclose(cropped.data, vec.data[10:30])
    np.testing.assert_allclose(cropped.axis.data, vec.axis.data[10:30])
    new_axis = orb.core.Axis(np.linspace(14600., 15400., 45))
    proj = vec.project(new_axis)
    assert proj.dimx == 45
    ref.check('project', proj.data, rtol=1e-6)
    rev = vec.copy()
    rev.reverse()
    np.testing.assert_allclose(rev.data, vec.data[::-1])


def test_axis(ref):
    data = np.linspace(14500., 15500., 101)
    axis = orb.core.Axis(data)
    np.testing.assert_allclose(axis(15000.), 50.)
    np.testing.assert_allclose(axis.convert(np.array([0., 50., 100.])),
                               [14500., 15000., 15500.])
    with pytest.raises(Exception):
        orb.core.Axis(data[::-1])


def test_cm1vector1d(ref, rng):
    step_nb, zpd = 400, 80
    params = dict(filter_name='SN3', step=2943., order=8, calib_coeff=1.0375,
                  zpd_index=zpd)
    axis = us.create_cm1_axis(step_nb, 2943., 8, corr=1.0375)
    data = us.sinc1d(axis, 0.1, 5., 15100., 12.) + rng.standard_normal(step_nb) * 0.05
    vec = orb.core.Cm1Vector1d(data, params=params)
    np.testing.assert_allclose(vec.axis.data, axis)
    ref.check('bandpass_cm1', np.array(vec.get_filter_bandpass_cm1(), dtype=float))
    ref.check('bandpass_pix', np.array(vec.get_filter_bandpass_pix(), dtype=float))
    ref.check('mean_in_filter', vec.mean_in_filter())
    shifted = vec.velocity_shift(300.)
    ref.check('velocity_shift', shifted.data, rtol=1e-6)
    low = vec.change_resolution(1000.)
    ref.check('change_resolution', low.data, rtol=1e-6)


# ---------------------------------------------------------------- misc classes
def test_progress_bar(capsys):
    progress = orb.core.ProgressBar(10, silent=False)
    for i in range(10):
        progress.update(i, info='step')
    progress.end()
    assert len(capsys.readouterr().out) > 0


def test_indexer(in_tmpdir):
    indexer = orb.core.Indexer(data_prefix='./idx.')
    indexer['key'] = 'file.fits'
    assert indexer['key'] == 'file.fits'
    assert indexer.get_path('key') == 'file.fits'
    other = orb.core.Indexer(data_prefix='./idx.')
    other.load_index()
    assert other['key'] == 'file.fits'


def test_params_file(in_tmpdir):
    pf = orb.core.ParamsFile('params.txt')
    pf.append(dict(a=1, b='text'))
    pf.append(dict(a=2, b='other'))
    back = orb.core.ParamsFile('params.txt', reset=False)
    assert len(back.get_data()) == 2
    assert back[1]['b'] == 'other'

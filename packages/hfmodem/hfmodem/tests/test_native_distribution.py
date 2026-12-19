# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native distribution contracts; synthetic archives are never executed."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

PACKAGE = Path(__file__).resolve().parents[2]


@pytest.fixture
def support():
    spec = importlib.util.spec_from_file_location('build_support', PACKAGE / 'native/build_support.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wheel(tmp_path, *, tag='cp313-abi3-win_amd64', missing=None, extra=None, metadata_tag=None,
          dsp_suffix='.pyd'):
    path = tmp_path / f'hfmodem-0.7.1-{tag}.whl'
    platform = tag.rsplit('-', 1)[1]
    library_suffix = '.dll' if platform == 'win_amd64' else '.dylib' if platform.startswith('macosx_') else '.so'
    names = ['hfmodem/core/_dsp' + dsp_suffix, 'hfmodem/shrike/_p4long_native' + library_suffix,
             'hfmodem/kestrel/banks/_tablefit_native' + library_suffix]
    with zipfile.ZipFile(path, 'w') as archive:
        for name in names:
            if name != missing:
                archive.writestr(name, b'fixture only')
        if extra:
            archive.writestr(extra, b'fixture only')
        archive.writestr('hfmodem-0.7.1.dist-info/WHEEL',
                         f'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {metadata_tag or tag}\n')
    return path


@pytest.mark.parametrize('platform', ['win_amd64', 'macosx_11_0_arm64', 'linux_x86_64'])
@pytest.mark.parametrize('kernel', ['dsp', 'p4long', 'tablefit'])
def test_missing_kernel_rejected(support, tmp_path, kernel, platform):
    dsp_suffix = '.pyd' if platform == 'win_amd64' else '.so'
    artifacts = support.wheel_artifacts('cp313', 'abi3', platform)
    missing = ('hfmodem/core/_dsp' + dsp_suffix if kernel == 'dsp'
               else next(iter(artifacts[kernel])))
    with pytest.raises(ValueError, match='native artifacts'):
        support.validate_wheel(wheel(tmp_path, tag=f'cp313-abi3-{platform}',
                                     missing=missing, dsp_suffix=dsp_suffix), platform)


@pytest.mark.parametrize('tag', ['py3-none-any', 'cp313-cp313-win_amd64', 'cp314-abi3-win_amd64',
                               'cp313-abi3-win32', 'cp313-abi3-win_arm64'])
def test_wrong_abi_or_platform_rejected(support, tmp_path, tag):
    with pytest.raises(ValueError, match='tag'):
        support.validate_wheel(wheel(tmp_path, tag=tag), 'win_amd64')


def test_metadata_and_filename_must_agree(support, tmp_path):
    with pytest.raises(ValueError, match='tag'):
        support.validate_wheel(wheel(tmp_path, metadata_tag='cp313-cp313-win_amd64'), 'win_amd64')


def test_extra_dll_rejected(support, tmp_path):
    with pytest.raises(ValueError, match='native artifacts'):
        support.validate_wheel(wheel(tmp_path, extra='hfmodem/unreviewed.dll'), 'win_amd64')


@pytest.mark.parametrize('dsp_suffix', ['.pyd', '.abi3.pyd'])
def test_complete_native_wheel(support, tmp_path, dsp_suffix):
    assert len(support.validate_wheel(wheel(tmp_path, dsp_suffix=dsp_suffix), 'win_amd64')['artifacts']) == 3


@pytest.mark.parametrize('suffix', ['.abi3.pyd', '.cp313-win_amd64.pyd'])
def test_multiple_dsp_extensions_rejected(support, tmp_path, suffix):
    with pytest.raises(ValueError, match='native artifacts'):
        support.validate_wheel(wheel(tmp_path, extra='hfmodem/core/_dsp' + suffix),
                               'win_amd64')


def test_limited_api_requires_pyo3_proof(support, tmp_path):
    crate = tmp_path / 'native/adapter'
    crate.mkdir(parents=True)
    targets = {'dsp': {'crate': 'native/adapter', 'kind': 'pyo3'}}
    (crate / 'Cargo.toml').write_text('[dependencies]\npyo3 = {version="0.30.1", features=[]}\n')
    assert support.limited_api(tmp_path, targets) is None
    (crate / 'Cargo.toml').write_text('[dependencies]\npyo3 = {version="0.30.1", features=["abi3-py313"]}\n')
    assert support.limited_api(tmp_path, targets) == 'cp313'


@pytest.mark.parametrize('name', ['dsp', 'p4long', 'tablefit'])
def test_pure_or_failed_loader_cannot_pass_station(monkeypatch, name):
    from hfmodem.core import native_capabilities as native
    monkeypatch.setattr(native, 'probe', lambda: {key: {'available': key != name, 'detail': 'DLL load failed'}
                                               for key in ('dsp', 'p4long', 'tablefit')})
    with pytest.raises(RuntimeError, match=name):
        native.require_station()
    report = native.report()
    assert not report['station_ready']
    assert 'replay/development' in report['limits']


def test_preflight_refuses_before_hardware(monkeypatch):
    from hfmodem.core import native_capabilities as native
    from hfmodem.station import preflight
    monkeypatch.setattr(native, 'require_station', lambda: (_ for _ in ()).throw(RuntimeError('missing p4long')))
    check = preflight.Preflight(SimpleNamespace())
    monkeypatch.setattr(check, '_reference', lambda: pytest.fail('opened hardware'))
    assert check.run() != 0


def test_live_station_refuses_before_claim(monkeypatch):
    from hfmodem.core import native_capabilities as native
    from hfmodem.station.process import Station
    monkeypatch.setattr(native, 'require_station', lambda: (_ for _ in ()).throw(RuntimeError('missing tablefit')))
    station = object.__new__(Station)
    station.replay = None
    station.cfg = SimpleNamespace(audio=SimpleNamespace(input="default"))
    with pytest.raises(RuntimeError, match='tablefit'):
        station.own()


@pytest.fixture
def setup_config(monkeypatch):
    import runpy
    import setuptools
    import setuptools_rust
    result = {}
    monkeypatch.setenv('HFMODEM_NATIVE', '1')
    monkeypatch.delenv('HFMODEM_PURE', raising=False)
    monkeypatch.setattr(setuptools, 'setup', lambda **kw: result.update(kw))
    monkeypatch.setattr(setuptools_rust, 'RustExtension', lambda *a, **kw: (a, kw))
    runpy.run_path(str(PACKAGE / 'setup.py'))
    return result


@pytest.mark.parametrize('inplace', [False, True])
def test_native_adapter_defaults_to_release_even_in_place(setup_config, inplace):
    from setuptools import Distribution
    from setuptools_rust.extension import RustExtension
    from setuptools_rust.build import build_rust
    build = build_rust(Distribution())
    build.initialize_options()
    build.inplace = inplace
    for args, kwargs in setup_config['rust_extensions']:
        assert not build._is_debug_build(RustExtension(*args, **kwargs))


@pytest.mark.parametrize('editable', [False, True])
@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('failure', ['cargo', 'build', 'output'])
def test_native_build_must_not_silently_drop_kernel(setup_config, monkeypatch, tmp_path,
                                                  failure, index, editable):
    import shutil
    import subprocess
    from setuptools import Distribution
    build = setup_config['cmdclass']['build_ext'](Distribution())
    build.initialize_options()
    build.build_lib = str(tmp_path)
    build.build_temp = str(tmp_path / 'temp')
    build.editable_mode = editable
    build.finalize_options()
    monkeypatch.setitem(build.build_extension.__globals__, 'HERE', tmp_path)
    monkeypatch.setattr(shutil, 'which', lambda name: None if failure == 'cargo' else '/fake/cargo')
    def run(*args, **kwargs):
        if failure == 'build':
            raise subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(shutil, 'copy2', lambda *args: (_ for _ in ()).throw(FileNotFoundError('missing output')))
    with pytest.raises(RuntimeError, match='required|cargo unavailable'):
        build.build_extension(setup_config['ext_modules'][index])
    assert all(not extension.optional for extension in setup_config['ext_modules'])


@pytest.mark.parametrize('pyo3', [False, True])
def test_editable_cdylibs_use_live_cargo_outputs(setup_config, monkeypatch, tmp_path, pyo3):
    """Exercise the run/copy/output contract, including strict editable mappings."""
    import shutil
    import subprocess
    from setuptools import Distribution

    extensions = setup_config['ext_modules']
    source = tmp_path / 'src/hfmodem'
    dist = Distribution({'ext_modules': extensions, 'packages': ['hfmodem'],
                         'package_dir': {'hfmodem': str(source)}})
    build = setup_config['cmdclass']['build_ext'](dist)
    build.build_lib = str(tmp_path / 'build-lib')
    build.build_temp = str(tmp_path / 'temp')
    build.editable_mode = True
    build.ensure_finalized()
    expected = set()
    if pyo3:
        from setuptools_rust.extension import RustExtension
        extension = RustExtension('hfmodem.core._dsp', py_limited_api=True)
        dist.rust_extensions = [extension]
        dist.command_obj['build_ext'] = build
        rust = build.get_finalized_command('build_rust')
        installed = Path(rust.get_dylib_ext_path(extension, extension.name))
        installed.parent.mkdir(parents=True, exist_ok=True)
        installed.write_bytes(b'PyO3 output')
        expected.add(str(installed))
    monkeypatch.setitem(build.build_extension.__globals__, 'HERE', tmp_path)
    monkeypatch.delenv('CARGO_BUILD_TARGET', raising=False)
    monkeypatch.setattr(shutil, 'which', lambda name: '/fake/cargo')

    outputs = {}
    def cargo(args, **kwargs):
        crate = Path(args[args.index('--manifest-path') + 1]).parent
        suffix = Path(build.get_ext_filename(extensions[0].name)).suffix
        library = 'hfmodem_' + crate.name
        artifact = crate / 'target/release' / (('' if suffix == '.dll' else 'lib') + library + suffix)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b'first cargo build')
        outputs[crate.name] = artifact
    monkeypatch.setattr(subprocess, 'run', cargo)

    build.run()
    mapping = build.get_output_mapping()
    assert set(build.get_outputs()) == set(mapping)
    assert set(mapping.values()) == expected | {str(path) for path in outputs.values()}
    for extension, name in zip(extensions, ('p4long', 'tablefit')):
        regular = str(Path(build.build_lib) / build.get_ext_filename(extension.name))
        assert mapping[regular] == str(outputs[name])
        outputs[name].write_bytes(b'later cargo build')
        assert Path(mapping[regular]).read_bytes() == b'later cargo build'
        installed = source.joinpath(*extension.name.split('.')[1:-1],
                                    Path(build.get_ext_filename(extension.name)).name)
        assert not installed.exists(), 'editable cdylibs must not shadow later cargo builds'


@pytest.mark.parametrize('target', ['aarch64-apple-darwin', 'x86_64-unknown-linux-gnu',
                                  'x86_64-pc-windows-msvc'])
@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('editable', [False, True])
def test_explicit_cargo_target_requires_regular_native_build(setup_config, monkeypatch,
                                                            tmp_path, target, index, editable):
    """A strict mapping cannot make source-based loaders find target/<triple>."""
    import shutil
    import subprocess
    from setuptools import Distribution

    extensions = setup_config['ext_modules']
    build = setup_config['cmdclass']['build_ext'](Distribution({'ext_modules': extensions}))
    build.build_lib = str(tmp_path / 'build-lib')
    build.editable_mode = editable
    build.ensure_finalized()
    monkeypatch.setitem(build.build_extension.__globals__, 'HERE', tmp_path)
    monkeypatch.setenv('CARGO_BUILD_TARGET', target)
    monkeypatch.setattr(shutil, 'which', lambda name: '/fake/cargo')
    extension = extensions[index]
    artifact = build._cargo_output(extension)
    assert artifact.parent.parts[-3:] == ('target', target, 'release')

    commands = []
    def cargo(args, **kwargs):
        commands.append(args)
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b'explicit-target cargo output')
    monkeypatch.setattr(subprocess, 'run', cargo)

    if editable:
        with pytest.raises(RuntimeError, match='editable.*CARGO_BUILD_TARGET.*unset.*wheel'):
            build.build_extension(extension)
        assert not artifact.exists(), 'reject unusable editable targets before building'
    else:
        build.build_extension(extension)
        assert Path(build.get_ext_fullpath(extension.name)).read_bytes() == artifact.read_bytes()
        command, = commands
        if target == 'aarch64-apple-darwin':
            assert command[1] == 'rustc'
            assert command[-3:] == ['--', '-C', 'link-arg=-Wl,-install_name,@loader_path/'
                                    + Path(build.get_ext_filename(extension.name)).name]
        else:
            assert command[1] == 'build' and 'link-arg' not in ' '.join(command)


@pytest.mark.parametrize('error', [ImportError('DLL load failed'), OSError('dependency missing')])
def test_failed_dll_probe_names_target(monkeypatch, error):
    from hfmodem.core import native_capabilities as native
    monkeypatch.setattr(native, '_dsp_smoke', lambda: (_ for _ in ()).throw(error))
    monkeypatch.setattr(native, '_cdylib_smoke', lambda name: name)
    result = native.report()
    assert not result['station_ready']
    assert result['kernels']['dsp']['detail'] == str(error)


def test_raw_dsp_with_python_active_frontend_is_not_ready(monkeypatch):
    from hfmodem.core import native_capabilities as native
    dsp = object()
    selected = SimpleNamespace(_dsp=dsp, ABS_VARIANT=None, NATIVE='native: no')
    monkeypatch.setattr(native, 'import_module', lambda name: dsp if name.endswith('._dsp') else selected)
    with pytest.raises(RuntimeError, match='active front end uses NumPy'):
        native._dsp_smoke()


@pytest.mark.parametrize('platform', ['macosx_11_0_arm64', 'manylinux_2_28_x86_64',
                                     'linux_aarch64', 'musllinux_1_2_x86_64'])
@pytest.mark.parametrize('dsp_suffix', ['.abi3.so', '.so'])
def test_portable_native_matrix(support, tmp_path, platform, dsp_suffix):
    path = wheel(tmp_path, tag=f'cp313-abi3-{platform}', dsp_suffix=dsp_suffix)
    assert len(support.validate_wheel(path, platform)['artifacts']) == 3


@pytest.mark.parametrize('arch,native', [('arm64', True), ('x86_64', False)])
def test_macos_pip_tag_preference_preserves_intel_pure_fallback(arch, native):
    from packaging.tags import Tag, compatible_tags, cpython_tags, mac_platforms
    platforms = list(mac_platforms(version=(11, 0), arch=arch))
    supported = list(cpython_tags((3, 13), abis=['cp313'], platforms=platforms))
    supported += list(compatible_tags((3, 13), interpreter='cp313', platforms=platforms))
    pure = Tag('py3', 'none', 'any')
    apple = Tag('cp313', 'abi3', 'macosx_11_0_arm64')
    assert pure in supported
    assert (apple in supported) == native
    if native:
        assert supported.index(apple) < supported.index(pure)


@pytest.mark.parametrize('platform,suffix', [
    ('win_amd64', '.cp312-win_amd64.pyd'),
    ('win_amd64', '.cp313-win_arm64.pyd'),
    ('win_amd64', '_unrelated.pyd'),
    ('win_amd64', '.cp313-win_amd64.pyd'),
    ('macosx_11_0_arm64', '.cpython-312-darwin.so'),
    ('macosx_11_0_arm64', '.cpython-313-darwin.so'),
    ('macosx_11_0_arm64', '_unrelated.so'),
    ('manylinux_2_28_x86_64', '.cpython-313-aarch64-linux-gnu.so'),
    ('manylinux_2_28_x86_64', '.cpython-313-x86_64-linux-gnu.so'),
    ('linux_aarch64', '_unrelated.so'),
    ('musllinux_1_2_x86_64', '.cpython-313-x86_64-linux-musl.so'),
])
def test_abi3_rejects_unrelated_or_interpreter_specific_extension(support, tmp_path, platform, suffix):
    with pytest.raises(ValueError, match='native artifacts'):
        support.validate_wheel(wheel(tmp_path, tag=f'cp313-abi3-{platform}', dsp_suffix=suffix), platform)


@pytest.mark.parametrize('python', ['cp312', 'cp313'])
@pytest.mark.parametrize('platform,correct,wrong_arch', [
    ('win_amd64', '.cp{version}-win_amd64.pyd', '.cp{version}-win_arm64.pyd'),
    ('macosx_11_0_arm64', '.cpython-{version}-darwin.so', '.cpython-{version}-linux-gnu.so'),
    ('manylinux_2_28_x86_64', '.cpython-{version}-x86_64-linux-gnu.so', '.cpython-{version}-aarch64-linux-gnu.so'),
    ('linux_aarch64', '.cpython-{version}-aarch64-linux-gnu.so', '.cpython-{version}-x86_64-linux-gnu.so'),
    ('musllinux_1_2_x86_64', '.cpython-{version}-x86_64-linux-musl.so', '.cpython-{version}-x86_64-linux-gnu.so'),
])
def test_nonlimited_extension_matches_wheel_tags(support, monkeypatch, tmp_path, python, platform, correct, wrong_arch):
    monkeypatch.setattr(support, 'limited_api', lambda: None)
    tag = f'{python}-{python}-{platform}'
    path = wheel(tmp_path, tag=tag, dsp_suffix=correct.format(version=python[2:]))
    assert support.validate_wheel(path, platform, python_tag=python)['tag'] == tag
    ext = '.pyd' if platform == 'win_amd64' else '.so'
    for suffix in [ext, '.abi3' + ext, '_unrelated' + ext,
                   correct.format(version='311'), wrong_arch.format(version=python[2:])]:
        with pytest.raises(ValueError, match='native artifacts'):
            support.validate_wheel(wheel(tmp_path, tag=tag, dsp_suffix=suffix), platform, python_tag=python)


def test_nonlimited_pyo3_requires_interpreter_specific_tag(support, monkeypatch, tmp_path):
    monkeypatch.setattr(support, 'limited_api', lambda: None)
    result = support.validate_wheel(wheel(tmp_path, tag='cp313-cp313-win_amd64',
                                         dsp_suffix='.cp313-win_amd64.pyd'), 'win_amd64')
    assert result['tag'] == 'cp313-cp313-win_amd64'
    assert 'hfmodem/core/_dsp.cp313-win_amd64.pyd' in result['artifacts']
    with pytest.raises(ValueError, match='tag'):
        support.validate_wheel(wheel(tmp_path), 'win_amd64')

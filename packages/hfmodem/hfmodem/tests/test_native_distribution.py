# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native distribution contracts; synthetic archives are never executed."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

PACKAGE = Path(__file__).resolve().parents[2]
C2_SIZES = (4140, 8280, 12420, 16560, 20700)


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
    names = ['hfmodem/kahu/assets/tables.json', 'hfmodem/core/_dsp' + dsp_suffix,
             'hfmodem/shrike/_p4long_native' + library_suffix,
             'hfmodem/kestrel/banks/_tablefit_native' + library_suffix,
             *(f'hfmodem/shrike/assets/c2-{size}.table.z' for size in C2_SIZES)]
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


def test_missing_ion_tables_rejected(support, tmp_path):
    with pytest.raises(ValueError, match='Ion HF tables missing'):
        support.validate_wheel(wheel(tmp_path, missing=support.ION_TABLES), 'win_amd64')


@pytest.mark.parametrize('size', C2_SIZES)
def test_missing_c2_table_rejected(support, tmp_path, size):
    missing = f'hfmodem/shrike/assets/c2-{size}.table.z'
    with pytest.raises(ValueError, match=f'C2 tables missing.*{size}'):
        support.validate_wheel(wheel(tmp_path, missing=missing), 'win_amd64')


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
    check = preflight.Preflight(SimpleNamespace(protocols={}))
    monkeypatch.setattr(check, '_reference', lambda: pytest.fail('opened hardware'))
    assert check.run() != 0


def test_live_station_refuses_before_claim(monkeypatch):
    from hfmodem.core import native_capabilities as native
    from hfmodem.station.process import Station
    monkeypatch.setattr(native, 'require_station', lambda: (_ for _ in ()).throw(RuntimeError('missing tablefit')))
    station = object.__new__(Station)
    station.replay, station.stops = None, 0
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


@pytest.fixture
def table_build(setup_config, tmp_path, monkeypatch):
    """A scratch package whose table generator exits with a chosen status."""
    import subprocess
    from setuptools import Distribution
    monkeypatch.delenv('HFMODEM_C2_TABLES', raising=False)
    build = setup_config['cmdclass']['build_py'](Distribution())
    build.initialize_options()
    build.build_lib = str(tmp_path / 'lib')
    here = tmp_path / 'package'
    here.mkdir()
    monkeypatch.setitem(build.package_c2_tables.__globals__, 'HERE', here)
    warned, commands = [], []
    monkeypatch.setattr(build, 'warn', warned.append)

    def run(status, *, ion=False):
        def fake(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, status)
        monkeypatch.setattr(subprocess, 'run', fake)
        if ion:
            build.package_ion_tables()
        else:
            build.package_c2_tables()
        return commands[-1]
    return SimpleNamespace(run=run, here=here, warned=warned, assets=tmp_path / 'lib/hfmodem/shrike/assets')


@pytest.fixture
def isolated_build(setup_config, monkeypatch):
    build = setup_config['cmdclass']['build_py']
    absent = "import sys; sys.modules.update(dict.fromkeys(('hfhost', 'creance', 'scipy', 'serial', 'sounddevice')))\n"
    monkeypatch.setitem(build.run.__globals__, 'RUN', absent + build.run.__globals__['RUN'])
    return build


def test_mfsk_table_build(isolated_build, tmp_path):
    import json
    from setuptools import Distribution
    from hfmodem.osprey.t1 import verified

    build = isolated_build(Distribution())
    build.build_lib = str(tmp_path)
    target = tmp_path / 'hfmodem/osprey/T1.json'
    target.parent.mkdir(parents=True)
    build.package_t1()
    assert len(verified(json.loads(target.read_bytes()))) == 16


def test_the_table_build_needs_no_hfmodem_dependency(tmp_path):
    import subprocess
    script = '''
import runpy
import sys
for name in ('hfhost', 'creance', 'scipy', 'serial', 'sounddevice'):
    sys.modules[name] = None
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
'''
    result = subprocess.run([sys.executable, '-c', script, str(PACKAGE / 'native/c2_tables.py'),
                             '--package', str(tmp_path), '--check'], capture_output=True, text=True, timeout=60)
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [f'N={size} packaged=missing' for size in C2_SIZES]


@pytest.mark.parametrize('status', [1, 2, 3])
def test_a_build_without_valid_c2_tables_fails(table_build, status):
    with pytest.raises(RuntimeError, match='SL6-10 C2 tables'):
        table_build.run(status)


@pytest.mark.parametrize('status', [0, 1, 3, -11])
def test_only_provided_ion_tables_are_required(table_build, monkeypatch, tmp_path, status):
    table_build.run(status, ion=True)
    assert 'no Ion HF tables' in table_build.warned[0]
    monkeypatch.setenv('HFMODEM_C2_TABLES', str(tmp_path / 'absent'))
    with pytest.raises(RuntimeError, match='Ion HF tables'):
        table_build.run(status, ion=True)


def test_installing_the_sdist_without_a_compiler_warns_of_the_sl5_limit(table_build, monkeypatch, tmp_path):
    (table_build.here / '_operator_source').mkdir()
    table_build.run(3)
    assert 'limited to PACTOR-4 SL5' in table_build.warned[0]
    with pytest.raises(RuntimeError, match='SL6-10 C2 tables'):
        table_build.run(1)
    monkeypatch.setenv('HFMODEM_C2_TABLES', str(tmp_path / 'absent'))
    with pytest.raises(RuntimeError, match='SL6-10 C2 tables'):
        table_build.run(3)


def test_provided_c2_tables_are_validated_never_generated(table_build, monkeypatch, tmp_path):
    provided = tmp_path / 'provided'
    provided.mkdir()
    (provided / 'c2-4140.table.z').write_bytes(b'shared by the workflow')
    monkeypatch.setenv('HFMODEM_C2_TABLES', str(provided))
    command = table_build.run(0)
    assert command[-3:] == ['--package', str(table_build.assets), '--check']
    assert (table_build.assets / 'c2-4140.table.z').read_bytes() == b'shared by the workflow'


@pytest.mark.skipif(sys.platform == 'win32', reason='Windows reports its platform without the override')
@pytest.mark.parametrize('reported, target, machine, expected', [
    ('macosx-10.13-universal2', None, 'arm64', 'macosx-10.13-arm64'),
    ('macosx-10.13-universal2', None, 'x86_64', 'macosx-10.13-x86_64'),
    ('macosx-10.13-universal2', 'x86_64-apple-darwin', 'arm64', 'macosx-10.13-x86_64'),
    ('macosx-10.13-universal2', 'aarch64-apple-darwin', 'x86_64', 'macosx-10.13-arm64'),
    ('macosx-14.0-arm64', None, 'arm64', 'macosx-14.0-arm64'),
])
def test_wheel_platform_names_the_one_architecture_cargo_builds(
        monkeypatch, request, reported, target, machine, expected):
    import platform
    import sysconfig
    monkeypatch.setenv('_PYTHON_HOST_PLATFORM', reported)
    monkeypatch.setattr(platform, 'machine', lambda: machine)
    if target:
        monkeypatch.setenv('CARGO_BUILD_TARGET', target)
    else:
        monkeypatch.delenv('CARGO_BUILD_TARGET', raising=False)
    request.getfixturevalue('setup_config')
    assert sysconfig.get_platform() == expected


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


@pytest.mark.parametrize('arch', ['x86_64', 'aarch64'])
@pytest.mark.parametrize('system,native', [('manylinux_2_28', True), ('manylinux_2_27', False), ('musllinux_1_2', False)])
def test_linux_pip_tag_preference_preserves_pure_fallback(arch, system, native):
    from packaging.tags import Tag, compatible_tags, cpython_tags
    platforms = [f'{system}_{arch}', f'linux_{arch}']
    supported = list(cpython_tags((3, 13), abis=['cp313'], platforms=platforms))
    supported += list(compatible_tags((3, 13), interpreter='cp313', platforms=platforms))
    pure, linux = Tag('py3', 'none', 'any'), Tag('cp313', 'abi3', f'manylinux_2_28_{arch}')
    assert pure in supported
    assert (linux in supported) == native
    if native:
        assert supported.index(linux) < supported.index(pure)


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


def test_aether_wheel_patterns_and_mercury_graphs(isolated_build, tmp_path, monkeypatch):
    from hashlib import sha256
    from setuptools import Distribution
    from setuptools.command.build_py import build_py
    from hfmodem.osprey import coding

    build = isolated_build(Distribution())
    build.build_lib = str(tmp_path)
    target = tmp_path / 'hfmodem/kite/patterns.bin'
    graphs = tmp_path / 'hfmodem/osprey/graphs.dat'
    for package in ('goshawk', 'kite', 'osprey'):
        (tmp_path / 'hfmodem' / package).mkdir(parents=True)
    monkeypatch.setattr(build_py, 'run', lambda self: None)
    monkeypatch.setattr(build_py, 'get_outputs', lambda self, bytecode: [])
    monkeypatch.setattr(build, 'package_c2_tables', lambda: None)
    monkeypatch.setattr(build, 'package_ion_tables', lambda: None)
    monkeypatch.setitem(build.run.__globals__, 'copy_operator', lambda path: None)
    build.editable_mode = True
    build.run()
    assert not target.exists()
    assert str(target) not in build.get_outputs()
    assert not graphs.exists()
    assert str(graphs) not in build.get_outputs()
    build.editable_mode = False
    build.run()
    assert str(target) in build.get_outputs()
    assert str(graphs) in build.get_outputs()
    assert coding._read(graphs)
    assert sha256(target.read_bytes()).hexdigest() == (
        '16e8c0d20a21b2fda258e1531619410d30e66a5140ec20c3e194598c0be93e7c')

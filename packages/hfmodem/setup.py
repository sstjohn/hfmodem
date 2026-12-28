# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Include the reviewed operator tools and the generated modem tables in distributions."""
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tomllib

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
# An isolated build has none of the dependencies that hfmodem/__init__ imports.
RUN = ("import runpy, sys, types; package = sys.modules['hfmodem'] = types.ModuleType('hfmodem'); "
       "package.__path__ = ['hfmodem']; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")


def operator_source():
    staged = HERE / '_operator_source'
    if staged.is_dir():
        return staged, [p.relative_to(staged).as_posix() for p in staged.rglob('*') if p.is_file()]
    inventory = REPO / 'publish/operator-tools.toml'
    if not inventory.is_file():
        raise RuntimeError('Build from the complete source distribution or release checkout.')
    names = tomllib.loads(inventory.read_text())['operators']['paths']
    return REPO, [name for name in names if not Path(name).name.startswith('test_')
                  and not name.endswith('.md')]


def copy_operator(destination):
    source, names = operator_source()
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'tools':
            raise RuntimeError(f'Invalid operator resource: {name}')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)


class OperatorBuild(build_py):
    def run(self):
        super().run()
        root = HERE if self.editable_mode else Path(self.build_lib).resolve()
        subprocess.run([sys.executable, HERE / 'hfmodem/goshawk/opening.py',
                        root / 'hfmodem/goshawk/_opening.py'], check=True)
        resources = Path(self.build_lib) / 'hfmodem/_operator'
        if resources.exists():
            shutil.rmtree(resources)
        copy_operator(resources)
        if not self.editable_mode:
            self.package_t1()
            subprocess.run([sys.executable, '-c', RUN, 'hfmodem.osprey.coding', root / 'hfmodem/osprey/graphs.dat'],
                           cwd=HERE, check=True)
            subprocess.run([sys.executable, '-c', RUN, 'hfmodem.goshawk.measure', root / 'hfmodem/goshawk/tables.json'],
                           cwd=HERE, check=True)
            self.package_c2_tables()
            self.package_ion_tables()
            subprocess.run([sys.executable, str(HERE / 'hfmodem/kite/patterns.py'),
                            str(self.patterns_path)], check=True)

    @property
    def patterns_path(self):
        return Path(self.build_lib) / 'hfmodem/kite/patterns.bin'

    def package_t1(self):
        target = Path(self.build_lib).resolve() / 'hfmodem/osprey/T1.json'
        subprocess.run([sys.executable, '-c', RUN, 'hfmodem.osprey.t1', str(target)],
                       cwd=HERE, check=True)

    def package_ion_tables(self):
        target = Path(self.build_lib).resolve() / ION_TABLES
        target.unlink(missing_ok=True)
        provided = os.environ.get('HFMODEM_C2_TABLES')
        command = [sys.executable, HERE / 'native/c2_tables.py', '--ion', target]
        if provided:
            command.append(Path(provided) / 'ion.json')
        if subprocess.run(command).returncode == 0 and target.is_file():
            return
        target.unlink(missing_ok=True)
        if provided:
            raise RuntimeError('the provided Ion HF tables did not validate')
        # Only Ion HF needs them. It tries again at its first use, and says what is missing.
        self.warn('this install has no Ion HF tables; every other mode is complete')

    def package_c2_tables(self):
        assets = Path(self.build_lib).resolve() / 'hfmodem/shrike/assets'
        assets.mkdir(parents=True, exist_ok=True)
        provided = os.environ.get('HFMODEM_C2_TABLES')
        for table in Path(provided or HERE / 'hfmodem/shrike/assets').glob('c2-*.table.z'):
            shutil.copy2(table, assets)
        status = subprocess.run(
            [sys.executable, str(HERE / 'native/c2_tables.py'), '--package', str(assets),
             *(['--check'] if provided else ['--timeout', '1800'])]).returncode
        # Installing the source distribution must not demand a compiler; the
        # status is p4c2generated.NO_COMPILER.
        if status == 3 and not provided and (HERE / '_operator_source').is_dir():
            self.warn('no C compiler: this install is limited to PACTOR-4 SL5. For SL6-10, install a '
                      'release wheel, or a compiler and run python -m hfmodem.shrike.p4c2generated')
        elif status:
            raise RuntimeError('required PACTOR-4 SL6-10 C2 tables were not generated or did not validate')

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        opening = str(Path(self.build_lib) / 'hfmodem/goshawk/_opening.py')
        if not self.editable_mode:
            ion = Path(self.build_lib) / ION_TABLES
            if ion.is_file():
                outputs.append(str(ion))
            outputs += [str(self.patterns_path), *(str(Path(self.build_lib) / 'hfmodem' / name)
                                                   for name in ('osprey/T1.json', 'osprey/graphs.dat',
                                                                'goshawk/tables.json'))]
        if opening not in outputs:
            outputs.append(opening)
        return outputs + [str(p) for p in
            (Path(self.build_lib) / 'hfmodem/_operator').rglob('*') if p.is_file()] + [
            str(p) for p in (Path(self.build_lib) / 'hfmodem/shrike/assets').glob('c2-*.table.z')]


class OperatorSdist(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        copy_operator(Path(base_dir) / '_operator_source')


# Pure replay/development builds are explicit; every other build requires all kernels.
pure = os.environ.get('HFMODEM_PURE') == '1' or os.environ.get('HFMODEM_NATIVE') == '0'
sys.path.insert(0, str(HERE / 'native'))
from build_support import ION_TABLES, limited_api
LIMITED_API = limited_api()
TARGETS = tomllib.loads((HERE / 'native/targets.toml').read_text()).values()
# Keyed by the last name component, which is all get_ext_filename sees.
CDYLIBS = {target['module'].rpartition('.')[2]: target
           for target in TARGETS if target['kind'] == 'cdylib'}

if not pure:
    target = os.environ.get('CARGO_BUILD_TARGET', '')
    if sys.platform == 'win32' and (sysconfig.get_platform() != 'win-amd64'
            or sysconfig.get_config_var('Py_GIL_DISABLED')):
        raise RuntimeError('Windows native wheels require x64 GIL-enabled CPython')
    if 'windows' in target and target != 'x86_64-pc-windows-msvc':
        raise RuntimeError('Windows native wheels require x86_64-pc-windows-msvc')
    os.environ.pop('RUSTFLAGS', None)
    os.environ.pop('CARGO_ENCODED_RUSTFLAGS', None)
    if sysconfig.get_platform().endswith('-universal2'):
        # python.org's interpreter carries both architectures; cargo builds one.
        machine = 'x86_64' if target.startswith('x86_64') else 'arm64' if target else platform.machine()
        os.environ['_PYTHON_HOST_PLATFORM'] = sysconfig.get_platform().removesuffix('universal2') + machine

native_options = {}
if not pure:
    from setuptools_rust import Binding, RustExtension

    # native/build_backend.py supplies setuptools-rust in isolated native builds;
    # cargo fetches the locked crates. From packages/hfmodem:
    #   HFMODEM_NATIVE=1 pip install .
    # or in place: HFMODEM_NATIVE=1 python setup.py build_rust --inplace --release
    # setuptools-rust otherwise selects debug for editable/in-place builds.
    # The P3 sampled FIR is generic and instantiated in the adapter: optimising
    # only the engine's dev profile leaves this deadline-critical code slow.
    native_options = {
        'rust_extensions': [RustExtension(target['module'], path=f"{target['crate']}/Cargo.toml",
                                          binding=Binding.PyO3, args=['--locked'],
                                          debug=False,
                                          py_limited_api=bool(LIMITED_API))
                            for target in TARGETS if target['kind'] == 'pyo3'],
        'options': {'bdist_wheel': {'py_limited_api': LIMITED_API}} if LIMITED_API else {},
        'zip_safe': False,
    }


class NativeBuild(build_ext):
    """Required ctypes cdylibs; setuptools-rust builds the PyO3 extension."""

    def get_ext_filename(self, fullname):
        # get_ext_fullpath passes only the last component of the module name.
        if fullname.rpartition('.')[2] not in CDYLIBS:
            return super().get_ext_filename(fullname)
        target = os.environ.get('CARGO_BUILD_TARGET', '')
        platform = ('win32' if 'windows' in target else 'darwin' if 'apple' in target
                    else 'linux') if target else sys.platform
        suffix = '.dll' if platform == 'win32' else '.dylib' if platform == 'darwin' else '.so'
        return os.path.join(*fullname.split('.')) + suffix

    def _cargo_output(self, ext):
        kernel = CDYLIBS[ext.name.rpartition('.')[2]]
        target = os.environ.get('CARGO_BUILD_TARGET', '')
        suffix = Path(self.get_ext_filename(ext.name)).suffix
        return HERE / kernel['crate'] / 'target' / target / 'release' / (
            ('' if suffix == '.dll' else 'lib') + kernel['library'] + suffix)

    def copy_extensions_to_source(self):
        # Editable loaders use Cargo's live output. A copy beside the Python
        # sources would shadow later cargo builds, so there is nothing to copy.
        if self.editable_mode:
            return
        super().copy_extensions_to_source()

    def get_output_mapping(self):
        if not self.editable_mode:
            return super().get_output_mapping()
        # PEP 660 consumers (including strict mode) must see the actual outputs,
        # rather than setuptools' default, nonexistent in-source cdylibs.
        mapping = {os.path.join(self.build_lib, self.get_ext_filename(ext.name)):
                   str(self._cargo_output(ext)) for ext in self.extensions}
        # setuptools-rust installs PyO3 in place but does not report its outputs
        # to editable_wheel. Include its exact ABI filename in strict link trees.
        for ext in getattr(self.distribution, 'rust_extensions', None) or ():
            rust = self.get_finalized_command('build_rust')
            source = Path(rust.get_dylib_ext_path(ext, ext.name))
            relative = Path(*ext.name.split('.')[:-1]) / source.name
            mapping[str(Path(self.build_lib) / relative)] = str(source)
        return mapping

    def build_extension(self, ext):
        # Source-based loaders only search target/release, even in strict mode.
        # Do not report success for target/<triple>/release, which they cannot
        # find once the build environment (and CARGO_BUILD_TARGET) is gone.
        if self.editable_mode and os.environ.get('CARGO_BUILD_TARGET'):
            raise RuntimeError('editable native builds do not support CARGO_BUILD_TARGET; '
                               'unset it or build and install a regular wheel')
        kernel = CDYLIBS[ext.name.rpartition('.')[2]]
        cargo = shutil.which('cargo')
        if cargo is None:
            raise RuntimeError(f'cargo unavailable: {ext.name} is required; install Rust or explicitly select HFMODEM_PURE=1 for replay/development')
        crate = HERE / kernel['crate']
        # ARMv7 cross-builds need the armv7-unknown-linux-gnueabihf target and linker.
        environment = os.environ.copy()
        environment.pop('RUSTFLAGS', None)
        environment.pop('CARGO_ENCODED_RUSTFLAGS', None)
        command = [cargo, 'build', '--release', '--locked',
                   '--manifest-path', str(crate / 'Cargo.toml'),
                   '--target-dir', str(crate / 'target')]
        if Path(self.get_ext_filename(ext.name)).suffix == '.dylib':
            # Rust otherwise embeds its absolute target/release/deps path as
            # LC_ID_DYLIB. Set the installed name at link time, preserving the
            # linker's arm64 ad-hoc signature without post-build rewriting.
            command[1] = 'rustc'
            command += ['--', '-C', 'link-arg=-Wl,-install_name,@loader_path/'
                        + Path(self.get_ext_filename(ext.name)).name]
        try:
            subprocess.run(command, check=True, env=environment)
            source = self._cargo_output(ext)
            if not source.is_file():
                raise FileNotFoundError(f'cargo output missing: {source}')
            if self.editable_mode:
                return
            destination = Path(self.get_ext_fullpath(ext.name))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f'required native kernel {ext.name} failed: {error}') from error


kernels = [] if pure else [Extension(target['module'], [f"{target['crate']}/src/lib.rs"], optional=False)
                           for target in CDYLIBS.values()]

setup(cmdclass={'build_py': OperatorBuild, 'sdist': OperatorSdist, 'build_ext': NativeBuild},
      ext_modules=kernels, **native_options)

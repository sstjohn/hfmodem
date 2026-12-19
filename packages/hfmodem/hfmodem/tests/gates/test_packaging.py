# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""What the wheels actually contain — all of it, not just the parts we look for.

Three packaging defects reached a built wheel in this project, and none was
visible from the source tree, from `git ls-files`, or from a green suite:

  * `packages = ["kestrel"]` is an explicit list, not a prefix. The wheel held
    the top-level modules and no subpackage and no asset at all — no receiver
    constant tables. Fixed by `packages.find` plus `package-data`.
  * `setuptools` reuses `build/lib/`, so a stale package — deleted from disk and
    untracked in git — kept riding along in every wheel built in that tree,
    shadowing current code with a copy that predated several deletions.
  * A wheel inspection that counts the subpackages you expect will not notice a
    stranger. That is how the second one survived being looked at directly.

Hence the shape of this file: assert the **complete** contents and fail on
anything unexpected, rather than assert that the things we want are present. The
first defect is caught by checking what is missing, the second only by checking
what is extra, and the third is why both are spelled out rather than sampled.

`pip wheel` is invoked rather than `build.__main__` because it is what a consumer
runs. It takes a couple of seconds per distribution against a clean tree; if it
takes minutes, see `namespaces = false` in the hfmodem pyproject — discovery
otherwise walks the working corpora, which are tens of gigabytes.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

import pytest

from hfmodem.tests import hermetic

REPO = Path(__file__).resolve().parents[5]

pytestmark = [
    pytest.mark.wheel,
    # `tools/` and not the root `pyproject.toml`: the distribution ships that
    # config, for its testpaths and its markers, so it stopped telling the two
    # trees apart. Building wheels there would also leave `build/` behind in
    # someone else's checkout, which is the litter the second defect above hid in.
    pytest.mark.skipif(not (REPO / "tools").is_dir(),
                       reason="not a source tree (installed-wheel run)"),
]

# The three distributions this monorepo builds, and the one top-level package
# each is allowed to contain.
DISTS = {
    "hfmodem": "hfmodem",
    "hfhost": "hfhost",
    "creance": "creance",
}

# Every subpackage of hfmodem, by equality. Adding one is a deliberate act and has
# to be recorded here; `host` joins this set when the dialects are extracted.
TOP = {"ax25", "bbs", "postoffice", "brubru", "core", "station", "besra", "kestrel", "lanner", "monitor", "sabir", "shrike",
       "bateleur", "winlink", "operator", "_operator", "contact", "macagua", "merlin", "ui"}

# Per protocol, so an explicit-list regression cannot ship a modem's top-level
# modules with nothing under them.
SUB = {
    "ax25": set(),
    "brubru": {"host"},
    # Compact permutation recipes and their reproducible generator sources.
    "shrike": {"assets", "c2proof"},
    "lanner": set(),
    "kestrel": {"arq", "banks", "coding", "host", "rx", "tx", "vara"},
    "besra": {"arq", "burst", "dsp", "fec", "frame", "host", "phy", "sim"},
    "sabir": {"arq", "compress", "dsp", "fec", "floor", "frame", "host", "phy", "sim"},
    # Physical layers are flat; ALE, STANAG 5066 and selcall have subpackages.
    "bateleur": {"ale", "s5066", "selcall"},
}

# Every reviewed non-Python wheel resource, by equality. The compact C2 swap
# recipes travel with the generator and its licence notices. Private recordings
# do not ship in wheels.
WHEEL_DATA = {
    "hfmodem/ui/assets/station_chat.mjs",
    "hfmodem/ui/assets/hfdesk_chat.mjs",
    "hfmodem/shrike/c2proof/cml/cml_generate.c",
    "hfmodem/shrike/c2proof/cml/COPYING.LESSER",
    "hfmodem/shrike/c2proof/NOTICE.md",
} | {f"hfmodem/shrike/assets/c2-{n}.swaps.z" for n in
     (280, 348, 352, 704, 1056, 1160, 1408, 1656, 4140, 8280, 12420, 16560, 20700)}


# Operator bundle is reviewed by exact path; compare its bytes as well below.
import tomllib
_OPERATOR_INVENTORY = tomllib.loads((REPO / 'publish/operator-tools.toml').read_text())['operators']['paths'] if (REPO / 'publish/operator-tools.toml').is_file() else []
OPERATOR_RUNTIME = [name for name in _OPERATOR_INVENTORY
                    if not Path(name).name.startswith('test_') and not name.endswith('.md')]
WHEEL_DATA |= {f'hfmodem/_operator/{name}' for name in OPERATOR_RUNTIME if not name.endswith('.py')}


def test_wheel_operator_bundle_is_exact(wheels):
    wheel = wheels('hfmodem')
    prefix = 'hfmodem/_operator/'
    got = {name[len(prefix):] for name in wheel.namelist() if name.startswith(prefix)}
    assert got == set(OPERATOR_RUNTIME)
    for name in OPERATOR_RUNTIME:
        assert wheel.read(prefix + name) == (REPO / name).read_bytes()


_built: dict[str, zipfile.ZipFile] = {}


def _copy_package(repo: Path, dist: str, target: Path) -> None:
    """The distribution's tracked files only. A published tree has no git and only shipped files."""
    if not (repo / '.git').exists():
        shutil.copytree(repo / 'packages' / dist, target,
                        ignore=shutil.ignore_patterns('build', '*.egg-info', '__pycache__'))
        return
    argv = ['git', '-C', str(repo), 'ls-files', '-z', '--', f'packages/{dist}']
    hermetic.guard.admit(argv, os.environ)
    listed = subprocess.run(argv, check=True, capture_output=True, timeout=60).stdout
    prefix = f'packages/{dist}/'
    for name in filter(None, listed.decode().split('\0')):
        destination = target / name[len(prefix):]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, destination)


def test_a_package_copy_leaves_untracked_files_behind(tmp_path):
    """Each xdist worker builds the wheels from its own copy of packages/. An untracked
    captures tree in a working checkout (31 GB in one) was copied once per worker."""
    repo = tmp_path / 'repo'
    (repo / 'packages/demo/captures').mkdir(parents=True)
    (repo / 'packages/demo/pkg.py').write_text('x = 1\n')
    (repo / 'packages/demo/captures/big.bin').write_bytes(b'\0' * 4096)
    for argv in (['git', 'init', '-q', str(repo)], ['git', '-C', str(repo), 'add', 'packages/demo/pkg.py']):
        hermetic.guard.admit(argv, os.environ)
        subprocess.run(argv, check=True, capture_output=True, timeout=30)
    _copy_package(repo, 'demo', tmp_path / 'copy')
    assert (tmp_path / 'copy/pkg.py').read_text() == 'x = 1\n'
    assert not (tmp_path / 'copy/captures').exists()


@pytest.fixture(scope="session")
def wheels(tmp_path_factory):
    """Every distribution, built once. Each test then asks for the ones it is
    about, rather than being parameterised over all three and skipping two —
    a permanent skip reads exactly like a gate that stopped running."""
    def build(dist: str) -> zipfile.ZipFile:
        if dist not in _built:
            out = tmp_path_factory.mktemp(f"wheel-{dist}")
            source = out / 'source'
            package = source / 'packages' / dist
            _copy_package(REPO, dist, package)
            if dist == 'hfmodem':
                (source / 'publish').mkdir()
                shutil.copy2(REPO / 'publish/operator-tools.toml', source / 'publish/operator-tools.toml')
                for name in _OPERATOR_INVENTORY:
                    target = source / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(REPO / name, target)
            # pip's isolated build environment replaces PYTHONPATH, so the build runs
            # as an admitted site-free probe with pip on its path.
            argv = [sys.executable, "-S", "-m", "pip", "wheel", "--no-deps", "-q",
                    "-w", str(out), str(package)]
            # The pure wheel is the one PyPI receives (publish/ci/release-check.sh),
            # and stays pure in a native run.
            env = dict(os.environ, PYTHONPATH=sysconfig.get_paths()["purelib"],
                       HFMODEM_PURE="1", HFMODEM_NATIVE="1")
            hermetic.guard.admit(argv, env)
            r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                pytest.fail(f"{dist} wheel build failed:\n"
                            f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            built = list(out.glob("*.whl"))
            assert len(built) == 1, f"expected one {dist} wheel, got {built}"
            assert built[0].name.endswith("-py3-none-any.whl"), built[0].name
            _built[dist] = zipfile.ZipFile(built[0])
        return _built[dist]
    return build


@pytest.mark.parametrize("dist", sorted(DISTS))
def test_wheel_has_no_stowaways(dist, wheels):
    """The whole top level, exactly. A stale `build/lib/` shipped for several
    commits precisely because nothing asserted the absence of extras."""
    wheel = wheels(dist)
    top = {n.split("/")[0] for n in wheel.namelist()}
    info = {t for t in top if t.endswith(".dist-info")}
    assert len(info) == 1, f"expected exactly one dist-info in {dist}, got {sorted(info)}"
    pkg = DISTS[dist]
    extra = top - info - {pkg}
    assert not extra, (
        f"unexpected top-level entries in the {dist} wheel: {sorted(extra)}. "
        "A stale build/ is the usual cause — remove it and rebuild.")
    assert pkg in top, f"the package itself is missing from {dist}: {sorted(top)}"


def test_hfmodem_carries_every_subpackage(wheels):
    wheel = wheels("hfmodem")
    got = {n.split("/")[1] for n in wheel.namelist()
           if n.startswith("hfmodem/") and n.count("/") > 1}
    assert got == TOP, (
        f"missing: {sorted(TOP - got)}; unexpected: {sorted(got - TOP)}. "
        "Equality, not containment — a stowaway one level down is what survived last time.")
    for proto, expected in SUB.items():
        prefix = f"hfmodem/{proto}/"
        under = {n.split("/")[2] for n in wheel.namelist()
                 if n.startswith(prefix) and n.count("/") > 2}
        assert under == expected, (
            f"{proto}: missing {sorted(expected - under)}, unexpected {sorted(under - expected)}")


def test_the_hfmodem_wheel_carries_only_reviewed_data(wheels):
    wheel = wheels("hfmodem")
    got = {n for n in wheel.namelist()
           if n.startswith("hfmodem/") and not n.endswith("/")
           and not n.endswith(".py")}
    assert got == WHEEL_DATA, (
        f"missing: {sorted(WHEEL_DATA - got)}; unexpected: {sorted(got - WHEEL_DATA)}. "
        "Missing means package-data stopped matching and the wheel installs a modem "
        "that raises on first transmit. Unexpected means something ships as data "
        "that should be computed — or a stale build/ is riding along; remove it and "
        "rebuild.")


@pytest.mark.parametrize("dist", sorted(DISTS))
def test_wheel_ships_only_package_code_and_declared_data(dist, wheels):
    """Package data is globbed by extension, so notes kept beside a table in
    the source tree stay there. A directory-wide glob would ship them."""
    wheel = wheels(dist)
    undeclared = [n for n in wheel.namelist()
                  if not n.endswith((".py", "/")) and ".dist-info/" not in n
                  and n not in WHEEL_DATA]
    assert not undeclared, f"undeclared files in the {dist} wheel: {undeclared}"


@pytest.mark.parametrize("dist", sorted(DISTS))
@pytest.mark.parametrize("name", ["LICENSE", "NOTICE",
                                  *(f"LICENSES/{p.name}" for p in sorted((REPO / "LICENSES").glob("*.txt")))])
def test_wheel_carries_the_licence(dist, name, wheels):
    """Every package and wheel carries byte-identical root licence texts and NOTICE."""
    canonical = (REPO / name).read_bytes()
    assert (REPO / "packages" / dist / name).read_bytes() == canonical
    wheel = wheels(dist)
    info, = {n.split("/")[0] for n in wheel.namelist() if ".dist-info/" in n}
    path = f"{info}/licenses/{name}"
    assert path in wheel.namelist(), f"no {name} in the {dist} wheel"
    assert wheel.read(path) == canonical, f"{dist}: {path} differs from the root {name}"


def test_hfhost_wheel_is_stdlib_only(wheels):
    """hfhost has to run on a machine with a commercial modem and no numpy, and
    its independence from the modem implementations is what makes creance's
    grading mean anything. Enforced against the built artifact, not the tree."""
    wheel = wheels("hfhost")
    import ast

    banned = {"numpy", "scipy", "sounddevice", "hfmodem", "creance",
              "shrike", "kestrel", "besra", "sabir", "lanner"}
    for name in wheel.namelist():
        if not name.endswith(".py"):
            continue
        tree = ast.parse(wheel.read(name).decode(), filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                roots = [node.module.split(".")[0]] if node.module and node.level == 0 else []
            else:
                continue
            for r in roots:
                assert r not in banned, f"{name} imports {r}"
                assert r in sys.stdlib_module_names or r == "hfhost", (
                    f"{name} imports {r}, which is neither stdlib nor hfhost")


@pytest.mark.parametrize('resources', [True, False], ids=['mounted-face', 'resource-less-api'])
def test_installed_station_face(wheels, tmp_path, resources):
    target = tmp_path / 'installed'
    wheel_paths = [wheels(dist).filename for dist in DISTS]
    # pip's user agent asks any rustc on PATH for its version, and on Linux
    # names the distribution through lsb_release and uname.
    probes = [['rustc', '--version']]
    if sys.platform == 'linux':
        probes += [['lsb_release', '-a'], ['uname', '-rs']]
    for probe in probes:
        hermetic.guard.admit(probe, os.environ, exact=True)
    installed = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                                '--no-compile', '--target', str(target), *wheel_paths],
                               capture_output=True, text=True, timeout=120)
    assert installed.returncode == 0, installed.stdout + installed.stderr
    if not resources:
        shutil.rmtree(target / 'hfmodem/_operator')
    home = tmp_path / 'home'
    home.mkdir()
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'station.toml').write_text('schema=1\n[station]\ncontrol="local"\nregulatory="part97"\n'
                                       'licence="general"\nmycall="N0CALL"\ngrid="EN63"\n')
    script = r'''
import http.client
import json
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from hfmodem.core.config import load
from hfmodem.operator import bootstrap
from hfmodem.station.service import Service
assert Path(bootstrap.__file__).is_relative_to(Path(sys.argv[1]))
resources = sys.argv[3] == 'True'
module = bootstrap.face()
assert (module is not None) == resources
service = Service(Path(sys.argv[2]) / 'station.toml', port=0)
if module is not None:
    assert Path(module.__file__).is_relative_to(Path.home())
    module.mount(service, Path(sys.argv[2]), load(service.station_file))
service.bind()
try:
    connection = http.client.HTTPConnection('127.0.0.1', service.port, timeout=5)
    connection.request('GET', '/')
    response = connection.getresponse()
    body = response.read()
    assert response.status == (200 if resources else 404), body
    if resources:
        assert b'<html' in body.lower()
        connection.request('HEAD', '/')
        response = connection.getresponse()
        assert response.status == 200 and response.read() == b''
        connection.request('GET', '/log.json')
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())['station']['call'] == 'N0CALL'
    else:
        assert json.loads(body)['error'] == 'no face mounted'
    connection.request('GET', '/state')
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read())['service']['state'] == 'starting'
    connection.close()
finally:
    service.close()
'''
    env = dict(os.environ, HOME=str(home), XDG_CACHE_HOME=str(home / 'cache'),
               XDG_DATA_HOME=str(home / 'data'), HFMODEM_DATA_DIR=str(data),
               HFMODEM_STATION=str(data / 'station.toml'), PYTHONDONTWRITEBYTECODE='1')
    # Only the guard's startup on the path, so the source tree cannot stand in for the install.
    env['PYTHONPATH'] = str(hermetic.GUARD)
    result = subprocess.run([sys.executable, '-B', '-c', script, str(target), str(data), str(resources)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr

# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import base64
import hashlib
import io
import json
import shutil
import tarfile

import pytest

from hfmodem.bbs.install import Installer, InstallError, digest, main
from hfmodem.bbs.recipes.lord import write_tree, verify_tree, recipe


def operator_inputs(tmp_path, monkeypatch):
    from dataclasses import replace
    from hfmodem.bbs.install import PinnedInput
    from hfmodem.bbs.recipes import lord_operator
    source = tmp_path/'source.tar.gz'
    source.write_bytes(b'fixture source archive')
    dependency = b'fixture npm tarball'
    integrity = 'sha512-'+base64.b64encode(hashlib.sha512(dependency).digest()).decode()
    inputs = (replace(recipe().inputs[0], sha256=digest(source)),
              PinnedInput('npm-000',hashlib.sha256(dependency).hexdigest(),
                  'https://example.invalid/fixture.tgz',integrity,'MIT'))
    def build(output, supplied):
        assert supplied['lord-source'].read_bytes() == source.read_bytes()
        assert supplied['npm-000'].read_bytes() == dependency
        (output/'tree').mkdir()
        (output/'tree/module.js').write_text('fixture runtime')
        write_tree(output)
        return {'fixture':'offline'}
    definition = replace(recipe(),inputs=inputs,artifacts=('lord-tree.json',),
        builder=build,smoke=lambda *_: None,toolchain=None)
    monkeypatch.setattr(lord_operator,'recipe',lambda: definition)
    cache = tmp_path/'npm-cache'
    key = hashlib.sha512(dependency).hexdigest()
    blob = cache/'_cacache/content-v2/sha512'/key[:2]/key[2:4]/key[4:]
    blob.parent.mkdir(parents=True)
    blob.write_bytes(dependency)
    return source, cache, blob


def test_operator_cache_cli_installs_and_verifies_offline(tmp_path,monkeypatch,capsys):
    import urllib.request
    monkeypatch.setattr(urllib.request,'urlopen',lambda *_: pytest.fail('offline install tried network'))
    source, cache, _ = operator_inputs(tmp_path,monkeypatch)
    root = tmp_path/'bbs'
    assert main(['--root',str(root),'install','lord','--lord-source',str(source),
                 '--npm-cache',str(cache)]) == 0
    installation = json.loads(capsys.readouterr().out)['installation']
    receipt = Installer(root).verify('lord',installation)
    assert receipt['smoke'].startswith('passed with fresh')
    assert not receipt['validated']
    assert not Installer(root).inspect('lord')['enabled']
    assert main(['--root',str(root),'verify','lord','--installation',installation]) == 0


@pytest.mark.parametrize('mutation',['missing','corrupt','symlink','source'])
def test_operator_cache_cli_refuses_bad_inputs(tmp_path,monkeypatch,mutation):
    source, cache, blob = operator_inputs(tmp_path,monkeypatch)
    if mutation == 'missing': blob.unlink()
    elif mutation == 'corrupt': blob.write_bytes(b'drift')
    elif mutation == 'source': source.write_bytes(b'drift')
    else:
        copy = tmp_path/'outside'
        shutil.move(str(blob),copy)
        blob.symlink_to(copy)
    with pytest.raises(SystemExit) as error:
        main(['--root',str(tmp_path/'bbs'),'install','lord','--lord-source',str(source),
              '--npm-cache',str(cache)])
    assert error.value.code == 1
    assert Installer(tmp_path/'bbs').inspect('lord')['versions'] == []


@pytest.mark.parametrize('mutation',[None,'tamper','extra','symlink'])
def test_operator_tree_is_pinned_before_build(tmp_path,monkeypatch,mutation):
    from hfmodem.bbs.recipes import lord_operator
    source = tmp_path/'export'
    source.mkdir()
    (source/'LICENSE').write_bytes(b'fixture license')
    # An independent, tiny canonical export fixture: root directory and LICENSE.
    expected = io.BytesIO()
    with tarfile.open(fileobj=expected,mode='w',format=tarfile.USTAR_FORMAT) as archive:
        directory = tarfile.TarInfo('LORD.ts-'+lord_operator.REVISION)
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        archive.addfile(directory)
        file = tarfile.TarInfo(directory.name+'/LICENSE')
        file.mode = 0o644
        file.size = len(b'fixture license')
        archive.addfile(file,io.BytesIO(b'fixture license'))
    monkeypatch.setattr(lord_operator,'SOURCE_TREE_SHA256',hashlib.sha256(expected.getvalue()).hexdigest())
    modules = source/'node_modules'
    modules.mkdir()
    (modules/'untrusted.js').write_bytes(b'never used')
    if mutation == 'tamper': (source/'LICENSE').write_bytes(b'drift')
    elif mutation == 'extra': (source/'unexpected').touch()
    elif mutation == 'symlink': (source/'link').symlink_to(tmp_path/'outside')
    target = tmp_path/'canonical.tar'
    if mutation:
        with pytest.raises(InstallError): lord_operator.canonical_source(source,target)
    else:
        lord_operator.canonical_source(source,target)
        assert target.read_bytes() == expected.getvalue()


@pytest.mark.parametrize('arguments',[
    ['fetch','lord','--lord-source','source','--npm-cache','cache'],
    ['install','zork','--lord-source','source','--npm-cache','cache'],
    ['install','lord','--lord-source','source'],
    ['install','lord','--lord-source','source','--npm-cache','cache','--input','source=file'],
])
def test_operator_input_options_require_offline_lord_install(tmp_path,arguments):
    with pytest.raises(SystemExit) as error: main(['--root',str(tmp_path),*arguments])
    assert error.value.code == 2


@pytest.mark.parametrize('mutation',['tamper','delete','add','symlink','parent_symlink','manifest','traversal','absolute'])
def test_recursive_tree_verification_and_cli_refuse_drift(tmp_path,mutation,monkeypatch):
    installer=Installer(tmp_path)
    folder=installer.installs/'lord'/'one'
    file=folder/'tree'/'nested'/'module.js'
    file.parent.mkdir(parents=True)
    file.write_text('immutable')
    write_tree(folder)
    receipt={'game':'lord','installation':'one','profile':recipe().profile,'validated':True,'toolchain_profile':'reviewed',
             'artifacts':{'lord-tree.json':digest(folder/'lord-tree.json')}}
    (folder/'receipt.json').write_text(json.dumps(receipt))
    verify_tree(folder)
    assert installer.verify('lord','one')
    from hfmodem.bbs.config import BBSConfig
    from hfmodem.bbs.games.registry import configured_games
    import hfmodem.bbs.recipes.lord as lord_recipe
    monkeypatch.setattr(lord_recipe,'toolchain',lambda folder:'reviewed')
    (folder.parent/'control.json').write_text(json.dumps({'active':'one','enabled':True}))
    config=BBSConfig(state_root=tmp_path,games={'lord':{'enabled':True}})
    assert 'lord' in configured_games(config)
    if mutation=='tamper': file.write_text('changed')
    elif mutation=='delete': file.unlink()
    elif mutation=='add': (file.parent/'extra').touch()
    elif mutation=='symlink':
        file.unlink();file.symlink_to(tmp_path/'outside')
    elif mutation=='parent_symlink':
        shutil.move(str(file.parent),tmp_path/'outside')
        file.parent.symlink_to(tmp_path/'outside',target_is_directory=True)
    elif mutation=='manifest': (folder/'lord-tree.json').write_text('{}')
    else:
        (folder/'lord-tree.json').write_text(json.dumps({('../bad' if mutation=='traversal' else '/bad'):'0'*64}))
        receipt['artifacts']['lord-tree.json']=digest(folder/'lord-tree.json')
        (folder/'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises((InstallError,OSError,ValueError)): installer.verify('lord','one')
    with pytest.raises(SystemExit) as error: main(['--root',str(tmp_path),'verify','lord','--installation','one'])
    assert error.value.code == 1
    assert configured_games(config)=={}


def test_curated_dependency_table_and_unvalidated_activation(tmp_path):
    definition=recipe()
    assert not definition.validated
    assert len(definition.inputs)==124
    assert len({item.name for item in definition.inputs})==124
    assert definition.inputs[0].sha256=='e3bccae0cdab914ef6db1e2e36433b92784c500af40f2558f230c0a6b467826e'
    assert all(len(item.sha256)==64 and item.url.startswith('https://') for item in definition.inputs)


def test_lord_activation_waits_for_acceptance(tmp_path):
    installer=Installer(tmp_path)
    folder=installer.installs/'lord'/'one'
    (folder/'tree').mkdir(parents=True)
    (folder/'tree/module.js').write_text('immutable')
    write_tree(folder)
    (folder/'receipt.json').write_text(json.dumps({'game':'lord','installation':'one',
        'profile':recipe().profile,'validated':False,
        'artifacts':{'lord-tree.json':digest(folder/'lord-tree.json')}}))
    with pytest.raises(InstallError,match='compatibility validation'):
        installer.enable('lord','one')

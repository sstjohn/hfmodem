# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Export one reviewed source to ignored staging, never to the Git asset tree.

python site/tools/curate_recording.py --source-root ~/src/radio/hfmodem
Regeneration of existing outputs requires --overwrite.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import wave
import shutil

ROOT = Path(__file__).resolve().parents[2]

ENTRY = '2026-09-11-kb5lzk-pactor1-e08'
SOURCE = 'captures/onair-0910-2300/stream.wav'
SOURCE_SHA256 = '2cbf437cbdd85fb42af45bd24bc6293c941117c56dacf2ec04093e39cdcb0038'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(source_root, output, overwrite=False):
    source = source_root / SOURCE
    with wave.open(str(source),'rb') as audio:
        facts = dict(sample_rate=audio.getframerate(), channels=audio.getnchannels(),
                     samples=audio.getnframes(), sample_width=audio.getsampwidth())
    if facts != dict(sample_rate=48000,channels=1,samples=12782976,sample_width=2):
        raise ValueError('Reviewed P1 source sample contract changed')
    digest=sha(source)
    if digest != SOURCE_SHA256:
        raise ValueError('Reviewed source recording changed')
    target = output / ENTRY
    if target.exists() and not overwrite:
        raise FileExistsError('Selected media already exists; regeneration requires --overwrite')
    target.mkdir(parents=True,exist_ok=True)
    for name, codec, rate in [('listen.opus','libopus','48k'),('listen.mp3','libmp3lame','64k')]:
        subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(source),'-map','0:a:0','-ac','1','-map_metadata','-1','-fflags','+bitexact','-flags:a','+bitexact','-c:a',codec,'-b:a',rate,*(['-vbr','off','-application','audio','-frame_duration','20'] if codec=='libopus' else []),str(target/name)],check=True)
    # Measurements use source PCM, with no normalization or denoising.
    subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(source),'-lavfi','showspectrumpic=s=960x160:legend=disabled:scale=log:fscale=lin:color=intensity:drange=100','-frames:v','1',str(target/'spectrum.png')],check=True)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(target/'spectrum.png'),'-vf','scale=320:60','-frames:v','1',str(target/'thumbnail.png')],check=True)
    record=dict(id=ENTRY,source_sha256=digest,**facts,first_sample=0,last_sample=facts['samples'],
                source_started_utc='2026-09-11T04:00:34Z',duration_s=facts['samples']/facts['sample_rate'],
                encoder='ffmpeg mono Opus 48 kbit/s; MP3 64 kbit/s; no level adjustment',
                assets=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(target.iterdir()) if p.name in ['listen.opus','listen.mp3','spectrum.png','thumbnail.png']])
    (target/'source.json').write_text(json.dumps(record,indent=2)+'\n')
    stage_objects(source_root,output,overwrite)
    return record


def stage_objects(source_root, output, overwrite=False):
    """Rehydrate only the exact object allowlist, without copying source logs."""
    data=json.loads((ROOT/'site/tools/logbook-catalogue.json').read_text())
    for entry in data['entries']:
        for item in entry.get('content',[]):
            local=ROOT/item['source_path']
            source=local if local.is_file() else source_root/item['source_path']
            if source.stat().st_size!=item['bytes'] or sha(source)!=item['sha256']:
                raise ValueError(f"Reviewed object changed: {item['name']}")
            target=output/Path(item['path']).relative_to('_site-media')
            if target.exists():
                if sha(target)==item['sha256']:
                    continue
                if not overwrite:
                    raise FileExistsError('Selected object exists; regeneration requires --overwrite')
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('_site-media'))
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args();print(json.dumps(export(a.source_root,a.output,a.overwrite),indent=2))

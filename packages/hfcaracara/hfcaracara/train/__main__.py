# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""python -m hfcaracara.train: make speech nets for RADE V2, NORA V2, Mondrian or PACE V1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import hfcaracara


def _say(text: str) -> None:
    print(text, flush=True)


def _fetch(args) -> None:
    from . import freedv
    _say(f"FreeDV's RADE V2 nets, 17 MB, from their authors' repository:\n  {freedv.SOURCE}, revision "
         f'{freedv.REVISION[:7]}\n  licence: {freedv.LICENCE}\n  to {freedv.home()}')
    if not args.yes and input('Fetch them? [y/N] ').strip().lower() not in ('y', 'yes'):
        return
    folder = freedv.fetch()
    _say(f'Done. Their licence is beside them, in {folder / freedv.TERMS}')


def _settled(args, steps: dict[str, int], **extra) -> None:
    """A run goes on only with the settings it began with."""
    settings = {'speech': str(args.speech.resolve()), 'radio': args.radio and str(args.radio.resolve()),
                'seed': args.seed, 'steps': steps, **extra}
    kept = args.work / 'run.json'
    if not kept.exists():
        args.work.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(settings, indent=2), encoding='utf-8')
    elif json.loads(kept.read_text(encoding='utf-8')) != settings:
        raise ValueError(f'{args.work} holds a run with other settings: repeat them, or name another --work')


def _shipped() -> dict:
    from hfmodem.caracara.weights import load
    return {'shipped': load(hfcaracara.path())}


def _make(args) -> None:
    from . import freedv, recordings
    folder = freedv.found(args.freedv)
    lessons, held = recordings.recordings(args.speech)
    if args.radio:
        more, spare = recordings.recordings(args.radio, radio=True)
        lessons, held = lessons + more, held + spare
    from hfmodem.caracara.weights import load

    from . import check, learn, nets
    from .peer import FreeDV
    steps = {kind.name: max(1, round(kind.steps * args.length)) for kind in (learn.Listening, learn.Speaking)}
    _settled(args, steps)
    on = learn.device(args.device)
    peer = FreeDV(folder).to(on)

    _say(f'Preparing {len(lessons)} recordings, and keeping {len(held)} for the check at the end')
    plain, radio, pauses = learn.prepare(lessons, peer, args.work / 'overs', args.seed, on, _say)
    every = learn.Overs(plain + radio + pauses)
    plain, radio = learn.Overs(plain), learn.Overs(radio)
    if not len(plain):
        raise ValueError(f'the recordings in {args.speech} are shorter than 12 seconds')
    _say(f'{len(every) * recordings.FRAMES / 90000:.1f} hours of speech to learn from')

    learn.torch.manual_seed(args.seed)
    scale = every.scale()
    stages = [lambda: learn.Listening(plain, radio, on), lambda: learn.Speaking(every, peer, scale, on)]
    saved = [args.work / f'{name}.pt' for name in steps]
    if not any(path.exists() for path in saved):
        paces = [learn.pace(make(), count) for make, count in zip(stages, steps.values())]
        whole = sum(each * count for each, count in zip(paces, steps.values()))
        _say(f'Training on {on} will take about {learn.span(whole)}. Ctrl-C stops it, and the same command goes on.')
    taught = {}
    for make, (name, count), path in zip(stages, steps.items(), saved):
        _say(f'Training for {name}')
        learn.torch.manual_seed(args.seed)
        taught |= learn.teach(make(), path, count, args.seed, _say).items()
    nets.write(args.out, taught['rx'], taught['al'], taught['tx'], scale)
    _say(f'Wrote {args.out}')
    check.run({'new': load(args.out)} | _shipped(), held, peer.cpu(), args.seed, _say)


def _check(args) -> None:
    from hfmodem.caracara.weights import load

    from . import check, freedv, recordings
    from .peer import FreeDV
    _, held = recordings.recordings(args.speech)
    peer = FreeDV(freedv.found(args.freedv))
    check.run({args.nets.stem[:20]: load(args.nets)} | _shipped(), held, peer, args.seed, _say)


def _waveform(args) -> None:
    import numpy as np

    from hfmodem.caracara.nora import Tables

    from . import nora_data
    if args.pace:
        if args.nora or args.freedv or args.tables or args.mondrian:
            raise ValueError('use --pace without --nora, --mondrian, --tables or --freedv')
        mode, tables = 'pace', None
        settings = dict(pace=str(args.pace.resolve()))
        teacher = nora_data.Pace
    elif args.mondrian:
        if args.nora or args.freedv or args.tables:
            raise ValueError('use --mondrian without --nora, --tables or --freedv')
        mode, tables = 'mondrian', None
        settings = dict(mondrian=str(args.mondrian.resolve()))
        teacher = nora_data.Mondrian
    else:
        if args.freedv:
            raise ValueError('choose either --freedv or --nora')
        mode, tables = 'nora', Tables.load(args.tables)
        settings = dict(nora=str(args.nora.resolve()), tables=str(args.tables.resolve()))
        teacher = nora_data.Peer
    making = args.run == _make
    if making:
        args.work = args.work or Path(f'{mode}-work')
        args.out = args.out or Path(f'{mode}.npz')
    peer = teacher(args.pace or args.mondrian or args.nora, args.work if making else args.nets.parent)
    lessons, held = nora_data.split(args.speech, args.radio if making else None)
    count = 8
    if making:
        from . import nora_train
        if not args.length > 0:
            raise ValueError('--length must be positive')
        steps = {stage.name: max(1, round(stage.steps * args.length))
                 for stage in (nora_train.Listening, nora_train.Speaking)}
        order = np.random.default_rng(args.seed).permutation(len(lessons))
        take = max(1, round(len(lessons) * args.length))
        chosen = [lessons[i] for i in order[:take]]
        _settled(args, steps, **settings, recordings=[item.name for item in chosen])
        _say(f'Preparing {len(chosen)} recordings, keeping {len(held)} for checks')
        files = nora_data.prepare(chosen, args.work / 'overs', tables, peer, args.seed, _say)
        nora_train.train(files, tables, args, steps, _say)
        _say(f'Wrote {args.out}')
        if args.length < .1:
            count = 2
    from . import nora_check
    nora_check.run(args.out if making else args.nets, tables, peer, lessons, held, args.seed, count, _say)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m hfcaracara.train', description=__doc__.partition(': ')[2])
    ways = parser.add_subparsers(required=True)
    fetch = ways.add_parser('fetch', help="get FreeDV's RADE V2 nets from their authors")
    fetch.add_argument('--yes', action='store_true', help='without asking')
    fetch.set_defaults(run=_fetch, pace=None, mondrian=None, nora=None, tables=None)
    make = ways.add_parser('make', help='make the nets')
    make.add_argument('--radio', type=Path, metavar='DIR',
                      help='recordings of radio talk (a quarter of RADE receiving practice)')
    make.add_argument('--work', type=Path, metavar='DIR',
                      help='prepared speech and checkpoints (caracara-work, nora-work, mondrian-work or pace-work)')
    make.add_argument('--out', type=Path, metavar='FILE', help='caracara.npz, nora.npz, mondrian.npz or pace.npz')
    make.add_argument('--length', type=float, default=1., metavar='SHARE', help='of the full training; .01 is a trial')
    make.add_argument('--device', default='', help='cuda, mps or cpu (default: the fastest here)')
    make.set_defaults(run=_make)
    check = ways.add_parser('check', help='check nets on held-out speech')
    check.add_argument('nets', type=Path)
    check.set_defaults(run=_check)
    for way in (make, check):
        way.add_argument('--speech', type=Path, metavar='DIR', required=True, help='recordings of speech')
        way.add_argument('--freedv', type=Path, metavar='DIR', help='your own copy of radae (default: the fetched one)')
        way.add_argument('--nora', type=Path, metavar='DIR', help='train or check NORA V2 with its v2 directory')
        way.add_argument('--mondrian', type=Path, metavar='DIR', help='train or check with the Mondrian directory')
        way.add_argument('--pace', type=Path, metavar='DIR', help='train or check with the PACE V1 directory')
        way.add_argument('--tables', type=Path, metavar='FILE', help='waveform tables for --nora')
        way.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.nora or args.mondrian or args.pace:
            _waveform(args)
        elif args.tables:
            raise ValueError('--tables requires --nora')
        else:
            if args.run == _make:
                args.work = args.work or Path('caracara-work')
                args.out = args.out or Path('caracara.npz')
            args.run(args)
    except ModuleNotFoundError as error:
        if error.name not in ('torch', 'soundfile', 'hfmodem'):
            raise
        print(f"{error.name} is not installed: run pip install 'hfcaracara[train]'", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('\nStopped. The same command goes on from here.', file=sys.stderr)
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())

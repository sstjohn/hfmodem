# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""python -m hfcaracara.train: make caracara's nets from recordings of speech, against FreeDV's RADE V2."""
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


def _settled(args, steps: dict[str, int]) -> None:
    """A run goes on only with the settings it began with."""
    settings = {'speech': str(args.speech.resolve()), 'radio': args.radio and str(args.radio.resolve()),
                'seed': args.seed, 'steps': steps}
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m hfcaracara.train', description=__doc__.partition(': ')[2])
    ways = parser.add_subparsers(required=True)
    fetch = ways.add_parser('fetch', help="get FreeDV's RADE V2 nets from their authors")
    fetch.add_argument('--yes', action='store_true', help='without asking')
    fetch.set_defaults(run=_fetch)
    make = ways.add_parser('make', help='make the nets')
    make.add_argument('--radio', type=Path, metavar='DIR',
                      help='recordings of radio talk, a quarter of the receiving practice')
    make.add_argument('--work', type=Path, metavar='DIR', default=Path('caracara-work'),
                      help='for the prepared speech and the unfinished nets (default: %(default)s)')
    make.add_argument('--out', type=Path, metavar='FILE', default=Path('caracara.npz'), help='default: %(default)s')
    make.add_argument('--length', type=float, default=1., metavar='SHARE', help='of the full training; .01 is a trial')
    make.add_argument('--device', default='', help='cuda, mps or cpu (default: the fastest here)')
    make.set_defaults(run=_make)
    check = ways.add_parser('check', help='compare nets with the ones hfcaracara brings')
    check.add_argument('nets', type=Path)
    check.set_defaults(run=_check)
    for way in (make, check):
        way.add_argument('--speech', type=Path, metavar='DIR', required=True, help='recordings of speech')
        way.add_argument('--freedv', type=Path, metavar='DIR', help='your own copy of radae (default: the fetched one)')
        way.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    try:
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

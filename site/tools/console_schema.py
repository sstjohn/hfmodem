#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bring the console page's saved options up to date with the console's own parsers."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import sys
import tomllib
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / 'site/demo/console-schema.json'


def parser_of(words):
    """The parser that answers `console WORDS --help`."""
    import console
    asked = []
    with patch.object(argparse.ArgumentParser, 'print_help', lambda self, file=None: asked.append(self)), \
            redirect_stdout(io.StringIO()):
        try:
            console.main([*words, '--help'])
        except SystemExit:
            pass
    if not asked:
        raise ValueError(f'console {" ".join(words)} has no parser')
    return asked[-1]


def listed():
    """Each command `console --help` lists, with the parser's own choices left out, with its section there and what it says of it."""
    import console
    from consolelib import modes
    found = {}
    for section, rows in console.commands().items():
        for name, line in rows:
            says = ' '.join((line.strip().partition('  ')[2] or line.partition('\n')[2]).split())
            for words in product(*(modes.KNOWN if word == 'MODE' else word.split('|') for word in name.split())):
                words = list(words)
                try:
                    parser = parser_of(words)
                except ValueError:
                    continue
                if any(words[-1] in (action.choices or ()) for action in parser._get_positional_actions()
                       if not isinstance(action, argparse._SubParsersAction)):
                    words.pop()
                found.setdefault(' '.join(words), (section, says))
    return found


def shown(value):
    if isinstance(value, str):
        # Where a station keeps its own files is not the page's to say.
        return Path(value).name if value.startswith(f'{ROOT}/operator-data/') else value.replace(f'{ROOT}/', '')
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Path):
        return shown(str(value))
    return [shown(each) for each in value]


def one_line(words):
    """What the help of the command above says of this one."""
    if not words[1:]:
        return ''
    try:
        above = parser_of(words[:-1])
    except ValueError:
        return ''
    return next((each.help or '' for action in above._actions if isinstance(action, argparse._SubParsersAction)
                 for each in action._choices_actions if each.dest == words[-1]), '')


def command(words, section='', says=''):
    parser = parser_of(words)
    fields, keys = [], {}
    for group in parser._action_groups:
        for action in group._group_actions:
            if isinstance(action, argparse._HelpAction) or action.help == argparse.SUPPRESS:
                continue
            taken = sum(field['dest'] == action.dest for field in fields)
            keys[action] = f'{action.dest}_{taken + 1}' if taken else action.dest
            fields.append(dict(
                key=keys[action], dest=action.dest, flags=list(action.option_strings), nargs=action.nargs,
                type=getattr(action.type, '__name__', 'str'), action=type(action).__name__,
                default=shown(action.default), const=shown(action.const), choices=shown(action.choices),
                required=action.required, metavar=action.metavar, help=action.help, group=group.title))
    exclusive = [dict(required=group.required, fields=[keys[a] for a in group._group_actions if a in keys])
                 for group in parser._mutually_exclusive_groups]
    # A mode's parsers carry the console's whole help as their description.
    described = '' if len(parser.description or '') > 600 else parser.description
    description = ' '.join((described or one_line(words) or says).split())
    return dict(id=' '.join(words), section=section, argv=['hfmodem', 'console', *words], description=description,
                fields=fields, exclusive=exclusive)


def schema(saved, extra=()):
    known = listed()
    # A mode the help does not name is listed with the command it shares: `cw monitor` with `monitor`.
    shared = lambda words: next((known[word] for word in (words[-1], words[0]) if word in known), ())
    ids = dict.fromkeys([*known, *(each['id'] for each in saved['commands']), *extra])
    return saved | dict(
        revision=tomllib.loads((ROOT / 'packages/hfmodem/pyproject.toml').read_text())['project']['version'],
        sources={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in saved['sources']},
        commands=[command(each.split(), *known.get(each) or shared(each.split())) for each in ids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='*', help='a command `console --help` does not list, such as "cw monitor"')
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'packages/hfmodem'), str(ROOT / 'packages/hfhost')]
    saved = json.loads(SCHEMA.read_text(encoding='utf-8'))
    SCHEMA.write_text(json.dumps(schema(saved, args.command), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

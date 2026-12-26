#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Write THIRD-PARTY-RUST.txt, the licences of the Rust code linked into the native wheels.

Run it after changing Cargo.lock. It needs cargo, the locked crates in its cache, and
the standard library's source (the rust-src component).
"""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
NOTICES = HERE / 'THIRD-PARTY-RUST.txt'
# What std links on macOS, Linux and Windows; the rest of its vendor folder serves other targets.
STD = ('addr2line', 'adler2', 'cfg-if', 'compiler_builtins', 'gimli', 'hashbrown', 'libc',
       'memchr', 'miniz_oxide', 'object', 'rustc-demangle')
HEAD = '''The native wheels of hfmodem contain compiled code from the Rust libraries below and
from Rust's standard library. Where a library offers a choice of licences, hfmodem uses
it under the MIT licence. The source of each is at https://crates.io/crates/NAME.

Rust's standard library
    Copyright (c) The Rust Project contributors, https://github.com/rust-lang/rust
'''
MIT = '''Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.'''


def run(*argv):
    return subprocess.run(argv, cwd=HERE, check=True, capture_output=True, text=True).stdout


def linked():
    """The folders of the crates the extension links: no build scripts, no macros."""
    data = json.loads(run('cargo', 'metadata', '--locked', '--offline', '--format-version', '1'))
    packages = {package['id']: package for package in data['packages']}
    nodes = {node['id']: node['deps'] for node in data['resolve']['nodes']}
    todo = [key for key, package in packages.items() if package['name'] == 'hfmodem-adapter']
    seen = set()
    while todo:
        key = todo.pop()
        if key in seen or any('proc-macro' in target['kind'] for target in packages[key]['targets']):
            continue
        seen.add(key)
        todo += [dep['pkg'] for dep in nodes[key] if any(kind['kind'] is None for kind in dep['dep_kinds'])]
    return {f"{package['name']} {package['version']}": Path(package['manifest_path']).parent
            for package in map(packages.get, seen) if package['source']}


def standard():
    library = Path(run('rustc', '--print', 'sysroot').strip()) / 'lib/rustlib/src/rust/library'
    folders = {}
    for name in STD:
        folder, = [library / 'compiler-builtins'] if name == 'compiler_builtins' else (
            path for path in (library / 'vendor').glob(name + '-*') if path.name[len(name) + 1].isdigit())
        folders[name] = folder
    return folders


def text(folder):
    for name in ('LICENSE-MIT', 'LICENSE-MIT.md', 'LICENSE-MIT.txt', 'LICENSE.txt', 'LICENSE'):
        if (folder / name).is_file():
            return '\n'.join(line.rstrip() for line in (folder / name).read_text().strip().splitlines())
    raise SystemExit(f'{folder.name}: no licence file')


def unicode():
    """The licence of the character tables in the standard library."""
    licence, = Path(run('rustc', '--print', 'sysroot').strip()).glob('share/doc/rust*/licenses/Unicode-3.0.txt')
    return '\n'.join(line.rstrip() for line in licence.read_text().strip().splitlines())


def notices():
    """One copy of the MIT text for all who use its usual wording, others in full."""
    named, whole = [], {}
    crates = [*linked().items(), *((f'{name} (standard library)', folder) for name, folder in standard().items())]
    for name, folder in sorted(crates):
        body = text(folder)
        copyright, granted, terms = body.partition('Permission is hereby granted')
        if granted and ' '.join((granted + terms).split()) == ' '.join(MIT.split()):
            lines = [line.strip() for line in copyright.splitlines() if line.lower().startswith('copyright')]
            named.append('\n'.join([name, *('    ' + line for line in lines)]))
        else:
            whole[name] = body
    whole['Unicode character tables (standard library)'] = unicode()
    rule = '\n\n' + '-' * 72 + '\n\n'
    return rule.join([HEAD + '\n' + '\n'.join(named) + '\n\n' + MIT,
                      *(f'{name}\n\n{body}' for name, body in whole.items())]) + '\n'


if __name__ == '__main__':
    NOTICES.write_text(notices())

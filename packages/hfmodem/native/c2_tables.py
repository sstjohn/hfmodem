# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Build modem tables where only numpy is installed.

An isolated wheel build has none of hfmodem's dependencies, and importing the
package needs hfhost. The generator needs neither, so the package is entered
without running its `__init__`.
"""
from pathlib import Path
import runpy
import sys
from types import ModuleType

if __name__ == '__main__':
    package = ModuleType('hfmodem')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'hfmodem')]
    sys.modules['hfmodem'] = package
    if sys.argv[1:2] == ['--ion']:
        from hfmodem.kahu.tables import NoCompiler, package as write_ion
        try:
            write_ion(*map(Path, sys.argv[2:]))
        except NoCompiler as error:
            print(error, file=sys.stderr)
            sys.exit(3)
        sys.exit(0)
    runpy.run_module('hfmodem.shrike.p4c2generated', run_name='__main__', alter_sys=True)

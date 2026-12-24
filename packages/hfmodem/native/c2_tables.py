# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Run `hfmodem.shrike.p4c2generated` where only numpy is installed.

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
    runpy.run_module('hfmodem.shrike.p4c2generated', run_name='__main__', alter_sys=True)

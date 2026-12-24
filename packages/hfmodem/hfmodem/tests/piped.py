# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Audio in at a runner's stdin, its report back as lines."""
import subprocess
import tempfile


def output_lines(argv, pcm: bytes, **options) -> list[bytes]:
    # A file takes the output. subprocess.run serves both pipes from one
    # thread, and where the system keeps pipes small it can block on its
    # write while the runner blocks on its own.
    with tempfile.TemporaryFile() as out:
        subprocess.run(argv, input=pcm, stdout=out, check=True, **options)
        out.seek(0)
        return [line for line in out if line.strip()]

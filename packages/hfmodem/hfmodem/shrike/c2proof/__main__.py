# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline proof CLI; p4c2generated also reuses its constructor helpers and recipes."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import time

SOURCE = Path(__file__).resolve().with_name("s_random.c")
INCOMPLETE = 3  # The generator's status, and this command's, for a run its cap ended.
RUNTIME_SIZES = (280, 348, 352, 704, 1056, 1160, 1408, 1656, 4140, 8280, 12420, 16560, 20700)
# Complete session prefixes, not independently reseeded calls. Budgets count
# ACCEPTED swaps. The first 2484/S38 call was an unkept tuning trial.
RECIPES = {
    280: (5, ((280, 15, 5600),)),
    348: (68, ((348, 16, 6960),)),
    352: (81, ((352, 17, 7040),)),
    704: (30, ((704, 24, 14080),)),
    1056: (82, ((1056, 28, 21120),)),
    1408: (79, ((1408, 33, 28160),)),
    2484: (99, ((2484, 38, 49680), (2484, 40, 49680))),
    1656: (99, ((2484, 38, 49680), (2484, 40, 49680), (1656, 32, 33120))),
    4140: (88, ((4140, 40, 82800),)),
    8280: (51, ((8280, 55, 165600),)),
    12420: (51, ((8280, 55, 165600), (12420, 65, 248400))),
    16560: (91, ((16560, 70, 331200),)),
    20700: (51, ((8280, 55, 165600), (12420, 65, 248400), (20700, 85, 414000))),
}


def emit(record):
    print(json.dumps(record, sort_keys=True), flush=True)


def compile_c(cc, binary):
    subprocess.run([*shlex.split(cc), "-O3", "-std=c11", "-Wall", "-Wextra",
                    "-o", str(binary), str(SOURCE)], check=True)


def run_generator(binary, seed, calls, cap=0, *, timeout=None):
    """The session's last table as uint16LE bytes, None if it was not finished, and a record per call."""
    command = [str(binary), str(seed), str(cap), *(str(v) for call in calls for v in call)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode not in (0, INCOMPLETE):
        raise ValueError(result.stderr.strip() or f"generator exited {result.returncode}")
    records = [json.loads(line) for line in result.stderr.splitlines()]
    if result.returncode:
        return None, records
    table = [int(value) for value in result.stdout.split()]
    return struct.pack(f"<{len(table)}H", *table), records


def values(raw, n):
    if len(raw) != 2 * n:
        raise ValueError(f"expected {2*n} uint16LE bytes, got {len(raw)}")
    data = struct.unpack(f"<{n}H", raw)
    if sorted(data) != list(range(n)):
        raise ValueError("not a permutation of range(N)")
    return data


def reference_bytes(n, reference):
    if reference:
        raw = Path(reference).read_bytes()
        values(raw, n)
        return raw, "explicit_uint16le_reference", None
    if n not in RUNTIME_SIZES:
        raise ValueError("research-only 2484 requires --reference UINT16LE_FILE for verification")
    from .. import p4c2
    data = tuple(int(x) for x in p4c2.permutation(n))
    raw = struct.pack(f"<{n}H", *data)
    values(raw, n)
    expected = p4c2.TABLE_SHA256[n]
    if sha256(raw).hexdigest() != expected:
        raise ValueError("runtime permutation differs from its declared SHA-256")
    return raw, "p4c2.permutation", expected


def verify_one(binary, n, args):
    reference, origin, expected = reference_bytes(n, args.reference)
    if n == 1160:
        emit({"n": n, "status": "no_recipe", "proved": False,
              "runtime_sha256": sha256(reference).hexdigest(), "reference_kind": origin,
              "reason": "The runtime builds this table from the column walk and two position cycles."})
        return INCOMPLETE
    seed, calls = RECIPES[n]
    start = time.monotonic()
    generated, records = run_generator(binary, seed, calls, args.max_proposals)
    row = {"n": n, "seed": seed, "calls": calls, "max_proposals_per_stage": args.max_proposals,
           "stages": records, "seconds": time.monotonic() - start,
           "reference_kind": origin, "reference_sha256": sha256(reference).hexdigest(),
           "source_sha256": sha256(SOURCE.read_bytes()).hexdigest()}
    if generated is None:
        emit(row | {"status": "incomplete_cap", "proved": False})
        return INCOMPLETE
    differences = [i for i, (a, b) in enumerate(zip(values(generated, n), values(reference, n))) if a != b]
    proved = generated == reference and expected in (None, sha256(generated).hexdigest())
    emit(row | {"status": "verified" if proved else "mismatch", "proved": proved,
                "generated_sha256": sha256(generated).hexdigest(),
                "mismatching_entries": len(differences), "first_mismatches": differences[:16]})
    return 0 if proved else 1


# (seed, calls, canonical u16-LE SHA-256). N9/S2 crosses a lower guard boundary;
# the two-call session checks that nothing reseeds.
CONTROLS = (
    (1, ((9, 2, 4),), "bbc4cf10386548b3c02ff9f38423310212ab41310d82a1b94bc514b887ed4db3"),
    (17, ((37, 3, 80),), "af2bcecd1405a609eae041313e2b9c70840cc9b3744d234b50e57ebfdd98068f"),
    (99, ((37, 3, 80), (31, 3, 40)), "5911e74df6889507d7159227ca324f3511652f40d72e863369f1f02ba117833f"),
    (5, ((1, 1, 0),), "96a296d224f285c67bee93c30f8a309157f0daa35dc5b87e410b78630a09cfc7"),
)


def self_test(binary):
    for seed, calls, expected in CONTROLS:
        table, stages = run_generator(binary, seed, calls, 1_000_000)
        if table is None or sha256(table).hexdigest() != expected:
            raise ValueError(f"control {calls} from seed {seed} disagrees: {stages}")
        values(table, calls[-1][0])
        emit({"status": "self_test_pass", "seed": seed, "calls": calls, "sha256": expected, "stages": stages})
    # One position has nothing to exchange with, so only the cap ends this run.
    table, stages = run_generator(binary, 1, ((1, 1, 1),), 8)
    if table is not None or stages[-1]["status"] != "incomplete_cap":
        raise ValueError("cap was not reported as an incomplete run")
    emit({"status": "self_test_pass", "case": "cap_emits_no_table"})


def call_argument(value):
    try:
        result = tuple(int(v) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use N,S,SWAPS") from exc
    if len(result) != 3 or not 1 <= result[1] <= result[0] <= 65536 - result[1] or result[2] < 0:
        raise argparse.ArgumentTypeError("require 1 <= S <= N, N + S <= 65536 and SWAPS >= 0")
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="cc", help="C compiler command (no -ffast-math)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="recipe inventory without compilation or generation")
    sub.add_parser("self-test", help="tiny pinned controls")
    verify = sub.add_parser("verify", help="regenerate selected permutation recipes")
    verify.add_argument("sizes", nargs="*", type=int, choices=(*RUNTIME_SIZES, 2484))
    verify.add_argument("--all-solved", action="store_true", help="all 12 runtime sizes with a recipe")
    verify.add_argument("--reference", help="explicit canonical uint16LE file (one size only)")
    generate = sub.add_parser("generate", help="any explicit seed and session")
    generate.add_argument("--seed", required=True, type=int)
    generate.add_argument("--call", required=True, action="append", type=call_argument, help="ordered N,S,SWAPS; repeat for each call")
    generate.add_argument("--output", required=True, help="new output uint16LE file; existing files refused")
    for p in (verify, generate):
        p.add_argument("--max-proposals", type=int, default=0, help="per-stage cap; 0 means no cap; caps never prove a table")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        for n in (*RUNTIME_SIZES, 2484):
            recipe = RECIPES.get(n)
            emit({"n": n, "runtime": n in RUNTIME_SIZES, "has_recipe": recipe is not None,
                  "seed": recipe[0] if recipe else None, "calls": recipe[1] if recipe else None,
                  "status": "recipe_available_not_executed" if recipe else "no_recipe"})
        return 0
    if args.command == "verify":
        if args.all_solved and args.sizes:
            parser.error("choose explicit sizes or --all-solved")
        sizes = [n for n in RUNTIME_SIZES if n in RECIPES] if args.all_solved else args.sizes
        if not sizes:
            parser.error("select sizes or --all-solved")
        if args.reference and sizes != [2484]:
            parser.error("--reference is only for the research-only 2484 selector")
        sizes = list(dict.fromkeys(sizes))
    if getattr(args, "max_proposals", 0) < 0:
        parser.error("--max-proposals must be nonnegative")
    if args.command == "generate" and not 0 <= args.seed < 2147483399:
        parser.error("seed must be between0 and2147483398")
    if args.command == "generate" and (Path(args.output).exists() or Path(args.output).is_symlink()):
        parser.error("output already exists; choose a new file")
    try:
        if args.command == "verify" and sizes == [1160]:
            return verify_one(None, 1160, args)  # No constructor call, so no compiler.
        with tempfile.TemporaryDirectory(prefix="c2proof-") as temporary:
            binary = Path(temporary) / "s_random"
            compile_c(args.cc, binary)
            if args.command == "self-test":
                self_test(binary)
                return 0
            if args.command == "verify":
                codes = [verify_one(binary, n, args) for n in sizes]
                return 1 if 1 in codes else max(codes)
            start = time.monotonic()
            table, records = run_generator(binary, args.seed, args.call, args.max_proposals)
            if table is None:
                emit({"status": "incomplete_cap", "proved": False, "stages": records})
                return INCOMPLETE
            values(table, args.call[-1][0])
            with open(args.output, "xb") as output:
                output.write(table)
            emit({"status": "generated_not_compared", "proved": False, "seed": args.seed,
                  "calls": args.call, "stages": records, "seconds": time.monotonic() - start,
                  "sha256": sha256(table).hexdigest()})
            return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        emit({"status": "error", "proved": False, "reason": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

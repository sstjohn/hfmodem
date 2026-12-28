# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
# The station's serial ports, sourced by every launcher in tools/.
#
# It lives in one file because the four scripts share one environment contract,
# and a refusal kept in four copies is a refusal with three stale ones: onair.sh
# was taught to name the variables on 2026-08-10 and campaign, daywatch and
# nightwatch went on shipping the placeholder for another day, each of them
# beside a copy nobody was reading at the same time.
#
# THE PORTS ARE NOT IN HERE, AND NOTHING HERE WILL GUESS THEM.
#
# They were: a redaction placeholder, a device path with the adapter's serial
# number Xed out, which exists on no machine. Every real run needed CAT_PORT= and
# PTT_PORT= in front of it and nothing said so, so a station that was on and
# correctly cabled met "CAT port … missing — is the rig on and cabled?" and went
# looking at its cable. The same placeholder had already let a 27-cycle session
# report 22.1 s of carrier into a radio it never touched.
#
# So: no default, and the unset case teaches instead. One export is enough on the
# usual two-interface adapter, since the keying line is derived from the CAT one.

source "$(dirname "${BASH_SOURCE[0]}")/launcher_args.sh"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="$(dirname "${HFMODEM_PYTHON:-$REPO/.venv/bin/python}")"
_rig_python="${HFMODEM_PYTHON:-$VENV/python}"
_rig_fields=$(PYTHONPATH="$REPO/packages/hfmodem${PYTHONPATH:+:$PYTHONPATH}" "$_rig_python" -m hfmodem.core.rigs) || exit 1
# Ten fields, the rigctld port last. An empty port is stripped with the
# trailing newline, so the count catches it too. Counted before reading, since a
# short read under -e would end the launcher without a word.
_rig_count=$(printf '%s\n' "$_rig_fields" | wc -l | tr -d ' ')
if [ "$_rig_count" -ne 10 ]; then
  echo "ports.sh: $_rig_python -m hfmodem.core.rigs gave $_rig_count of 10 fields" \
       "(name, model, baud, mode, audio, cat, ptt, audio out, CAT line option, rigctld port);" \
       "is that interpreter this tree's?" >&2
  exit 1
fi
{
  IFS= read -r RIG_NAME
  IFS= read -r MODEL
  IFS= read -r BAUD
  IFS= read -r RIG_MODE
  IFS= read -r AUDIO
  IFS= read -r _rig_cat
  IFS= read -r _rig_ptt
  IFS= read -r AUDIO_OUT
  IFS= read -r CAT_LINES
  IFS= read -r RIGCTLD_PORT
} <<< "$_rig_fields"
export RIGCTLD_PORT
CAT_PORT="${CAT_PORT-}"
PTT_PORT="${PTT_PORT-}"
CAT_PORT="${CAT_PORT:-$_rig_cat}"
PTT_PORT="${PTT_PORT:-$_rig_ptt}"
case "$RIG_NAME" in
  ft891) RIG_EXPECT_MODEL=FT-891 ;;
  ftdx10) RIG_EXPECT_MODEL=FTDX-10 ;;
  g90) RIG_EXPECT_MODEL=G90 ;;
  x6100|x6100_stock|x6100_relay) RIG_EXPECT_MODEL=X6100 ;;
esac
_rig_key=$(PYTHONPATH="$REPO/packages/hfmodem${PYTHONPATH:+:$PYTHONPATH}" "$_rig_python" -c '
import os, sys
from hfmodem.core import config
from hfmodem.core.hamlib import local_bin
from hfmodem.core.rigs import resolve_profile
path = os.environ.get(config.STATION_ENV)
profile = (config.load(path, rig_name=sys.argv[1]).resolved_profile if path else
           resolve_profile(sys.argv[1])[1])
print(int(profile.get("ptt_backend") == "cat"))
print(profile.get("ptt_backend") if profile.get("audio_chain") == "generic" else "-")
try:
    print(os.environ.get("HAMLIB_BIN") or local_bin() or "")
except (OSError, ValueError) as exc:
    sys.exit(print(f"no Hamlib build of your own: {exc}", file=sys.stderr))' "$RIG_NAME") || exit 1
{ IFS= read -r RIG_CAT_PTT; IFS= read -r RIG_GENERIC_KEY; IFS= read -r HAMLIB_BIN || true; } <<< "$_rig_key"
case "$RIG_CAT_PTT:$RIG_GENERIC_KEY" in 1:*|*:vox) PTT_PORT= ;; esac
unset _rig_key
export RIG_CAT_PTT CAT_PORT PTT_PORT
AUDIO_IN="$AUDIO"
export AUDIO_IN AUDIO_OUT
export HFMODEM_RIG="$RIG_NAME"
unset _rig_fields _rig_cat _rig_ptt _rig_python _rig_count

# The callsign the launchers hand every modem: the operator's MYCALL when it is
# set, else the station file's. Without either this says so and the launcher goes
# on; a callsign written in here would put someone else's name on the air.
station_mycall() { _station_field mycall; }
station_grid() { _station_field grid; }
_station_field() {
  PYTHONPATH="$REPO/packages/hfmodem${PYTHONPATH:+:$PYTHONPATH}" "${HFMODEM_PYTHON:-$VENV/python}" -c \
      'import sys; from hfmodem.core import config; print(getattr(config, sys.argv[1])())' "$1" || true
}

# The sabir beacon's grid arguments: GRID_ARGS goes ahead of the operator's flags,
# GRID_FALLBACK after them. The wspr beacon cannot be built without a grid, so a
# station that declared none sends the presence beacon, which needs none.
beacon_grid() {
  local grid arg beacon=presence effective_grid
  grid="${MYGRID:-$(station_grid)}"
  GRID_ARGS=(); GRID_FALLBACK=()
  if [ -n "$grid" ]; then GRID_ARGS=(--grid "$grid"); fi
  effective_grid="$grid"
  # The tool receives these flags after GRID_ARGS, so its final explicit grid
  # and beacon choices win over station configuration, as argparse does.
  while [ "$#" -gt 0 ]; do
    mail_word_count "$@"
    arg="$1"; shift "$MAIL_WORD_COUNT"
    case "$arg" in
      --grid|--beacon)
        if [ "$#" -gt 0 ]; then
          case "$arg" in --grid) effective_grid="$1" ;; --beacon) beacon="$1" ;; esac
          shift
        fi ;;
      --grid=*) effective_grid="${arg#--grid=}" ;;
      --beacon=*) beacon="${arg#--beacon=}" ;;
    esac
  done
  if [ -z "$effective_grid" ] && [ "$beacon" = wspr ]; then
    echo "warning: no grid, so the wspr beacon is sent as the presence beacon" >&2
    GRID_FALLBACK=(--beacon presence)
  fi
}

# HAMLIB, ON PATH, FOR EVERYTHING A LAUNCHER STARTS.
#
# The launchers run `rigctld` themselves, and the modems they start run `rigctl`
# by name -- shrike through `ota.Rig`, besra through `besra.radio.Rig`, sabir
# through `sabir.radio`. None of those may carry a machine-local directory, so
# they all resolve off PATH; and a Hamlib built from source is on no machine's
# PATH by default. One export here answers every one of them at once, and
# answers the next one nobody has written yet, which threading a --rigctl-dir
# flag through each consumer does not.
#
# HAMLIB_BIN names a build that lives somewhere else. An ordinary package
# install (Homebrew, apt) is already on PATH and needs neither. Read above, with the
# rig's profile.
[ -n "$HAMLIB_BIN" ] && [ -x "$HAMLIB_BIN/rigctl" ] && export PATH="$HAMLIB_BIN:$PATH"

# NOTHING HERE PRINTS A COMMAND LINE WITHOUT PASSING IT THROUGH THIS FIRST.
#
# A command line is not a safe thing to echo. `claim_rig` records the launcher's
# own `ps -o command=` so the next launcher can say what is already running, and
# on 2026-08-28 what it said back was the operator's Winlink password, in a log
# that was being tee'd at the time.
#
# The password itself now leaves argv in `onair.sh` before any verb sees it, so
# this is the second line of defence and not the first: it holds for a hand-typed
# invocation, for a `ps` of some other process, and for whatever flag carries a
# secret next. It matches the SHAPE -- a password-ish flag and the word after it
# -- and never a value, so there is nothing here to keep in step with a secret.
redact_secrets() {
  sed -E 's/(--(mail-)?(password|passwd|secret|token)(=|[[:space:]]+))[^[:space:]]+/\1<redacted>/g'
}

die() { printf '\n!! %s\n' "$*" >&2; exit 1; }

# Before anything keys or tunes. Named here rather than left to fail inside
# whichever tool reaches for it first: `rigctl` missing surfaces deep in a
# transmit path as a FileNotFoundError from a subprocess spawn, with the audio
# device already open, and at the radio that reads as an audio fault.
require_hamlib() {
  command -v rigctl >/dev/null && command -v rigctld >/dev/null || die \
"hamlib is not on PATH, and nothing here can tune or key a radio without it.
   rigctl $(command -v rigctl || echo 'not found'), rigctld $(command -v rigctld || echo 'not found')

     brew install hamlib          # or your package manager

   For a build of your own, name its bin directory and the launchers will put
   it on PATH for everything they start:

     export HAMLIB_BIN=$HAMLIB_BIN

   Check with: command -v rigctl rigctld"
}

# For a watch that only listens. It needs the CAT port to tune and nothing else,
# and demanding a keying line as well is how an operator ends up exporting a
# made-up PTT_PORT to get a receive-only run started.
require_cat() {
  if [ "${RIG_NAME:-}" = generic ] && [ "${RIG_CAT_PTT:-0}" = 1 ]; then return 0; fi
  [ -n "$CAT_PORT" ] || die "$(unconfigured_ports)"
}

# For anything that may key.
require_ports() {
  require_cat
  [ "${RIG_CAT_PTT:-0}" != 1 ] || return 0
  if [ -z "$PTT_PORT" ]; then
    PTT_PORT="$(derive_ptt "$CAT_PORT")" \
      || die "set PTT_PORT or [rig.profiles.<rig>] ptt_port to the line that keys this rig, and run again"
  fi
}

require_vara_line_ptt() {
  if [ "${RIG_CAT_PTT:-0}" = 1 ]; then
    printf '%s\n' 'CAT-keyed VARA requires tools/onair.py; use it for vara, vara-mail or pounce.' >&2
    return 1
  fi
}

# What to set, and what this machine is offering — the devices attached right
# now, rather than an example that would be copied whether or not it is true here.
unconfigured_ports() {
  local how list
  case "$(uname -s)" in
    Darwin) how="ls /dev/cu.*"
            list=$(ls -d /dev/cu.usbserial-* /dev/cu.usbmodem* 2>/dev/null || true) ;;
    *)      how="ls /dev/serial/by-id/*"
            list=$(ls -d /dev/serial/by-id/* 2>/dev/null || true) ;;
  esac
  if [ -n "$list" ]; then list=$(printf '%s\n' "$list" | sed 's/^/     /')
  else list="     (nothing — is the interface plugged in?)"; fi
  cat <<EOF
no serial ports configured — CAT_PORT is not set. That is a station setting,
   not a fault: device names differ on every machine, so these launchers ship
   with none rather than with one that is right here and wrong at the next rig.

     CAT_PORT   the rig's CAT interface — rigctld and rigctl own this one
     PTT_PORT   the line whose RTS keys the rig. Leave it unset on a
                two-interface adapter, where it derives from CAT_PORT

   Find yours with '$how' — attached right now:
$list

   Then, in your shell profile so it outlives this session:
     export CAT_PORT=<the CAT interface above>
EOF
}

RIG_LOCK_FD=9
CLAIM_OWNED=0
CLAIM_ACTIVE=0
CLAIM_ADMITTED=0
CLAIM_FAILED=0
CLAIM_MUTEX=0
CLAIM_CHILDREN=
RIGCTLD_PID=
CLAIM_LAUNCH=0
CLAIM_PARENT=0
CLAIM_ATTEMPTED=0
CLAIM_AFTER_DOWN=
CLAIM_AFTER_DOWN_S=15
# How long a launched child has to acknowledge admission. A nested launcher's
# acknowledgement waits on its whole setup and gate, so `pounce` widens it.
CLAIM_ACK_S=30

claim_twin() {
  "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.core.claim "$@"
}

claim_paths() {
  local paths
  paths=$(claim_twin path --both) || return
  { IFS= read -r CLAIM; IFS= read -r MUTEX; } <<< "$paths"
}

claim_checked() {
  local expected="$1" result rc=0
  shift
  result=$(mktemp) || return
  claim_twin "$@" >"$result" || rc=$?
  cat "$result"
  if [ "$rc" -eq 0 ] && ! grep -qx "$expected" "$result"; then rc=1; fi
  rm -f "$result"
  return "$rc"
}

claim_rig() {
  [ "$CLAIM_ACTIVE" = 0 ] || return 0
  claim_paths || return
  if [ -n "${RIG_CLAIMED:-}" ]; then
    claim_launch_hold || {
      printf 'CLAIM NOT ADMITTED launcher initialization failed\n'
      return 1
    }
  else
    # The station console lends the radio until this shell ends.
    "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.station.handover "$$" \
      "${HFMODEM_STATION:-$REPO/station.toml}" 7>&- 8>&- || return
    exec 9<>"$CLAIM"
    # No --prove-line: I4 holds through P1's LineKeyer.arm reading the line low before its first assert.
    if claim_checked 'CLAIM ACQUIRED' acquire 9 --kind shell --operation "${1:-launch}" \
        --cat-port "$CAT_PORT" --ptt-port "$PTT_PORT" --capture "$AUDIO_IN" --playback "$AUDIO_OUT" 7>&- 8>&-; then
      CLAIM_OWNED=1
    else
      exec 9>&-
      return 1
    fi
  fi
  CLAIM_ACTIVE=1
  CLAIM_FAILED=0
  case "${1:-launch}" in campaign|autopilot|rigtest|pounce) CLAIM_PARENT=1 ;; esac
  RIG_CLAIMED="$CLAIM"; export RIG_CLAIMED
  trap 'claim_exit $?' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  # Copies of a Ctrl-C, for the verbs that close their link on one.
  trap : USR1 USR2
  CLAIM_CHILDREN=$(mktemp) || return
  claim_launch_hold
}

claim_launch_hold() {
  [ "$CLAIM_LAUNCH" = 0 ] || return 0
  exec 7<>"$MUTEX"
  claim_checked 'CLAIM INHERITED' inherited 9 --launch 7 8>&- || { exec 7>&-; return 1; }
  CLAIM_LAUNCH=1
}

claim_pending() {
  if [ "$CLAIM_LAUNCH" = 1 ] && [ "${CLAIM_ADMITTED:-0}" != 1 ] && [ "${CLAIM_INTERNAL:-0}" = 0 ]; then
    printf 'CLAIM PENDING %s\n' "$1"
  fi
}

claim_admit() {
  exec 7>&-
  CLAIM_LAUNCH=0
  CLAIM_ADMITTED=1
  printf 'CLAIM ADMITTED\n'
}

claim_close() {
  local rc=0
  if [ "$CLAIM_ACTIVE" = 1 ]; then
    if [ "$CLAIM_OWNED" = 1 ] && [ "$CLAIM_FAILED" = 0 ]; then
      claim_checked 'CLAIM RELEASED' release 9 7>&- 8>&- || rc=$?
    else
      claim_checked 'CLAIM CLOSED' close 9 7>&- 8>&- || rc=$?
    fi
    exec 9>&-
    CLAIM_ACTIVE=0
  fi
  return "$rc"
}

claim_spawn() {
  if [ "$CLAIM_MUTEX" = 1 ]; then
    claim_twin spawn --fd 9 --cleanup 8 "$@" 7>&-
  else
    claim_twin spawn --fd 9 "$@" 7>&- 8>&-
  fi
}

claim_native() {
  claim_spawn --timeout "${CLAIM_NATIVE_S:-10}" -- "$@"
}

# How long a call may take to close, and to stop after a second Ctrl-C, before it is
# ended by its launcher (goodbye.LAUNCHER_S and LAUNCHER_ANSWER_S); and what a pounce adds
# for the launcher below it to do that and unwind.
QRT_LIMIT_S=70 QRT_ANSWER_S=8 QRT_NESTED_S=300

# Whether a child this shell started is still running, asked of the shell's own job
# table: it is asked every second, and an interpreter each time slows the child down.
claim_running() { [[ " $(jobs -pr | tr '\n' ' ')" == *" $1 "* ]]; }

claim_record() {
  claim_processes record "$1" >>"$CLAIM_CHILDREN"
}

claim_start() {
  local fifo line='' char deadline child_rc=0 gone= drain_deadline= drain_bytes=0
  claim_launch_hold || return
  fifo=$(mktemp -d) || return
  mkfifo "$fifo/output" || { rm -rf "$fifo"; return 1; }
  "$@" <&0 7>&- 8>&- >"$fifo/output" &
  CLAIM_PID=$!
  CLAIM_ATTEMPTED=1
  claim_record "$CLAIM_PID" || return
  exec 6<"$fifo/output"
  rm -rf "$fifo"
  deadline=$((SECONDS + CLAIM_ACK_S))
  while { [ -z "$gone" ] && [ "$SECONDS" -lt "$deadline" ]; } || { [ -n "$gone" ] && [ "$SECONDS" -lt "$drain_deadline" ] && [ "$drain_bytes" -lt 65536 ]; }; do
    # One character per read, kept even when the read reports a timeout: a byte that
    # lands as the timer expires is read and then reported as timed out. Bash 5 keeps
    # it in the variable; bash 3.2 drops it, so a narrow window remains there.
    char=''
    if [ -n "$gone" ]; then drain_bytes=$((drain_bytes + 1)); fi
    if IFS= read -r -n 1 -t 1 char <&6; then
      if [ -n "$char" ]; then line=$line$char; continue; fi
      if [ "$line" = 'CLAIM ADMITTED' ]; then
        if [ "${CLAIM_INTERNAL:-0}" = 0 ]; then claim_admit; fi
        cat <&6 6>&- 7>&- 8>&- 9>&- &
        CLAIM_RELAY=$!
        exec 6>&-
        return 0
      fi
      printf '%s\n' "$line"
      case "$line" in
        'CLAIM NOT ADMITTED'*) break ;;
        # A nested launcher still preparing (pounce's attempts) renews the wait,
        # never shortening a longer budget its stages were given.
        'CLAIM PENDING'*) [ "$deadline" -ge $((SECONDS + 30)) ] || deadline=$((SECONDS + 30)) ;;
      esac
      line=''
    elif [ -n "$char" ]; then
      line=$line$char
    elif [ -n "$gone" ]; then
      break
    elif ! claim_running "$CLAIM_PID"; then
      # It may have written and exited while that was asked: drain the pipe first.
      gone=1
      drain_deadline=$((SECONDS + 1))
    fi
  done
  claim_processes end "$CLAIM_PID" || { CLAIM_FAILED=1; return 1; }
  wait "$CLAIM_PID" 2>/dev/null || child_rc=$?
  exec 6>&-
  # An unacknowledged inherited launcher must unwind without down; its parent
  # still holds admission. An owning parent can prove after its child is gone.
  exec 7>&-
  CLAIM_LAUNCH=0
  printf 'CLAIM NOT ADMITTED child exited or acknowledgement timed out\n'
  [ "$child_rc" -ne 0 ] || child_rc=1
  return "$child_rc"
}

claim_wait() {
  local rc=0
  wait "$CLAIM_PID" || rc=$?
  wait "$CLAIM_RELAY" || rc=1
  return "$rc"
}

claim_run() { claim_start "$@" && claim_wait; }

# Setup captures acknowledge their own opens, never the launcher's readiness.
claim_worker() {
  # A shell that only inherited the claim (the console's assessment) never passed
  # claim_rig, and its parent already holds the admission the worker opens under.
  if [ "$CLAIM_ACTIVE" = 0 ] && [ -n "${RIG_CLAIMED:-}" ]; then "$@" 7>&- 8>&-; return; fi
  local CLAIM_INTERNAL=1; claim_run "$@"
}

claim_down() { "$REPO/tools/onair.sh" down 7>&- 8>&-; }

# Readouts after the line has read low, while the claim is still held. A subshell,
# so nothing it does reaches the release; bounded, because every signal is
# ignored by now and a hung readout would hold the claim with no way to stop it.
# The session's last lines come first, within the same bound: a descendant still
# holding its output would otherwise hold the claim as long as it lives.
claim_after_down() {
  local hook mark child started deadline=$((SECONDS + CLAIM_AFTER_DOWN_S))
  while [ -n "${CLAIM_RELAY:-}" ] && kill -0 "$CLAIM_RELAY" 2>/dev/null && \
      [ "$SECONDS" -lt "$deadline" ]; do
    sleep 0.1
  done
  deadline=$((SECONDS + CLAIM_AFTER_DOWN_S))
  mark=$(wc -l <"$CLAIM_CHILDREN")
  ( "$CLAIM_AFTER_DOWN" ) &
  hook=$!
  while kill -0 "$hook" 2>/dev/null; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      printf '  readout abandoned after %ss\n' "$CLAIM_AFTER_DOWN_S"
      kill -KILL "$hook" 2>/dev/null || true
      while read -r child started; do
        claim_processes end "$child" || CLAIM_FAILED=1
      done < <(tail -n "+$((mark + 1))" "$CLAIM_CHILDREN")
      break
    fi
    sleep 0.1
  done
  wait "$hook" 2>/dev/null || true
}

claim_exit() {
  local rc="${1:-0}" cleanup_rc=0
  trap - EXIT
  trap '' INT TERM HUP USR1 USR2
  if [ "$CLAIM_ACTIVE" = 1 ]; then
    claim_processes owner || cleanup_rc=$?
    exec 7>&-
    CLAIM_LAUNCH=0
    if [ "$cleanup_rc" -eq 0 ] && [ "$CLAIM_FAILED" = 0 ] && \
        { [ "$CLAIM_ADMITTED" = 1 ] || \
          { [ "$CLAIM_OWNED" = 1 ] && [ "$CLAIM_PARENT" = 1 ] && [ "$CLAIM_ATTEMPTED" = 1 ]; }; }; then
      claim_down || cleanup_rc=$?
      if [ "$cleanup_rc" -eq 0 ] && [ -n "$CLAIM_AFTER_DOWN" ]; then claim_after_down; fi
    else
      printf 'CLAIM NOT ADMITTED launcher initialization or termination failed\n'
      CLAIM_FAILED=1
      [ "$rc" -ne 0 ] || rc=1
    fi
    # Keep our TCP delegate available through down's CAT readback.
    if [ -n "$RIGCTLD_PID" ]; then claim_processes end "$RIGCTLD_PID" || cleanup_rc=$?; fi
    if [ "$cleanup_rc" -ne 0 ]; then CLAIM_FAILED=1; rc=1; fi
    if declare -F witness_stop >/dev/null; then witness_stop || true; fi
    claim_close || rc=1
  fi
  # Reap recorded direct children, leaving unrelated shell jobs alone.
  if [ -n "$CLAIM_CHILDREN" ] && [ "$CLAIM_FAILED" = 0 ]; then
    while read -r child started; do wait "$child" 2>/dev/null || true; done <"$CLAIM_CHILDREN"
    [ -z "${CLAIM_RELAY:-}" ] || wait "$CLAIM_RELAY" 2>/dev/null || true
  fi
  [ -z "$CLAIM_CHILDREN" ] || rm -f "$CLAIM_CHILDREN"
  if declare -F capture_exit >/dev/null; then capture_exit "$rc" || rc=$?; fi
  exit "$rc"
}

claim_processes() {
  "${HFMODEM_PYTHON:-$VENV/python}" - "$@" "$$" "$REPO" "$CAT_PORT" "$PTT_PORT" \
      "$MODEL" "$AUDIO_IN" "$AUDIO_OUT" "$CLAIM_CHILDREN" <<'CLAIM_PROCESSES'
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time
import tomllib
from hfmodem.core import claim, down
from hfmodem.core.down_posix import Processes, device_holders, listeners, station, within
from hfmodem.core.hamlib import rigctld_port
from hfmodem.core.rigs import CAT_BACKENDS, profile_cat
from hfmodem.core.native import NativeChild, REAP_GRACE_S

mode, *args = sys.argv[1:]
root, repo, cat_port, ptt_port, model, capture, playback, records = args[-8:]
args = args[:-8]
processes = Processes(int(root), model)


def settings():
    path = os.environ.get('HFMODEM_STATION')
    body = tomllib.loads(Path(path).read_text()) if path else {}
    rig = body.get('rig', {})
    cat = rig['cat'] if 'cat' in rig else profile_cat(legacy_model=rig.get('model') or None)
    if cat not in CAT_BACKENDS:
        raise claim.ClaimError('unknown CAT backend: ' + str(cat))
    backend = CAT_BACKENDS[cat]
    return path, body.get('station', {}).get('port', 8737), backend, rig.get('host', '127.0.0.1'), rigctld_port(path)


def recorded():
    if not records:
        return {}
    return {int(pid): started for pid, started in
            (line.split() for line in Path(records).read_text().splitlines())}


def end(children):
    stopped = False
    for child in children:
        if child.alive():
            print(f'pid {child.pid} -- SIGTERM', flush=True)
            child.terminate()
            stopped = True
    deadline = time.monotonic() + REAP_GRACE_S
    for child in children:
        child.wait_gone(max(0, deadline - time.monotonic()))
    cleanup = set()
    fd = os.open(claim.mutex_path(), os.O_RDONLY)
    try:
        if os.fstat(fd).st_size:
            cleanup = {r.pid for r in claim.holders(fd, cleanup=True)}
    finally:
        os.close(fd)
    rows = processes.table()
    for child in children:
        if child.alive():
            if any(within(pid, child.pid, rows) for pid in cleanup):
                raise claim.ClaimError(f'cleanup in progress (pid {child.pid}); no escalation')
            print(f'pid {child.pid} -- SIGKILL', flush=True)
            child.kill()
    for child in children:
        if not child.wait_gone(5):
            raise claim.ClaimError(f'termination unresolved for pid {child.pid}')
        processes.ended[child.pid] = child.started
    return stopped


def inventory():
    claim.inherited(9)
    path, station_port, backend, host, port = settings()
    devices = claim.Devices(cat_port, ptt_port, capture, playback, backend)
    if backend == 'x6100_pc' and mode == 'daemon':
        held = claim.settled_openers(list(claim.serial_nodes(devices.cat_port)),
                                     deadline=time.monotonic() + 5)
        if held:
            raise claim.ClaimBusy('CAT endpoint contention: pid ' + ', '.join(str(row.pid) for row in held))
        return
    issued = None
    stopped = False
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        rows = processes.table(deadline)
        identities = {pid: row[3] for pid, row in rows.items()}
        if issued is None:
            issued = identities
        ancestors = {pid for pid in rows if within(processes.root, pid, rows)} | {os.getpid()}
        # Four separate questions of the system, each seconds long on a busy machine.
        with ThreadPoolExecutor(4) as ask:
            delegates = ask.submit(listeners, port) if backend == 'rigctld' else None
            stations = ask.submit(listeners, station_port)
            device_pids = ask.submit(device_holders, devices, deadline)
            matched = ask.submit(claim.holders, claim.ClaimDescriptor(9), deadline=deadline)
        delegates = delegates.result() if delegates else set()
        for pid in delegates:
            if pid not in rows or 'rigctld' not in rows[pid][2]:
                raise claim.ClaimError(f'delegated CAT listener unidentified: pid {pid}')
            print(f'delegated rigctld pid {pid} on {host}:{port}', flush=True)
        stations = {pid for pid, row in rows.items() if station(row[2])} | stations.result()
        protected = {pid for pid in rows if any(within(pid, s, rows) for s in stations)}
        device_pids = device_pids.result() - delegates
        matched = {r.pid for r in matched.result()}
        if time.monotonic() >= deadline:
            raise claim.ClaimError('cleanup inventory deadline expired')
        own = recorded()
        candidates = device_pids | matched | stations | (own.keys() & rows.keys()) | {
            pid for pid in rows if processes.legacy_target(pid, rows, set(), delegates)}
        if not candidates <= rows.keys():
            # A holder younger than this table: take the table again.
            continue
        targets, unknown = [], []
        for pid in sorted(candidates - delegates - protected):
            if pid in ancestors:
                if pid in device_pids:
                    unknown.append(pid)
                continue
            # A CLAIM_CHILDREN record holds process_started, the identity a table row carries.
            ours = own.get(pid) == identities[pid]
            if not within(pid, processes.root, rows) and not ours:
                continue
            if mode == 'daemon' and 'rigctld' not in rows[pid][2]:
                continue
            if issued.get(pid) != identities[pid] and not processes.inheritor(pid, matched, identities):
                raise claim.ClaimError(f'pid {pid} started after this down was issued')
            if ours or processes.legacy_target(pid, rows, matched, delegates):
                targets.append(NativeChild(pid, identities[pid], None, None, None))
            else:
                unknown.append(pid)
        if unknown:
            raise claim.ClaimError('unidentified device/claim holder(s): ' + ', '.join(map(str, unknown)))
        if time.monotonic() >= deadline:
            raise claim.ClaimError('cleanup inventory deadline expired')
        if not targets:
            if mode == 'daemon' and stopped:
                down.record_daemon_stop(claim.ClaimDescriptor(9))
            return
        stopped |= end(targets)
    raise claim.ClaimError('cleanup inventory did not settle within 45 s')


try:
    if mode == 'record':
        pid = int(args[0])
        print(pid, claim.process_started(pid), flush=True)
    elif mode in ('alive', 'end'):
        pid = int(args[0])
        started = recorded().get(pid)
        if not started:
            raise claim.ClaimError(f'child identity missing: pid {pid}')
        child = NativeChild(pid, started, None, None, None)
        if mode == 'alive':
            raise SystemExit(0 if child.alive() else 1)
        # Snapshot inheritors before terminating their parent; ancestry is lost
        # on reparenting, so a later owner inventory cannot recover this scope.
        rows = processes.table()
        matched = {r.pid for r in claim.holders(claim.ClaimDescriptor(9))}
        descendants = [NativeChild(p, rows[p][3], None, None, None)
                       for p in matched if p != pid and within(p, pid, rows)]
        end([child, *descendants])
    elif mode == 'settings':
        print('\n'.join(map(str, settings()[2:])))
    elif mode == 'cat-backend':
        down.record_cat_backend(claim.ClaimDescriptor(9), args[0])
    elif mode == 'daemon-starting':
        down.clear_daemon_stop()
        print(claim.process_started(processes.root))
    else:
        inventory()
except Exception as exc:
    print(f'NOT CONFIRMED: {exc}', file=sys.stderr, flush=True)
    raise SystemExit(1)
CLAIM_PROCESSES
}

# One rule for the CAT-to-PTT relationship, and it is the station's own:
# `core.ptt.derive_ptt_port` advances the interface index of a two-port adapter
# and refuses every other shape, rather than advancing any trailing digit — which
# on other naming conventions would name a wholly different adapter, quite
# possibly another radio's CAT port. Its refusal is the message printed here.
derive_ptt() {
  [ "${RIG_CAT_PTT:-0}" != 1 ] || return 0
  "${HFMODEM_PYTHON:-$VENV/python}" - "$1" <<'PY'
import sys
from hfmodem.core.ptt import derive_ptt_port
try:
    print(derive_ptt_port(sys.argv[1]))
except ValueError as exc:
    sys.exit(f"!! {exc}")
PY
}

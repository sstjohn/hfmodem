#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
# W9SSJ / FT-891 on-air launcher. One command per modem, so a rig window is spent
# transmitting rather than rediscovering how to start things.
#
# Everything here was learned the hard way on 2026-07-30. The comments say which
# part of the evening each line is standing in for.
#
#   ./tools/onair.sh check                      # no TX: every prerequisite, then stop
#   ./tools/onair.sh listen 7101500 [300]       # no TX: tune and decode what is there
#   ./tools/onair.sh power  [7101500]           # no TX: what the transmitter is set to
#   ./tools/onair.sh preflight                  # keys unmodulated; measures the rig
#   ./tools/onair.sh pactor WS8EOC [7101500]    # PACTOR-1 connect  (rigctld OFF)
#   ./tools/onair.sh pactor GW 7101500 --pactor2-only  # as a PACTOR-2-only modem
#   ./tools/onair.sh pactor-answer 7101500 900 --pactor2-only  # answer, capped at P2
#   ./tools/onair.sh vara   K9WRA  [7103800]    # VARA connect      (rigctld ON, RTS)
#   ./tools/onair.sh ardop  NS0A   [7103500] [BW]  # ARDOP connect  (rigctld tunes only)
#   ./tools/onair.sh ardop-mail GW CENTRE BW --mail-…   # Winlink exchange, ARDOP
#   ./tools/onair.sh rpr-mail GW CENTRE --mail-timeout S  # Winlink exchange, RPR
#   ./tools/onair.sh mercury-mail GW CENTRE BW --mail-…   # Winlink exchange, Mercury
#   ./tools/onair.sh data2g-mail GW CENTRE BW --mail-…    # Winlink exchange, Data2G
#   ./tools/onair.sh aether-mail GW CENTRE BW --mail-…    # Winlink exchange, Aether HF
#   ./tools/onair.sh ion-mail GW CENTRE 2450 --mail-…     # Winlink exchange, Ion HF
#   ./tools/onair.sh vara-mail GW CENTRE [BW] --mail-…  # Winlink exchange, VARA
#            # BW is 2300 (the default), 500, or 2750 — 2750 is bench-proven only
#   ./tools/onair.sh vara-chat | pactor-chat | chat     # chat sessions
#   ./tools/onair.sh vara-txcal                 # stepped transmit calibration
#   ./tools/onair.sh sabir 14100000             # ONE-WAY beacon for a WebSDR
#   ./tools/onair.sh rtty 14080000              # RTTY terminal; you key every over
#   ./tools/onair.sh pounce vara K9WRA 7103800  # wait out the occupant, then go
#   ./tools/onair.sh down                       # stop everything, prove PTT is low
#
# `down` goes BEFORE an arm on a pasted line, never after it: a trailing one is
# still running when the next arm begins, and it may only stop what was there
# when it was issued -- anything started later is named and left alone. Every
# verb that opens the rig first waits, a few seconds at most, for the previous
# arm's daemon to let go of the CAT port, and says how long that took.
#
# --witness adds a third-party KiwiSDR recording of the arm, alongside our own
# capture and on a clock that is not ours. It is placed once the gate has passed
# the channel, so an arm refused an occupied channel takes nobody's receiver and
# says nothing about a witness. It goes anywhere on the line and every keying
# verb takes it:
#
#   ./tools/onair.sh pactor WS8EOC 7101500 --witness
#
# The recording lands beside the session's own as captures/onair-MMDD-HHMM/
# witness.wav, and tools/witness_align.py registers the pair. It cannot delay or
# refuse an arm: a Kiwi with no free slot leaves the transmission untouched and
# says NO WITNESS at the end of it.
#
# The receiver is chosen near the GATEWAY, which is the station our own receiver
# is muted against while we key; the arm's teardown says which one it got, how far
# that one is from the gateway, and what it actually heard, so an arm that had no
# cover of the peer says so where it is read rather than in the write-up.
#
# --log NAME keeps the arm's transcript itself, so no `| tee` is needed and none
# should be used. It goes anywhere on the line and every verb takes it:
#
#   ./tools/onair.sh vara KE8LVA 7103800 --log vara-day-01-ke8lva
#
# The transcript lands as working/onair-MMDD-HHMM/NAME.log, under the same minute
# the session's audio is filed by and inside the index, so a report can cite it
# and a clone can open it. It holds every line the arm printed; what the terminal
# shows is the contact, and `ONAIR_VIEW=full ./tools/onair.sh ...` shows the rest
# of it there too.
#
# --force does NOT wait. It is the operator saying the channel is clear now, so
# the sense runs once, its reading is recorded, and the refusal is waived --
# POUNCE_WAIT is not spent reaching a verdict that has already been overruled.
# It waives the receive level too, which decides whether the arm can be read back
# rather than whether it may go out, including this launcher's initial no-audio
# check. The VARA ready caller separately checks its receiver before originating;
# --force does not waive that final check.
#
# POUNCE_WAIT is how long an occupied channel is waited out rather than refused,
# in seconds. Every verb in this file honours it — pactor, vara, ardop, both
# -mail forms and sabir — at 900 under `pounce` and 0, refuse at once,
# everywhere else. So does tools/autopilot.sh, whose --wait is the same budget
# said at the command line. tools/campaign.sh alone does not: it is unattended by
# definition, and its gate says out loud that it is dropping the budget rather
# than discarding it in silence.
#
# The serial ports come from the environment and this file has no default for
# them, because a device name is per-machine:
#   export CAT_PORT=…    the rig's CAT interface — `ls /dev/cu.*` to find it
#   export PTT_PORT=…    the line whose RTS keys the rig; on a two-interface
#                        adapter it is derived from CAT_PORT and can be left unset
#   export HAMLIB_BIN=…  only if your hamlib is a build of your own; a
#                        package-manager one is on PATH already
#   export HFMODEM_STATION=…  your station .toml. Every modem started from here
#                        then transmits at its [audio] tx_drive; without it they
#                        fall back to core.levels.TX_DRIVE
#   export WINLINK_PASSWORD=…  the secure-login answer for the -mail verbs. It
#                        is read from here, or from --mail-password-file FILE,
#                        and is never passed on to a modem as an argument.
#                        `--mail-password` STILL WORKS and is still a mistake:
#                        it is readable in `ps` by anything on this machine.
#
# Frequencies are the WINLINK PUBLISHED CENTRE. Every tool here derives
# dial = centre - 1500. Getting that backwards is silent and kills both
# directions at once.
set -euo pipefail

launcher_verb=
launcher_flight=
launcher_skip=0
for launcher_arg in "$@"; do
  if [ "$launcher_skip" = 1 ]; then launcher_skip=0; continue; fi
  case "$launcher_arg" in
    --log|--mail-password|--mail-password-file|--capture-id|--capture-root|--capture-parent-id|--capture-parent-kind|--recording|--record|--run-dir)
      launcher_skip=1 ;;
    --log=*|--mail-password=*|--mail-password-file=*|--capture-id=*|--capture-root=*|--capture-parent-id=*|--capture-parent-kind=*|--recording=*|--record=*|--run-dir=*|--no-record|--witness) ;;
    *)
      if [ -z "$launcher_verb" ]; then launcher_verb="$launcher_arg"
      else launcher_flight="$launcher_arg"; break; fi ;;
  esac
done
case "$launcher_verb" in
  check|power|listen|down)
    exec "${HFMODEM_PYTHON:-$(dirname "${BASH_SOURCE[0]}")/../.venv/bin/python}" \
      "$(dirname "${BASH_SOURCE[0]}")/onair.py" "$@"
    ;;
esac

# REPO, VENV, the two serial ports and the refusal when they are unset, and
# hamlib on PATH for everything started from here -- shrike, besra and sabir all
# run `rigctl` by name, and a build from source is on no machine's PATH. Shared
# with the three unattended launchers, which answer to the same environment.
source "$(dirname "${BASH_SOURCE[0]}")/lib/ports.sh"
if [ "${RIG_CAT_PTT:-0}" = 1 ]; then
  case "$launcher_verb:$launcher_flight" in
    vara:*|vara-mail:*|pounce:vara|pounce:vara-mail)
      exec "${HFMODEM_PYTHON:-$VENV/python}" \
        "$(dirname "${BASH_SOURCE[0]}")/onair.py" "$@"
      ;;
  esac
fi
case "${RIG_GENERIC_KEY:-}:$launcher_verb:$launcher_flight" in
  cat:pactor:*|cat:pactor-answer:*|cat:preflight:*|cat:pounce:pactor) ;;
  cat:*|vox:*|rts:*)
    # The launcher reads an address from the station file, and starts its own rigctld for it.
    case "$CAT_PORT" in *:[0-9]*) unset CAT_PORT ;; esac
    case "$launcher_verb" in
      pactor|pactor-answer|preflight|vara|vara-mail|ardop|ardop-mail|rpr-mail|mercury-mail|data2g-mail|aether-mail|ion-mail|sabir|vara-chat|pactor-chat|chat|vara-txcal|rtty|pounce)
        exec "${HFMODEM_PYTHON:-$VENV/python}" "$(dirname "${BASH_SOURCE[0]}")/onair.py" "$@" ;;
    esac ;;
esac
unset launcher_verb launcher_flight launcher_skip launcher_arg
: "${RIGCTLD_PORT:?RIGCTLD_PORT unresolved: ports.sh did not provide it}"
# The rig and the codec this station drives, `tune`, and the channel sense --
# shared with the unattended launchers, which need the verified dial and the
# same instrument held to a stricter rule.
source "$(dirname "${BASH_SOURCE[0]}")/lib/rig.sh"
RECORDING_FLAGS=()
RECORDING_DESTINATION=
RUN_DESTINATION=
WITNESS=
recording_args=()
global_args=()
while [ "$#" -gt 0 ]; do
  mail_word_count "$@"
  if [ "$MAIL_WORD_COUNT" = 2 ]; then
    recording_args+=("$1" "$2"); shift 2
    continue
  fi
  case "$1" in
    --log|--capture-id|--capture-root|--capture-parent-id|--capture-parent-kind)
      [ "$#" -gt 1 ] || die "$1 needs a value"
      global_args+=("$1" "$2"); shift 2 ;;
    --log=*|--capture-id=*|--capture-root=*|--capture-parent-id=*|--capture-parent-kind=*)
      global_args+=("$1"); shift ;;
    --recording|--record)
      [ "$#" -gt 1 ] || die "$1 needs a value"
      RECORDING_FLAGS+=("$1" "$2")
      [ "$1" != --record ] || RECORDING_DESTINATION="$2"
      shift 2 ;;
    --recording=*|--record=*)
      RECORDING_FLAGS+=("$1")
      case "$1" in --record=*) RECORDING_DESTINATION="${1#*=}" ;; esac
      shift ;;
    --no-record) RECORDING_FLAGS+=("$1"); shift ;;
    --witness) WITNESS=1; shift ;;
    --run-dir)
      [ "$#" -gt 1 ] || die "$1 needs a value"
      RUN_DESTINATION="$2"; shift 2 ;;
    --run-dir=*) RUN_DESTINATION="${1#*=}"; shift ;;
    *) recording_args+=("$1"); shift ;;
  esac
done
set -- "${recording_args[@]}" ${global_args[@]+"${global_args[@]}"}
RECORDING_DESTINATION="${RECORDING_DESTINATION:-$RUN_DESTINATION}"
relaunch=0
[ "${1:-}" != --capture-prepared ] || relaunch=1
recording_verb="${1:-}"
[ "$relaunch" = 0 ] || recording_verb="${2:-}"
case "$recording_verb" in
  pactor*|vara*|ardop*|rpr-mail|mercury-mail|data2g-mail|aether-mail|ion-mail|sabir|rtty|pounce)
    # The prepared pass is the first pass's re-exec: its flags were consumed
    # there and the policy it exported is the one this attempt runs under.
    if [ "$relaunch" = 1 ]; then
      case "${HFMODEM_RECORDING:-}" in
        off|contacts|everything) recording_source=inherited ;;
        *) die "prepared launch lost HFMODEM_RECORDING from its first pass" ;;
      esac
    else
      recording_selection=$("${HFMODEM_PYTHON:-$VENV/python}" -c '
import argparse, sys
from hfmodem.core.recording_policy import add_recording_argument, resolve_recording
p = argparse.ArgumentParser()
add_recording_argument(p)
p.add_argument("--record")
p.add_argument("--no-record", action="store_true")
a = p.parse_args()
try:
    result = resolve_recording(a.recording, record=a.record, no_record=a.no_record,
                               report=lambda message: print(message, file=sys.stderr))
except ValueError as exc:
    p.error(str(exc))
print(result.policy)
print(result.source)
' ${RECORDING_FLAGS[@]+"${RECORDING_FLAGS[@]}"}) || exit "$?"
      { IFS= read -r HFMODEM_RECORDING; IFS= read -r recording_source; } <<< "$recording_selection"
      export HFMODEM_RECORDING
    fi
    ;;
esac
MYGRID="${MYGRID:-}"
identity_verb="${1:-}"
[ "$identity_verb" != "--capture-prepared" ] || identity_verb="${2:-}"
if [ -n "$RECORDING_DESTINATION" ]; then
  case "$identity_verb" in
    pactor|pactor-answer) set -- "$@" --outdir "$RECORDING_DESTINATION" ;;
  esac
fi
if [ "$relaunch" = 0 ]; then
case "$identity_verb" in
  pactor*|vara*|ardop*|rpr-mail|mercury-mail|data2g-mail|aether-mail|ion-mail|sabir|chat)
    MYCALL="$(station_mycall)"
    [ -n "$MYCALL" ] || die "set MYCALL or [station] mycall before calling"
    ;;
  rtty) MYCALL="$(station_mycall)" ;;
esac
case "$identity_verb" in
  pactor|pactor-answer|pactor-chat|vara|vara-mail|vara-chat|ardop|ardop-mail|rpr-mail|mercury-mail|data2g-mail|aether-mail|ion-mail|chat)
    # Resolve final identity flags before CAT/audio setup. Freeze the fallback
    # so edits to the station file during a pounce cannot change this attempt.
    # Module launchers must validate in their actual snapshot environment.
    # The VARA script inserts its own package tree; mirror only that launcher.
    identity_pythonpath="${PYTHONPATH:-}"
    case "$identity_verb" in
      vara|vara-mail|vara-chat|pactor-chat|chat) identity_pythonpath="$REPO/packages/hfmodem${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
    call_identity=$(PYTHONPATH="$identity_pythonpath" \
      "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.core.identification \
      --mycall "$MYCALL" "${@:2}") || exit "$?"
    { IFS= read -r MYCALL; IFS= read -r IDCALL; } <<< "$call_identity"
    export MYCALL IDCALL
    ;;
esac
else
  case "$identity_verb" in
    pactor|pactor-answer)
      # Pass 1 may settle on an empty digital call; only an unset one was lost.
      [ -n "${MYCALL+set}" ] || die "prepared launch lost MYCALL from its first pass"
      [ -n "${IDCALL:-}" ] || die "prepared launch lost IDCALL from its first pass"
      ;;
  esac
fi
OPERATOR_DATA="${HFMODEM_DATA_DIR:-$REPO/operator-data}"

# PACTOR evidence is claimed before transcript/witness/modem/device work. The
# pure helper re-execs this same script with its exclusively opened transcript
# descriptor retained; other modem launchers keep their existing flow.
CAPTURE_PREPARED=0
if [ "${1:-}" = "--capture-prepared" ]; then
  CAPTURE_PREPARED=1
  shift
else
  if "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/capture_identity.py" classify --repo "$OPERATOR_DATA" -- "$@"; then
      handoff_args=("$@")
      [ -z "$WITNESS" ] || handoff_args+=(--witness)
      [ -z "$RECORDING_DESTINATION" ] || handoff_args+=(--run-dir "$RECORDING_DESTINATION")
      exec "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/capture_identity.py" launch \
        --repo "$OPERATOR_DATA" --script "${BASH_SOURCE[0]}" -- "${handoff_args[@]}"
  fi
fi
if [ "$CAPTURE_PREPARED" = 1 ]; then
  # The helper emits only fixed, quoted metadata assignments after checking the
  # explicit registered identity, final --outdir and actual retained descriptor.
  capture_metadata="$("${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/capture_identity.py" prepared --repo "$OPERATOR_DATA" -- "$@")"
  eval "$capture_metadata"
  capture_exit() {
    capture_rc=${1:-$?}
    if declare -F witness_stop >/dev/null; then witness_stop || true; fi
    "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/capture_identity.py" ended --repo "$OPERATOR_DATA" \
      --returncode "$capture_rc" -- --capture-id "$CAPTURE_ID" --capture-root "$CAPTURE_ROOT" || true
    return "$capture_rc"
  }
  capture_transcript_finish() {
    capture_outcome=finalized
    [ "$1" = 0 ] || capture_outcome=partial
    "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/capture_identity.py" transcript-complete --repo "$OPERATOR_DATA" \
      --outcome "$capture_outcome" -- --capture-id "$CAPTURE_ID" --capture-root "$CAPTURE_ROOT"
  }
  trap 'capture_exit' EXIT
fi

# ONE NAME FOR THIS RUN, DECIDED ONCE. pactor and sabir each formed exactly this
# string for their captures directory after their gate; it is settled here so the
# witness recording can be written into the same directory as `stream.wav` while
# the arm is still running, and the pair is then one `ls` rather than a search by
# clock. Under a pounce the name is the minute the verb started rather than the
# minute it keyed, which is what the witness log inside it is stamped with too.
if [ "$CAPTURE_PREPARED" = 0 ]; then
  SESSION="$OPERATOR_DATA/captures/onair-$(date +%m%d-%H%M)"
fi

# THE ARM'S TRANSCRIPT IS OPENED HERE, UNDER THE MINUTE THIS RUN OWNS.
#
# Not with `| tee ~/<arm>.log`: the shell opens
# that file with O_TRUNC before this script runs a line, so relaunching an arm
# under the same name destroys the first run's transcript -- and destroys it
# whether or not the second launch is allowed to proceed. That is what happened
# to the saved KE8LVA day-02 transcript on 2026-08-28: the relaunch was refused by the rig
# claim, nothing keyed, and all that was left of the arm was the refusal.
#
# The minute is the run's identity and it is already decided, so the transcript
# is filed by it and a relaunch cannot reach the earlier one. Within one minute
# the open appends, because two runs the clock cannot tell apart are still two
# runs and neither is worth less than the other.
#
# NAME is the arm's own, never a fixed word: hfmodem.tests.evidence keys logs by
# bare basename and the last path wins, so a tree full of arm.log would answer a
# report's quotation with some other slot's run and the gate would pass pointing
# at the wrong evidence.
#
# `working/` rather than `captures/` because it is the only one of the three
# evidence trees in the index: a transcript under a gitignored tree satisfies the
# quotation gate on this disk and leaves a clone with nothing. It costs the
# distribution nothing either -- publish/manifest.toml denies working/**.
#
# `pounce` re-invokes this file and hands the child --witness, but not this one:
# the child writes down the pipe this exec installed, so its output is in the
# transcript already, and passing it on would open a second tee onto one file.
LOG_NAME=
log_args=()
while [ $# -gt 0 ]; do
  mail_word_count "$@"
  if [ "$MAIL_WORD_COUNT" = 2 ]; then
    log_args+=("$1" "$2"); shift 2
    continue
  fi
  case "$1" in
    --capture-id|--capture-root|--capture-parent-id|--capture-parent-kind) shift 2 ;;
    --capture-id=*|--capture-root=*|--capture-parent-id=*|--capture-parent-kind=*) shift ;;
    --log)   LOG_NAME="${2:?a name must follow --log}"; shift 2 ;;
    --log=*) LOG_NAME="${1#*=}"; shift ;;
    *) log_args+=("$1"); shift ;;
  esac
done
set -- ${log_args[@]+"${log_args[@]}"}
#
# WHAT A PERSON SEES IS THE FILTERED END OF THAT TEE, AND ONLY WHEN IT IS A PERSON.
#
# The transcript helper timestamps and flushes saved lines, leaving their text
# intact -- the sweeps, tools/rehear and the console's milestone reader all read
# sample indices and per-cycle boundaries out of it. consolelib/view.py
# drops only the copy going to a screen, where five or six lines of grid
# arithmetic a cycle bury the one that says what came back.
#
# `-t 1` is the whole of the condition, and it is not a convenience. The console
# runs this launcher down a pipe and writes ITS stdout to the arm.log every
# analysis reads (consolelib/arm.py), so a filter here would empty that file.
# A pipe is another program's input and keeps everything; a terminal is a person
# watching a contact.
#
# ONAIR_VIEW=full shows every line, without editing anything mid-slot.
if [ "$CAPTURE_PREPARED" = 1 ] || [ -n "$LOG_NAME" ]; then
  if [ "$CAPTURE_PREPARED" = 0 ]; then
    ARM_LOG="$OPERATOR_DATA/working/${SESSION##*/}/$LOG_NAME.log"
    mkdir -p "${ARM_LOG%/*}"
  fi
  export HFMODEM_SESSION_TRANSCRIPT="${HFMODEM_SESSION_TRANSCRIPT:-$ARM_LOG}"
  transcript_target="$ARM_LOG"
  if [ "$CAPTURE_PREPARED" = 1 ]; then
    transcript_target="/dev/fd/$HFMODEM_CAPTURE_FD"
  fi
  if [ "$CAPTURE_PREPARED" = 1 ]; then
  if [ -t 1 ] && [ -x "${HFMODEM_PYTHON:-$VENV/python}" ]; then
    exec > >(exec 7>&- 8>&- 9>&-; capture_tee_rc=0; "${HFMODEM_PYTHON:-$VENV/python}" -u "$REPO/tools/launcher_transcript.py" "$transcript_target" | "${HFMODEM_PYTHON:-$VENV/python}" -u "$REPO/tools/consolelib/view.py" || capture_tee_rc=$?; capture_transcript_finish "$capture_tee_rc") 2>&1
  else
    exec > >(exec 7>&- 8>&- 9>&-; capture_tee_rc=0; "${HFMODEM_PYTHON:-$VENV/python}" -u "$REPO/tools/launcher_transcript.py" "$transcript_target" || capture_tee_rc=$?; capture_transcript_finish "$capture_tee_rc") 2>&1
  fi
  else
  if [ -t 1 ] && [ -x "${HFMODEM_PYTHON:-$VENV/python}" ]; then
    exec > >(exec 7>&- 8>&- 9>&-; "${HFMODEM_PYTHON:-$VENV/python}" -u "$REPO/tools/launcher_transcript.py" "$transcript_target" | "${HFMODEM_PYTHON:-$VENV/python}" -u "$REPO/tools/consolelib/view.py") 2>&1
  else
    exec > >(exec 7>&- 8>&- 9>&-; "${HFMODEM_PYTHON:-$VENV/python}" -u "$REPO/tools/launcher_transcript.py" "$transcript_target") 2>&1
  fi
  fi
  printf '  transcript: %s\n' "$ARM_LOG"
fi
if [ -n "${recording_source:-}" ]; then
  echo "Recording: $HFMODEM_RECORDING ($recording_source)"
fi

capture_modem_args=()
capture_witness_args=()
if [ "$CAPTURE_PREPARED" = 1 ] && [ "$CAPTURE_KIND" = arm ]; then
  capture_modem_args=(--capture-id "$CAPTURE_ID" --capture-root "$CAPTURE_ROOT" --capture-role modem)
  capture_witness_args=(--capture-id "$CAPTURE_ID" --capture-root "$CAPTURE_ROOT" --capture-role launcher-witness)
fi

# WHICH TREE KEYED THE RADIO, WRITTEN DOWN WHERE THE ARM IS READ.
#
# Every transcript names the gateway, the centre, the bandwidth and the codec
# gain, and none of them named the code. So a review reconstructing 2026-08-31's
# arms had to date each one against the commit log, and 05:14z resisted it: that
# arm ran on edits nobody had committed, and it cannot be reproduced.
#
# It is taken here, once, before any verb reads its positionals, so every arm in
# this file carries it and no protocol has to know. `pounce` re-invokes the
# launcher and the child inherits the answer rather than asking again.
#
# git is bounded and its failure is a word, never a wait: nothing in a rig window
# may queue behind a version-control question, so an unanswering repository is
# `tree: unknown` and the arm goes on to transmit.
TREE_TIMEOUT="$(command -v timeout || command -v gtimeout || true)"
tree_git() { ${TREE_TIMEOUT:+$TREE_TIMEOUT 2} git -C "$REPO" "$@" 2>/dev/null; }
tree_line() {
  local head branch dirty
  head="$(tree_git rev-parse --short HEAD)" || true
  [ -n "$head" ] || { printf '  tree: unknown\n'; return 0; }
  branch="$(tree_git rev-parse --abbrev-ref HEAD)" || true
  # Tracked paths only: an arm fills working/ with its own output while it runs,
  # and that is not a change to the code that ran.
  dirty="$(tree_git status --porcelain --untracked-files=no | cut -c4- | paste -sd, - | sed 's/,/, /g')" || true
  if [ -n "$dirty" ]; then
    printf '  tree: %s (%s) dirty — %s\n' "$head" "${branch:-?}" "$dirty"
  else
    printf '  tree: %s (%s) clean\n' "$head" "${branch:-?}"
  fi
}
if [ -z "${ONAIR_TREE:-}" ]; then
  ONAIR_TREE="$(tree_line)"; export ONAIR_TREE
  printf '%s\n' "$ONAIR_TREE"
fi

# THE WINLINK PASSWORD LEAVES ARGV HERE AND DOES NOT GO BACK.
#
# A secret spelled out as a flag argument is readable in `ps` by every process on
# this machine for the life of the run, and it is copied by anything that echoes
# a command line. Both happened: claim_rig records its own `ps -o command=` and
# the next launcher's "THE RIG IS ALREADY CLAIMED" prints it back, which put the
# password into a tee'd slot log on 2026-08-28.
#
# So `--mail-password` and `--mail-password-file` are taken off the line before
# any verb reads it, and what reaches the modem is WINLINK_PASSWORD in the
# environment, which no `ps` shows and no echo of a command line can carry. Every
# tool below honours it: shrike, kestrel and besra all resolve through
# `core.config.mail_password`. `pounce` re-invokes this file, and an exported
# variable survives that where a stripped flag would not.
pw_args=()
while [ $# -gt 0 ]; do
  mail_word_count "$@"
  case "$1" in
    --mail-password)      WINLINK_PASSWORD="${2:?the password must follow --mail-password}"; shift 2 ;;
    --mail-password=*)    WINLINK_PASSWORD="${1#*=}"; shift ;;
    --mail-password-file) WINLINK_PASSWORD="$(cat "${2:?--mail-password-file needs a path}")"; shift 2 ;;
    --mail-password-file=*) WINLINK_PASSWORD="$(cat "${1#*=}")"; shift ;;
    *) pw_args+=("${@:1:$MAIL_WORD_COUNT}"); shift "$MAIL_WORD_COUNT" ;;
  esac
done
set -- ${pw_args[@]+"${pw_args[@]}"}
export WINLINK_PASSWORD="${WINLINK_PASSWORD:-}"

# A flag that silently did not apply is the trap this file spends its length
# avoiding, so a verb with nothing to witness says so rather than ignoring it.
if [ -n "$WITNESS" ]; then
  case "${1:-}" in
    pactor|vara|ardop|ardop-mail|rpr-mail|mercury-mail|data2g-mail|aether-mail|ion-mail|vara-mail|sabir|pounce) ;;
    *) die "--witness records a third-party receiver alongside a transmission, \
and '${1:-}' does not key" ;;
  esac
fi

# The wait budget is judged here, once, before anything opens. It reaches the
# sense as a `float()` in a heredoc, so `POUNCE_WAIT=15m` used to die inside that
# python -- which the caller reads as exit 1, which is BUSY, which is a refusal
# naming an occupant that was never measured. A misspelt budget must not come
# back as somebody on the channel.
case "${POUNCE_WAIT:-0}" in
  *[!0-9]*) die "POUNCE_WAIT is whole seconds, and '$POUNCE_WAIT' is not" ;;
esac
if [ -n "${POUNCE_WAIT:-}" ]; then POUNCE_WAIT=$((10#$POUNCE_WAIT)); fi

pounce_acknowledge() {
  PYTHONPATH="$REPO/tools${PYTHONPATH:+:$PYTHONPATH}" "${HFMODEM_PYTHON:-$VENV/python}" -c \
    'import sys; from consolelib.launch import pounce_acknowledge; print(pounce_acknowledge(sys.argv[1]))' "$1"
}

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

# WHERE THE SECONDS BEFORE THE GATE WENT. The stretch between a campaign's dwell
# and key-down was accounted for once by reading the code, and the reading named
# the wrong item -- the witness, which is backgrounded and costs the arm nothing
# at all. Nothing in this file measured it, so the answer could only ever be a
# guess at which step was the expensive one.
#
# Each step ahead of the gate closes the one before it here, and the gate prints
# the line. Whole seconds off the shell's own clock: what is wanted is the step
# worth seconds, not the four that are worth milliseconds.
SETUP_AT=0
SETUP_LAST=
SETUP_MARKS=
took() {             # <the step that has just ended>
  claim_pending "$1"
  # rigctld_start calls rigctld_stop, and the nested one must not close the
  # segment its caller already closed -- a repeat of the same name is that.
  if [ "$1" != "$SETUP_LAST" ]; then
    SETUP_MARKS="${SETUP_MARKS:+$SETUP_MARKS, }$1 $((SECONDS - SETUP_AT))s"
    SETUP_LAST="$1"; SETUP_AT=$SECONDS
  fi
}
before_the_gate() {
  took power
  printf '  before the gate: %s (%ss since launch)\n' \
      "${SETUP_MARKS:-nothing timed}" "$SECONDS"
}

# A flag standing where a number should be is the quiet way to lose a session.
# Every keying verb takes its channel, and some a bandwidth, as bare positionals
# before the flags, so `ardop-mail GW 7103600 --mail-fetch` reads the bandwidth as
# `--mail-fetch` and shifts everything after it by one: the modem is then handed a
# bandwidth it cannot parse, refuses the whole call, and reports a usage error that
# says nothing about the frequency the operator actually meant. Numbers here never
# begin with a dash, so this cannot refuse a real one.
positional() {   # <what it is> <value>
  case "$2" in -*) die "<$1> was given the flag '$2'. Put $1 in before the flags -- \
otherwise it is read as $1 and every flag after it lands one place to the left." ;; esac
}

settle_port() { claim_twin inherited 9 7>&- 8>&- >/dev/null; }

rigctld_stop() {
  if [ "${RIG_CAT_PTT:-0}" = 1 ]; then cat_free_or_die; return; fi
  claim_pending daemon; claim_processes daemon
}

rigctld_cleanup() {
  [ -z "${RIGCTLD_PID:-}" ] || claim_processes end "$RIGCTLD_PID" || return
  [ -z "${RIGCTLD_PID:-}" ] || wait "$RIGCTLD_PID" 2>/dev/null || true
  RIGCTLD_PID=
}

rigctld_start() {
  [ "${RIG_CAT_PTT:-0}" != 1 ] || return 0
  [ "$1" = none ] || die "rigctld never holds the key"
  [ "${ONAIR_CAT_DELEGATED:-}" != 1 ] || [ "$CLAIM_OWNED" = 1 ] || return 0
  rigctld_stop || die "CAT cleanup failed"
  claim_daemon_start "${TMPDIR:-/tmp}/rigctld.log" || die "rigctld startup failed"
}

# Everything that has to be present before a modem is started. Named here rather
# than left to fail inside whichever tool reaches for it first: at the radio, a
# Python traceback out of a launcher reads like a code fault, and the operator
# goes looking for the wrong thing.
require_hardware() {
  took launch
  # Configuration and pathname checks open no device. Claim before resolving
  # the codecs or starting anything that can open CAT, audio or the keying line.
  require_ports
  { [ "${RIG_NAME:-}" = generic ] && [ "${RIG_CAT_PTT:-0}" = 1 ]; } || [ -e "$CAT_PORT" ] || die "CAT port $CAT_PORT missing — is the rig on and cabled?"
  [ "${RIG_CAT_PTT:-0}" = 1 ] || [ -e "$PTT_PORT" ] || die "PTT port $PTT_PORT missing — set PTT_PORT if the key \
is not on the second interface of the CAT adapter"
  claim_rig || exit $?
  echo "  CAT $CAT_PORT / PTT $PTT_PORT present"
  settle_port
  require_hamlib
  echo "  rigctl $(command -v rigctl)"
  # RESOLVED THE WAY THE MODEMS RESOLVE IT, and named. This asked only whether
  # the string appeared anywhere in the device table, so "codec present" was true
  # of a name that `find_device` would go on to refuse as ambiguous, and it said
  # nothing about which card a modem would end up on. What is printed now is the
  # index and full name each one will bind, from the one function that decides it.
  AUDIO_IN="$AUDIO_IN" AUDIO_OUT="$AUDIO_OUT" "${HFMODEM_PYTHON:-$VENV/python}" - <<'PY' || die "the modems cannot bind '$AUDIO' — the line above says why"
import sounddevice as sd
from hfmodem.core.devices import find_device
import os
for kind, name in (("in", os.environ["AUDIO_IN"]), ("out", os.environ["AUDIO_OUT"])):
    i = find_device(name, kind, required=True)
    print(f"  codec {kind:<3} {i}: {sd.query_devices(i)['name']}")
PY
}

# A usage error is not a failed connect. A modem's own non-zero exit means it ran
# and did not connect, which is an ordinary band result and must still reach
# prove_unkeyed. Exit 2 is argparse refusing the arguments, so nothing was ever
# transmitted -- and that printed a usage line followed by a clean PTT VERDICT:
# down, which reads exactly like an attempt that happened. `onair.sh vara GW C 500`
# was the case, back when --bw offered 2300 alone and the run looked complete.
refuse_usage_error() {
  if [ "${1:-0}" -eq 2 ]; then
    die "$2 refused its arguments (exit 2) -- NOTHING WAS TRANSMITTED. That is a
   launcher bug; do not record it as an attempt."
  fi
}

# A THIRD-PARTY RECEIVER, RUNNING BESIDE THE ARM, UNABLE TO COST IT ANYTHING.
#
# Everything this station knows about its own emission comes from its own capture
# stream, which is windowed, blanked across the keyed interval and now known to
# lose air in lumps -- and a splice cannot be found inside one of our recordings
# after the fact, because the grid, the window indices and stream.wav all count
# DELIVERED samples and stay consistent with each other while the whole
# arithmetic slides against the air. A KiwiSDR a few hundred miles off hears both
# stations on one clock with no windowing by us, which is the only vantage from
# which "did our packet land on the raster the gateway set" and "what did the
# gateway send, and when" are the same measurement.
#
# IT IS NEVER ALLOWED TO DELAY OR FAIL AN ARM. A Kiwi with no free slot, a
# receiver that drops mid-session, a network that stalls: all ordinary, and under
# `set -euo pipefail` any of them would end the run. So the recorder is a
# background job nothing waits on and nothing tests the status of, its output
# goes to a log rather than into the arm's own, and both functions here end at
# `return 0`. A witness failure that costs a transmit arm is worse than no
# witness at all -- and an arm that went out unwitnessed says so, because an
# absent file read later as "we did not witness this one" is a different claim
# from "the receiver dropped at 03:14".
#
# STARTED AFTER THE GATE, so a channel the sense refuses costs a volunteer's
# receiver nothing: a `pounce` re-invokes this file once per attempt, so five
# refusals would place five.
#
# PACTOR IS THE EXCEPTION, AND STARTS IT WITH THE GATE. A PACTOR arm is flown to
# measure our own first burst off the air, and from 12-08 every one keyed before
# its walk could end: placed after the gate, the walk raced the modem and lost.
# So the pactor verb starts the witness before the sense with a 60 s walk
# (`WITNESS_PLACE_S`), and `witness_ready` holds the first key until the walk
# has answered or that has run out. The cost is the one named above: a refused
# channel releases a receiver that had just been placed.
#
# Every other verb still starts it after the gate, below every other refusal --
# an unreadable argument, a CAT port somebody else is holding -- because each of
# those ends the arm as surely as the gate does. There, nothing waits on the
# recorder: the walk overlaps the modem's own startup, and over the 30 witnessed
# arms on file the handshake took 6 s to first audio (median, 27 s at the 90th
# and 165 s at the worst in the record), and the walk keeps the recorder's own
# 20 s budget.
WITNESS_PLACE_S="${WITNESS_PLACE_S:-60}"
WITNESS_PID=
WITNESS_RECORDED=
WITNESS_WAV=
# HOW LONG IT RECORDS. An arm's length is not known when it starts, so this is a
# ceiling and not a plan: overrunning costs a Kiwi slot somebody volunteered, and
# stopping early loses the tail, which is where the changeover and the
# acknowledgement live. What actually ends the recording is the arm ending. The
# ceiling is what bounds it when the launcher is killed outright and the
# recorder never hears the ask, and it allows the longest mail call
# (MAIL_CAP_S, winlink/limit.py) with a pounce, the connect and the close.
WITNESS_MAX_S="${WITNESS_MAX_S:-4800}"
witness_start() {       # <dial Hz> [gateway callsign] [walk seconds]
  claim_pending witness
  [ -n "$WITNESS" ] || return 0
  if [ "${HFMODEM_RECORDING:-everything}" = off ]; then
    printf '  witness: recording off; intentional absence\n'
    return 0
  fi
  mkdir -p "$SESSION" 2>/dev/null || true
  WITNESS_WAV="$SESSION/witness.wav"
  WITNESS_CONTROL="$SESSION/witness-control"
  mkfifo "$WITNESS_CONTROL"
  exec 14<>"$WITNESS_CONTROL"
  exec 15<"$WITNESS_CONTROL"
  exec 16>"$WITNESS_CONTROL"
  exec 14>&-
  export HFMODEM_RECORDING_CONTROL_OUT_FDS="${HFMODEM_RECORDING_CONTROL_OUT_FDS:+$HFMODEM_RECORDING_CONTROL_OUT_FDS,}16"
  witness_log_target="${WITNESS_LOG:-$SESSION/witness.log}"
  if [ "$CAPTURE_PREPARED" = 1 ]; then
    witness_log_target="/dev/fd/$HFMODEM_CAPTURE_WITNESS_LOG_FD"
  fi
  # THE GATEWAY IS THE POINT OF THE WITNESS ON ANY ARM THAT KEYS OVER IT. Our own
  # receiver is muted while we transmit, so a Kiwi placed near US records our
  # carrier and nothing of what the peer sent underneath it. Passing the callsign
  # puts the receiver near the station that has to be heard; without one the
  # recorder says so in its own log rather than leaving the coverage to be
  # assumed. The beacon verb has no gateway and passes none.
  HFMODEM_RECORDING_CONTROL_OUT_FDS= HFMODEM_RECORDING_CONTROL_FD=15 \
    "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/kiwi_witness.py" \
      --dial "$(printf '%d.%03d' "$(($1 / 1000))" "$(($1 % 1000))")" \
      --seconds "$WITNESS_MAX_S" --out "$WITNESS_WAV" \
      --witness-near "${WITNESS_NEAR:-us}" \
      --candidates "${HFMODEM_WITNESS_CANDIDATES:-$OPERATOR_DATA/kiwi-candidates.csv}" ${capture_witness_args[@]+"${capture_witness_args[@]}"} \
      ${3:+--place-seconds "$3"} ${2:+--peer "$2"} ${WITNESS_PREFER:+--prefer "$WITNESS_PREFER"} \
      7>&- 8>&- 16>&- >"$witness_log_target" 2>&1 &
  WITNESS_PID=$!
  WITNESS_STARTED=$SECONDS
  exec 15>&-
  # An optional recorder may fail before metadata discovery reaches it. A gone
  # child needs no teardown; a live child without an identity must fail closed.
  if claim_record "$WITNESS_PID"; then
    WITNESS_RECORDED=1
  else
    kill -0 "$WITNESS_PID" 2>/dev/null && exit 1
    WITNESS_RECORDED=
  fi
  # Every path out of this shell, including the gate's own refusal and `die`.
  trap 'claim_exit $?' EXIT
  printf '  witness: kiwi_witness pid %s -> %s (log %s)\n' \
      "$WITNESS_PID" "$WITNESS_WAV" "${WITNESS_LOG:-$SESSION/witness.log}"
  return 0
}

# The first key waits for the walk's answer, never longer than the walk may
# take, and goes ahead without a witness when there is none.
witness_ready() {
  [ -n "$WITNESS_PID" ] || return 0
  local log="${WITNESS_LOG:-$SESSION/witness.log}"
  local by=$((WITNESS_STARTED + ${WITNESS_PLACE_S%.*} + 5))
  while kill -0 "$WITNESS_PID" 2>/dev/null && [ "$SECONDS" -lt "$by" ] \
      && ! grep -qE '^WITNESS (PLACED|NONE|LATE)' "$log" 2>/dev/null; do
    sleep .2
  done
  if grep -qE '^WITNESS PLACED' "$log" 2>/dev/null; then
    printf '  witness recording, %ss after its walk began\n' "$((SECONDS - WITNESS_STARTED))"
  elif ! kill -0 "$WITNESS_PID" 2>/dev/null; then
    printf '  !! witness recorder exited before placing a receiver; the arm goes on without one (%s says why)\n' "$log"
  else
    printf '  witness not placed before the first key; the arm goes on (%s says why)\n' "$log"
  fi
  return 0
}

recording_available() {
  PYTHONPATH="$REPO/packages/hfhost${PYTHONPATH:+:$PYTHONPATH}" \
    "${HFMODEM_PYTHON:-$VENV/python}" -m hfhost.recordings "$1"
}


# The modem's index is where its --run-dir/--outdir sent it; the witness's own
# index stays beside the witness in the session.
selected_witness() {
  PYTHONPATH="$REPO:$REPO/tools:$REPO/packages/hfmodem:$REPO/packages/hfhost${PYTHONPATH:+:$PYTHONPATH}" \
    "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/witness_select.py" "${WITNESS_ROOT:-${RECORDING_DESTINATION:-$SESSION}}" "$WITNESS_WAV"
}

# Every way out of an arm reaches this -- unkey_and_exit, then the claim's and
# the capture's exit traps -- and the report, alignment included, is made once.
witness_stop() {
  [ -n "${WITNESS:-}" ] && [ -z "${WITNESS_STOPPED:-}" ] || return 0
  WITNESS_STOPPED=1
  if [ "${HFMODEM_RECORDING:-everything}" = off ]; then
    printf '  witness: recording off; intentional absence\n'
    return 0
  fi
  # A prepared capture keeps the log among its launcher metadata, not in the session.
  local log="${WITNESS_LOG:-$SESSION/witness.log}"
  [ -n "$WITNESS_PID" ] || [ -e "$log" ] || return 0
  exec 16>&-
  [ -z "${WITNESS_CONTROL:-}" ] || rm -f "$WITNESS_CONTROL"
  local pid="$WITNESS_PID" stream="${WITNESS_STREAM:-$SESSION/stream.wav}"
  WITNESS_PID=
  local stop_status=0 child_status=0
  if [ -n "$pid" ] && [ -n "${WITNESS_RECORDED:-}" ]; then
    claim_processes end "$pid" || stop_status=$?
  fi
  local checks=0
  while kill -0 "$pid" 2>/dev/null && [ "$checks" -lt 50 ]; do
    sleep .02
    checks=$((checks + 1))
  done
  if [ -n "$pid" ]; then
    if kill -0 "$pid" 2>/dev/null; then
      child_status=1
    else
      wait "$pid" 2>/dev/null || child_status=$?
    fi
  fi
  sed -n '/^WITNESS/s/^/  /p' "$log" 2>/dev/null || true
  if [ "$stop_status" -ne 0 ] || [ "$child_status" -ne 0 ] || grep -qE '^WITNESS (SHORT|NONE)' "$log" 2>/dev/null; then
    # "!! NO WITNESS" is what the console's arm summary looks for.
    printf '  !! NO WITNESS for this arm -- witness unavailable: capture failed; %s.\n' "$log says why"
    return 0
  fi
  if [ "${HFMODEM_RECORDING:-everything}" = contacts ]; then
    local selected local_path witness_path payload
    selected="$(selected_witness)"
    if [ -n "$selected" ]; then
      while IFS='|' read -r local_path witness_path payload; do
        timeout 120 "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/witness_align.py" \
            "$local_path" "$witness_path" --selection "$payload" 2>/dev/null \
            | sed -n '/^WITNESS/s/^/  /p' || true
      done <<< "$selected"
      return 0
    fi
  fi
  if recording_available "$WITNESS_WAV"; then
    if recording_available "$stream"; then
      timeout 120 "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/witness_align.py" \
          "$stream" "$WITNESS_WAV" 2>/dev/null \
          | sed -n '/^WITNESS/s/^/  /p' || true
    fi
    printf '  witness: %s\n  the whole lag table is:\n    %s/python %s/tools/witness_align.py %s %s\n' \
        "$WITNESS_WAV" "$VENV" "$REPO" "$stream" "$WITNESS_WAV"
  else
    if grep -qE '^WITNESS COVERAGE: everything; retained [1-9]' "$log" 2>/dev/null; then
      printf '  witness unavailable here (possibly moved); continuous coverage indexed in %s/witness\n' "$SESSION"
    elif grep -qE '^WITNESS COVERAGE: contact-only; retained [1-9]' "$log" 2>/dev/null; then
      printf '  witness unavailable here (possibly moved); contact-only coverage indexed in %s/witness\n' "$SESSION"
    elif grep -qE '^WITNESS COVERAGE: contact-only; retained 0 ' "$log" 2>/dev/null; then
      printf '  witness: contact-only; no retained contact (%s)\n' "$log"
    elif [ "${HFMODEM_RECORDING:-everything}" = contacts ]; then
      printf '  !! NO WITNESS for this arm -- witness unavailable: capture failed; %s.\n' "missing completion in $log"
    else
      printf '  witness unavailable here (possibly moved); %s says why\n' "$log"
    fi
  fi
  return 0
}

# The end of every keying verb. A modem's own non-zero exit is an ordinary band
# result, and under `set -e` it takes the power reading and the PTT verdict with
# it; prove_unkeyed's own 1 is a quiet band, which is routine and not the verb's
# answer to report.
#
# The tool named is the one whose exit 2 is argparse. sabir names none: it spends
# 2 on its own refusals ahead of the key, and those must reach the verdict.
unkey_and_exit() {          # <the modem's status> <dial> [<tool argparsed>]
  local rc="$1" cat_ready=1
  if [ "$CLAIM_ADMITTED" = 0 ]; then
    [ "$rc" -ne 0 ] || rc=1
    exit "$rc"
  fi
  [ -z "${3:-}" ] || refuse_usage_error "$rc" "$3"
  if [ "${3:-}" = kestrel_connect.py ]; then
    # VARA has exited and released PTT. Release its CAT daemon before the
    # power query can fall back to opening the serial port directly.
    if ! rigctld_stop; then
      echo "  VARA CAT cleanup failed -- skipping the contended power query"
      cat_ready=0
      [ "$rc" -ne 0 ] || rc=1
    fi
  fi
  [ "$cat_ready" -eq 0 ] || rig_power "$2"
  prove_unkeyed || true
  witness_stop
  exit "$rc"
}

# What a verb spends when the gate refused an occupied channel, and the only
# status `pounce` will key again on.
CHANNEL_BUSY=4
refuse_busy() {
  printf '\n!! %s\n' "$*" >&2
  exit "$CHANNEL_BUSY"
}

# ONE GATE, AND EVERY VERB THAT KEYS GOES THROUGH IT. `pactor` grew a sense on
# 2026-08-09 and `vara` learned to spell `--force` on 2026-08-14; `ardop` and
# `ardop-mail` went from require_hardware to key-down with no check of any kind,
# and that path had never had any occupancy sensing to switch off. Roughly 120
# keyings went out blind on 7101.5, 7103.2, 7103.5, 7103.8, 7106.5 and three
# 80 m channels, with nothing for `--force` to override because there was
# nothing to override.
#
# It takes the dial and the verb's trailing arguments. What is left after
# `--force` is taken out lands in KEY_ARGS for the tool; KEY_FORCE carries the
# flag on to tools with their own gate. VARA judges occupancy after its codec
# is ready; the other verbs keep their shell occupancy decision here.
#
# THIS IS THE LAST THING A VERB DOES BEFORE IT STARTS A MODEM, and everything a
# verb can do beforehand it does beforehand — the hardware check, the daemon, the
# power reading. Under POUNCE_WAIT this is where the run stands and waits, so
# anything left ahead of it would be paid out of the gap instead.
gate_channel() {
  claim_pending gate
  local dial="$1" modem="$2" bw="$3" a rc=0 free_ident free_kind free_at
  shift 3
  # A BARE WORD AHEAD OF THE FLAGS IS A POSITIONAL THIS VERB HAS NO PLACE FOR.
  # Every positional a verb takes it reads before it gets here, so anything left
  # over is the operator meaning something the launcher cannot do -- and it went
  # to the modem unremarked, which put a call announced at BW200 on the air at
  # 2000. station.toml refuses an unknown key for exactly this reason: a setting
  # that silently did not apply is, on a transmitter, the difference between a
  # hot input and a working one. After a flag the rule stops, because a flag's
  # value is a bare word too and it is the modem's business.
  KEY_ARGS=(); KEY_FORCE=; local flagged=
  while [ "$#" -gt 0 ]; do
    mail_word_count "$@"
    if [ "$MAIL_WORD_COUNT" = 2 ]; then
      KEY_ARGS+=("$1" "$2"); flagged=1; shift 2
      continue
    fi
    a="$1"; shift
    case "$a" in
      --force) KEY_FORCE=--force; flagged=1 ;;
      force)   die "say --force -- a bare 'force' is not a flag" ;;
      -*)      KEY_ARGS+=("$a"); flagged=1 ;;
      *)       [ -n "$flagged" ] || die "'$a' is one positional more than this verb \
takes -- the usage at the top of \
${BASH_SOURCE[0]##*/} says what each verb reads, and its flags come after"
               KEY_ARGS+=("$a") ;;
    esac
  done
  before_the_gate
  # A wait that cannot change the answer is the slot spent for nothing: --force
  # waives the refusal below, and the operator gave the word because the channel
  # is clear NOW. The sense still runs, prints and records; deaf is still fatal.
  local wait_s="${POUNCE_WAIT:-0}"; [ -n "$KEY_FORCE" ] && wait_s=0
  if [ "$modem" = vara ]; then
    # Kestrel opens and warms the codec before judging fresh RX windows. A
    # shell clear decision followed by startup and another eight-second sense
    # cost the September 10 pounces their gap. Keep receiver readiness here,
    # and put the one occupancy decision next to the ready caller instead.
    claim_pending tune
    tune "$dial"
    gate_rx_level
    # Append these after user flags: --listen-first 0 must not bypass the
    # launcher's guard now that its evidence is collected by the modem.
    KEY_ARGS+=(--pounce-wait "$wait_s" --listen-first 8)
    printf '  occupancy check delegated to ready VARA caller (wait budget %ss)\n' "$wait_s"
    return 0
  fi
  case "$KEY_FORCE:$modem" in
    --force:mercury|--force:data2g|--force:aether|--force:ion)
      tune "$dial"
      echo "  --force: calling now, without listening first"
      return 0 ;;
  esac
  sense_channel "$dial" "$modem" "$bw" "$wait_s" || rc=$?
  # Deaf is answered ahead of --force and is fatal: the flag is the operator's
  # ears overruling the detector, and a station with no receiver gives them
  # nothing to weigh. The two shared an exit code once, and --force then keyed
  # over an occupant nobody here could have heard.
  case "$rc" in
    0) ;;
    2) die "no '$AUDIO' input — this station cannot hear the channel, so it may not call on it" ;;
    3) exit 3 ;;
    # A HOST SAYING IT IS FREE IS A GO-AHEAD, NOT A WAIVER. Nothing was
    # overruled here: the sense read an ident out of the channel and the station
    # that owns it has no link in progress, so the wait budget has nothing left
    # to buy and is not spent. `--force` never came into it.
    5) read -r free_ident free_kind free_at <<<"$(host_free)"
       printf '  host %s free on %s — %s, calling now\n' \
              "$free_ident" "$dial" "$free_kind"
       export HOST_FREE_IDENT="$free_ident" HOST_FREE_AT="$free_at" ;;
    *) [ -n "$KEY_FORCE" ] || refuse_busy "channel in use, and the ${wait_s}s wait budget is \
spent — listen first, or pass --force to override"
       # The operator listening to the channel is a better instrument than a
       # window, and is the only thing that should ever override it — never a
       # threshold edited to let a run through.
       echo "  --force: calling anyway over an occupant" ;;
  esac
  gate_rx_level
}

# WHAT THE RECEIVER IS DELIVERING, ASKED WHILE NOTHING IS KEYED -- and the policy
# an operator at the console gets. `rx_level` (lib/rig.sh) is the instrument, and
# carries what its three answers mean and what moved 16 dB the night they were
# measured; lib/attempts.sh holds the other policy over the same reading.
#
# ASKED AFTER TUNING (by the shell sense, or explicitly for VARA), so the level
# is the channel this arm gets rather than the last one's. A refusal is the
# operator's to waive, because what the level decides is whether the arm can be
# read afterwards and not whether it may go out. The modem's readiness checks
# remain separate: the final VARA receiver check cannot be waived with --force.
#
# IT REFUSES WITH 1 RATHER THAN CHANNEL_BUSY, so `pounce` does not go round
# again: another window is what a taken channel needs, and no number of them
# turns a gain up.
gate_rx_level() {
  claim_pending rx-level
  local rc=0
  rx_level || rc=$?
  case "$rc" in
    0) ;;
    2) [ -n "$KEY_FORCE" ] || die "no audio from '$AUDIO' -- this station cannot hear the channel it is
   about to key on; pass --force to key anyway"
       echo "  --force: calling anyway on a codec delivering nothing" ;;
    3) echo "  quiet but live: calling anyway; nothing keyed from here may read back" ;;
    *) [ -n "$KEY_FORCE" ] || die "the receive level cannot carry this arm -- set the
   gain the line above names and call again, or pass --force to key anyway"
       echo "  --force: calling anyway on a receiver at that level" ;;
  esac
}

# WHAT THE TRANSMITTER IS SET TO. A silence at 5 W and one at 100 W are different
# results, so the session record carries it.
#
# It has to come over CAT. The witness tap cannot supply it: measured the same
# night, the monitor reads rms 0.3157 at 5 W and 0.3163 at 50 W, because it
# watches the modulation stage and not the output.
#
# Over the daemon when one is up, over the port when none is — rigctld owns the
# CAT port for as long as it runs. Hamlib converts to watts, because 0.05 means
# 5 W on this rig and something else on the next one, and a launcher does not get
# to assume a scale it can ask for.
#
# Asked before the gate rather than after it: RFPOWER does not change while a
# verb waits for the channel, and over the port it is two `rigctl` opens of a
# 38400-baud adapter — 0.5 s that used to fall between the channel clearing and
# key-down.
rig_power() {
  if [ "${RIG_CAT_PTT:-0}" = 1 ]; then cat_owner power; return; fi
  took daemon
  local dial="$1" level watts
  level="$(printf '\\get_level RFPOWER\nq\n' | nc -w 3 127.0.0.1 "$RIGCTLD_PORT" 2>/dev/null | sed -n 1p || true)"
  case "$level" in ''|*[!0-9.]*)
    level="$(claim_native rigctl -P NONE -m "$MODEL" -r "$CAT_PORT" -s "$BAUD" ${CAT_LINES:+"$CAT_LINES"} l RFPOWER 2>/dev/null | sed -n 1p || true)" ;;
  esac
  case "$level" in ''|*[!0-9.]*)
    echo "  TX power: CAT did not answer; power setting unavailable"
    return 0 ;;
  esac
  watts="$(printf '\\power2mW %s %s %s\nq\n' "$level" "$dial" "$RIG_MODE" \
             | nc -w 3 127.0.0.1 "$RIGCTLD_PORT" 2>/dev/null | sed -n 1p || true)"
  case "$watts" in ''|*[!0-9]*)
    watts="$(claim_native rigctl -P NONE -m "$MODEL" -r "$CAT_PORT" -s "$BAUD" ${CAT_LINES:+"$CAT_LINES"} 2 "$level" "$dial" "$RIG_MODE" \
               2>/dev/null | sed -n 1p || true)" ;;
  esac
  case "$watts" in
    ''|*[!0-9]*) printf '  TX power: RFPOWER %s (setting)\n' "$level" ;;
    *)           printf '  TX power: RFPOWER %s -> %d.%01d W setting\n' "$level" \
                        "$((watts / 1000))" "$((watts % 1000 / 100))" ;;
  esac
}

# THE CAT PORT CHANGES HANDS ONCE, AND THE LAUNCHER PROVES IT RATHER THAN
# ASSUMING IT. shrike is the one modem that opens the port itself: a long-lived
# `rigctl` sets the dial and a one-shot reads it back, and a `rigctl` that cannot
# open the device writes its refusal to stderr and prints nothing on stdout. So a
# contended open reaches shrike as an EMPTY readback -- and since 2026-08-15 an
# empty readback refuses the run outright (`QSY UNVERIFIED`, shrike/onair.py),
# where it used to warn and key. That turned a wrong-frequency risk into a
# refusal, which costs the whole slot: the gate has already waited the channel
# out by then and the gap closes while shrike exits.
#
# The pactor arm opens CAT twice before this -- `rig_power`, then `tune` inside
# the gate -- and both are short-lived `rigctl`s that this shell waits on, so the
# usual answer is yes on the first ask. It is asked anyway, because "the last
# opener has probably exited" is not a handover, and this runs on a shared
# machine where another launcher's rigctld can appear between the gate and here.
# One `lsof` on this station's adapter: 0.15 s, measured 2026-08-15.
#
# ASKED, NOT WAITED OUT. lsof is the only instrument that answers *who* -- a
# failed open only answers "not you" -- and it is the same one `down`,
# `rigctld_stop` and `rigtest.sh preflight` ask. A holder still there after
# `rigctld_stop` is not a `rigctl` mid-exit; it is a process that will not leave
# on its own, and sleeping on it spends the gap before saying so.
cat_free_or_die() {
  if [ "${RIG_NAME:-}" = generic ] && [ "${RIG_CAT_PTT:-0}" = 1 ]; then return 0; fi
  claim_pending cat-free
  local held
  held="$(lsof "$CAT_PORT" 2>/dev/null)" || return 0
  [ -n "$held" ] || return 0
  printf '%s\n' "$held" | sed 's/^/  /'
  die "$CAT_PORT is held, and shrike opens it directly -- it would read no
   frequency back and refuse the run (QSY UNVERIFIED). Stop the holder above,
   or run tools/onair.sh down, and call again."
}

# A receiver that hears the band is the only proof PTT is actually down. A dead
# input and a keyed transmitter look identical from every other angle.
prove_unkeyed() {
  claim_worker "${HFMODEM_PYTHON:-$VENV/python}" - <<PY
from hfmodem.core import claim
import atexit
admission = claim.inherited(9, launch=True)
def admission_failed():
    if admission.fd is not None:
        admission.failed()
        print("CLAIM NOT ADMITTED capture open failed", flush=True)
atexit.register(admission_failed)
import math
import numpy as np, sounddevice as sd
from hfmodem.core.levels import NO_AUDIO_CAUSE, is_digital_silence
ins = [i for i, x in enumerate(sd.query_devices())
       if "$AUDIO" in x["name"] and x["max_input_channels"] > 0]
if not ins:
    # Not a check to skip when the codec is absent: with no receiver there is no
    # way to tell a quiet band from a transmitter that never let go of the line.
    print("  no '$AUDIO' input — CANNOT PROVE PTT IS DOWN")
    raise SystemExit(1)
with sd.InputStream(samplerate=48000, channels=1, device=ins[0]) as stream:
    admission.opened()
    a, overflow = stream.read(int(0.7 * 48000))
r = float(np.sqrt(np.mean(a.astype(float) ** 2)))
# THREE OUTCOMES, NOT TWO. This named one cause -- a stuck transmitter -- for
# every reading under 0.01, and on 2026-08-14 printed it beside the exit trap's
# own "PTT VERDICT: down" from the same run: two statements, one output, flatly
# contradicting each other. A dead codec reads about 0.00007, and a live
# receiver 0.05-0.20; the decade between is a codec that is present and
# delivering quiet audio, which a keyed transmitter does not produce. Naming a
# cause the reading cannot support sends the operator to the wrong end of the
# station -- to the keying line, when the radio's own AF gain is where the
# answer was.
if r > 0.01:
    print(f"  receiver rms {r:.5f} -> LIVE, not transmitting")
elif not is_digital_silence(a):
    print(f"  receiver rms {r:.5f} ({20 * math.log10(r):.1f} dBFS) -> QUIET: the codec is delivering audio and "
          "the band is not. Check the radio's AF gain, its VFO and its mode "
          "before suspecting the keying line.")
else:
    print(f"  receiver rms {r:.5f} -> NO AUDIO: {NO_AUDIO_CAUSE}")
raise SystemExit(0 if r > 0.01 else 1)
PY
}

pactor_qrt_request() {
  if [ -n "${qrt_grace:-}" ] && [ -z "$qrt_end" ]; then
    qrt_end=$((SECONDS + QRT_LIMIT_S + qrt_grace))
  fi
  if [ "$pactor_qrt_sent" = 0 ]; then
    pactor_qrt_pending=1
    if [ "$pactor_qrt_ready" = 1 ]; then
      pactor_qrt_sent=1
      kill -USR2 "$CLAIM_PID" 2>/dev/null || true
    fi
  fi
}

pactor_run() {
  local pactor_qrt_sent=0 pactor_qrt_pending=0 pactor_qrt_ready=0 rc=0
  trap 'pactor_qrt_request' USR2
  if claim_start "$@"; then
    pactor_qrt_ready=1
    [ "$pactor_qrt_pending" = 0 ] || pactor_qrt_request
    qrt_wait "$CLAIM_PID"
    claim_wait || rc=$?
  else
    rc=$?
  fi
  # Ignored from here: a request that comes late would end this shell ahead of its cleanup.
  trap '' USR2
  return "$rc"
}

# USR2 interrupts bash's wait (status above 128) without ending the driver. Any other
# status, 127 for a pid that is no child, means it has ended; claim_wait then collects
# its status and its relay. A close is watched instead, to end a modem that never answers.
qrt_wait() {
  local status
  while [ -z "${qrt_end:-}" ]; do
    status=0
    wait "$1" || status=$?
    [ "$status" -gt 128 ] && kill -0 "$1" 2>/dev/null || return 0
  done
  while kill -0 "$1" 2>/dev/null; do
    if [ "$SECONDS" -ge "$qrt_end" ]; then
      echo '  the modem does not answer; ending it'
      # A modem's keying line falls with it. A launcher below this one ends its own.
      [ "$qrt_grace" -gt 0 ] || kill -KILL "$1" 2>/dev/null || true
      [ -z "$qrt_modes" ] || stty "$qrt_modes" 2>/dev/null || true
      exit 130
    fi
    sleep 0.1 || true  # a terminal's Ctrl-C ends the sleep too
  done
}

qrt_again() {
  local near=$((SECONDS + QRT_ANSWER_S + qrt_grace))
  [ "$qrt_end" -le "$near" ] || qrt_end=$near
  # Bash leaves Ctrl-C ignored in a launcher it starts in the background.
  [ "$qrt_grace" = 0 ] || kill -USR1 "$CLAIM_PID" 2>/dev/null || true
}

qrt_interrupt() {
  if [ "${pactor_qrt_ready:-0}" = 0 ]; then exit 130; fi
  if [ -z "$qrt_end" ]; then pactor_qrt_request; else qrt_again; fi
}

# A modem that closes its link on the first Ctrl-C. A terminal gives it that Ctrl-C
# as well, and its second one stops it, so this shell only passes the request on and
# waits. A modem that does not answer is ended from here. Before the modem is admitted
# nothing is keyed, and Ctrl-C ends the launch.
goodbye_run() {
  local rc=0 qrt_end='' qrt_grace=0 qrt_modes
  [ "$1" != "$0" ] || qrt_grace=$QRT_NESTED_S
  qrt_modes=$(stty -g 2>/dev/null) || qrt_modes=
  trap 'qrt_interrupt' INT USR1
  pactor_run "$@" || rc=$?
  trap 'exit 130' INT
  trap '' USR1
  return "$rc"
}

case "${1:-}" in

preflight)  # Keys UNMODULATED, so a sideband transmitter emits nothing.
  require_hardware
  # A native CAT preflight owns the serial port; a TCP preflight needs its daemon.
  cat_settings=$(claim_processes settings) || die "CAT settings failed"
  if [ "${cat_settings%%$'\n'*}" = rigctld ]; then
    rigctld_start none
  else
    rigctld_stop || die "CAT cleanup failed"
  fi
  say "preflight (keys unmodulated; no RF)"
  # ITS OWN FILE, deliberately. Preflight measures the audio path and the keying
  # line; it is not a transmission and must not inherit a rule set that can
  # refuse one. Pointing it at the session's station.toml made it ask the
  # operator for a licence class to measure a sound card, which is the wrong
  # question at the wrong moment. The device name is what has to agree between
  # the two files, and that is checked below.
  rc=0
  claim_pending modem
  claim_run "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem rig "${HFMODEM_STATION:-$REPO/station.toml}" --preflight || rc=$?
  [ "$CLAIM_ADMITTED" = 1 ] || exit "$rc"
  prove_unkeyed || rc=$((rc ? rc : $?))
  exit "$rc"
  ;;

pactor)  # shrike opens the CAT port ITSELF, so the daemon must let go of it, and
         # stay gone: this is the one verb that runs with no daemon at all.
  gw="${2:?gateway callsign}"; centre="${3:-7101500}"
  positional centre "$centre"
  require_hardware
  say "PACTOR-1 $MYCALL -> $gw, centre $centre (dial $((centre - 1500)))"
  # A port still held after this is `cat_free_or_die`'s to refuse, and it names
  # the holder; ending the arm here would be the same refusal without the name.
  if [ "${RIG_CAT_PTT:-0}" != 1 ]; then
    claim_processes cat-backend serial || die "CAT backend handoff failed"
  fi
  rigctld_stop || true
  rig_power "$((centre - 1500))"
  # ONE FLAG SETS THE SENSE AND THE SESSION. The P1/P2 ceiling is read here to
  # pick the band judged, and passed through untouched to shrike, which is what
  # holds the link there -- a call sensed at 1200-1800 Hz and then allowed to
  # upgrade would key 380-2620 over a channel nobody measured. P2's two tones
  # also fit inside this band; --p2-mail enforces the ceiling in the modem.
  pbw=
  pactor_args=("${@:4}")
  while [ "${#pactor_args[@]}" -gt 0 ]; do
    mail_word_count "${pactor_args[@]}"
    case "${pactor_args[0]}" in --pactor1-only|--pactor2-only|--p2-mail) pbw=1 ;; esac
    pactor_args=("${pactor_args[@]:$MAIL_WORD_COUNT}")
  done
  # The sense reads the destination out of any Robust Call in the window, and a
  # call addressed to the station we are about to call is worth saying so.
  export DXCALL="$gw"
  unset HOST_FREE_IDENT HOST_FREE_AT
  witness_start "$((centre - 1500))" "$gw" "$WITNESS_PLACE_S"
  # `--force` is consumed here, not passed on: shrike has no such flag, and the
  # decision it overrides is this one.
  gate_channel "$((centre - 1500))" pactor "$pbw" "${@:4}"
  out="$SESSION"
  # The handover itself, and the last thing before the port stops being ours.
  cat_free_or_die
  witness_ready
  # Let a mail arm select its own idle hold (96 cycles); passing the probe's
  # 12 here suppresses that default. Explicit --hold below still wins.
  pactor_hold=12
  pactor_args=("${KEY_ARGS[@]+"${KEY_ARGS[@]}"}")
  while [ "${#pactor_args[@]}" -gt 0 ]; do
    mail_word_count "${pactor_args[@]}"
    case "${pactor_args[0]}" in --mail-fetch|--mail-send|--mail-send=*) pactor_hold=0 ;; esac
    pactor_args=("${pactor_args[@]:$MAIL_WORD_COUNT}")
  done
  # --serial/--ptt-port are the arm gate's demand: without them shrike refuses
  # at "NOT KEYING" before the rig object exists.
  rc=0
  claim_pending modem
  pactor_run "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.shrike.onair --transmit \
      --serial "$CAT_PORT" --ptt-port "$PTT_PORT" \
      --audio-out "$AUDIO_OUT" --audio-in "$AUDIO_IN" \
      --mycall "$MYCALL" --dxcall "$gw" --dial "$((centre - 1500))" \
      --retries 20 --max-cycles 48 --hold "$pactor_hold" --outdir "$out" ${capture_modem_args[@]+"${capture_modem_args[@]}"} ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} || rc=$?
  echo "  captures: $out"
  unkey_and_exit "$rc" "$((centre - 1500))" "shrike onair"
  ;;

pactor-answer)  # Keys only when a station calls $MYCALL, so no channel gate.
  centre="${2:?centre frequency}"; secs="${3:-900}"
  positional centre "$centre"
  positional seconds "$secs"
  require_hardware
  say "PACTOR-1 answer as $MYCALL, centre $centre (dial $((centre - 1500))), ${secs}s"
  if [ "${RIG_CAT_PTT:-0}" != 1 ]; then
    claim_processes cat-backend serial || die "CAT backend handoff failed"
  fi
  rigctld_stop || true
  rig_power "$((centre - 1500))"
  cat_free_or_die
  rc=0
  claim_pending modem
  pactor_run "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.shrike.onair --transmit \
      --serial "$CAT_PORT" --ptt-port "$PTT_PORT" \
      --audio-out "$AUDIO_OUT" --audio-in "$AUDIO_IN" \
      --mycall "$MYCALL" --dial "$((centre - 1500))" \
      --answer "$secs" --outdir "$SESSION" ${capture_modem_args[@]+"${capture_modem_args[@]}"} "${@:4}" || rc=$?
  echo "  captures: $SESSION"
  unkey_and_exit "$rc" "$((centre - 1500))" "shrike onair"
  ;;

vara)    # kestrel drives the keying line itself, the shape vara-mail proved.
         # This verb was the last to key THROUGH the daemon, and on 2026-08-13
         # that bought ~4.7 s of unintended carrier on every attempt: rigctld
         # answered everything until the first key-down, then answered nothing
         # (see rigctld_start). rigctld is left to tune, before there is RF.
  require_vara_line_ptt || exit $?
  gw="${2:?gateway callsign}"; centre="${3:-7103800}"; bw="${4:-2300}"
  positional centre "$centre"; positional bandwidth "$bw"
  require_hardware
  say "VARA $MYCALL -> $gw, centre $centre (dial $((centre - 1500))), BW$bw"
  # THE DAEMON IS UP BEFORE THE GATE, not after it. sense_channel tunes through a
  # live daemon (see `tune`), so it no longer needs the CAT port to itself and the
  # daemon no longer has to be stopped and restarted around it — ~2 s that fell
  # between the channel clearing and key-down on every pounce down this path.
  rigctld_start none
  rig_power "$((centre - 1500))"
  # A bare positional `force` is a loud stop in gate_channel. `--force` and the wait budget go on to kestrel, which
  # senses after its codec is ready, and everything else reaches it unchanged:
  # --timeout, say, which the connect-request cadence is now derived from, so
  # widening the window widens the ladder instead of leaving it spent in the
  # first third  [see kestrel_connect.cr_cadence].
  gate_channel "$((centre - 1500))" vara "$bw" "${@:5}"
  witness_start "$((centre - 1500))" "$gw"
  # --expect-model is not optional with --arm: it refuses to key unless the rig
  # identifies as the one we think we are pointed at. Neither is --ptt-device:
  # on 2026-08-10 this launch omitted it, rigctld took the unkey and never
  # answered, and the transmitter stayed keyed with no modulation until the
  # operator unkeyed it by hand. kestrel refuses --arm without it.
  rc=0
  claim_pending modem
  goodbye_run "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/kestrel_connect.py" \
      --gateway "$gw" --mycall "$MYCALL" --bw "$bw" \
      --tx-device "$AUDIO_OUT" --rx-device "$AUDIO_IN" \
      --rigctld "127.0.0.1:$RIGCTLD_PORT" --freq "$(printf '%d.%03d' "$(((centre - 1500) / 1000))" "$(((centre - 1500) % 1000))")" \
      --arm --expect-model "$RIG_EXPECT_MODEL" --ptt-device "$PTT_PORT" --line-ptt \
      $KEY_FORCE ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} \
      --run-dir "${RECORDING_DESTINATION:-$SESSION}" \
      --gateways "${HFMODEM_DATA_DIR:-$REPO/operator-data}/cache/winlink-vara-gateways.csv" || rc=$?
  unkey_and_exit "$rc" "$((centre - 1500))" kestrel_connect.py
  ;;

ardop)   # besra keys the line itself (see vara-mail), and records by default now.
  gw="${2:?gateway callsign}"; centre="${3:-7103500}"; bw="${4:-500}"
  positional centre "$centre"; positional bandwidth "$bw"
  require_hardware
  say "ARDOP $MYCALL -> $gw, centre $centre (dial $((centre - 1500))), BW$bw"
  rigctld_start none
  rig_power "$((centre - 1500))"
  # `--force` is consumed here, as it is on the pactor path: besra has no such
  # flag, and the decision it overrides is gate_channel's.
  gate_channel "$((centre - 1500))" ardop "$bw" "${@:5}"
  # Nothing else after the bandwidth goes anywhere, so refuse it rather than
  # swallow it -- a flag dropped in silence here is the same trap `vara` set with
  # its bare positional `force`, and it costs attempts before anyone sees why.
  [ ${#KEY_ARGS[@]} -eq 0 ] || die "ardop takes <gw> [centre] [bw] [--force] and \
nothing after -- '${KEY_ARGS[0]}' would go nowhere"
  witness_start "$((centre - 1500))" "$gw"
  claim_pending modem
  # A pounce passes Ctrl-C on as USR2, being the shell that can trap it. Until the
  # client calls there is no link to close.
  trap 'exit 130' USR2
  claim_start "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.besra.host.run_server \
      --radio "$RIG_NAME" --rigctld "127.0.0.1:$RIGCTLD_PORT" \
      --audio-in "$AUDIO_IN" --audio-out "$AUDIO_OUT" \
      --channel "$centre" --bandwidth "$bw" \
      --ptt-device "$PTT_PORT" --line-ptt --run-dir "${RECORDING_DESTINATION:-$SESSION}"
  modem=$CLAIM_PID
  trap 'claim_exit $?' EXIT
  # besra is ready when it answers, and a fixed sleep here was ten seconds of a
  # pounce's gap. `run_server` binds the host port only after the radio link is
  # up -- audio and rig both open -- so the port is a stricter precondition than
  # the sleep as well as a sooner one.
  serving=
  for _ in $(seq 40); do
    if nc -z 127.0.0.1 8515 2>/dev/null; then serving=1; break; fi
    sleep 0.25
  done
  [ -n "$serving" ] || die "besra did not serve on 8515 within 10 s"
  # THE BANDWIDTH GOES TO BOTH ENDS. `ARQBW` from the host governs the next
  # ConReq, so besra started at 200 and called through a client holding its own
  # default went out at 2000: the line above announced BW200 and the session came
  # up `ARQBW now 2000MAX`, four times the occupancy nobody asked for.
  goodbye_client() {
    local CLAIM_PID pactor_qrt_sent=0 pactor_qrt_pending=0 pactor_qrt_ready=1 \
        qrt_end='' qrt_grace=0 qrt_modes
    qrt_modes=$(stty -g 2>/dev/null) || qrt_modes=
    "$@" <&0 &
    CLAIM_PID=$!
    trap 'pactor_qrt_request' USR2
    trap 'qrt_interrupt' INT USR1
    claim_record "$CLAIM_PID" || true
    qrt_wait "$CLAIM_PID"
    trap 'exit 130' INT
    trap '' USR1 USR2
    wait "$CLAIM_PID"
  }
  rc=0; goodbye_client "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/ardop_call.py" "$gw" 90 --bandwidth "$bw" || rc=$?
  claim_processes end "$modem" || exit 1
  claim_wait || true
  trap 'claim_exit $?' EXIT
  sleep 2
  unkey_and_exit "$rc" "$((centre - 1500))" ardop_call.py
  ;;

ardop-mail)  # A whole Winlink exchange over one held ARDOP link: run_server owns
             # the radio AND the B2F session, no host client. PTT does NOT go
             # through the daemon here, for the reason spelled out under vara-mail:
             # besra drives $PTT_PORT itself and rigctld is left to tune, before
             # there is any RF about. `hfmodem mail --protocol ardop` prints this
             # line with the mail flags filled in.
  gw="${2:?gateway callsign}"; centre="${3:?channel centre Hz}"; bw="${4:-500}"
  positional centre "$centre"; positional bandwidth "$bw"
  require_hardware
  say "ARDOP mail $MYCALL <-> $gw, centre $centre (dial $((centre - 1500))), BW$bw"
  rigctld_start none
  rig_power "$((centre - 1500))"
  # `--force` is consumed here; besra has no such flag. Everything else reaches
  # it unchanged -- --mail-fetch, --mail-timeout and the rest.
  gate_channel "$((centre - 1500))" ardop "$bw" "${@:5}"
  witness_start "$((centre - 1500))" "$gw"
  rc=0
  claim_pending modem
  goodbye_run "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.besra.host.run_server \
      --radio "$RIG_NAME" --rigctld "127.0.0.1:$RIGCTLD_PORT" \
      --audio-in "$AUDIO_IN" --audio-out "$AUDIO_OUT" \
      --channel "$centre" --bandwidth "$bw" \
      --ptt-device "$PTT_PORT" --line-ptt --run-dir "${RECORDING_DESTINATION:-$SESSION}" \
      --mycall "$MYCALL" --call "$gw" --transmit ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} || rc=$?
  unkey_and_exit "$rc" "$((centre - 1500))" "besra run_server"
  ;;

rpr-mail|mercury-mail|data2g-mail|aether-mail|ion-mail)
  gw="${2:?gateway callsign}"; centre="${3:?channel centre Hz}"
  positional centre "$centre"
  station_mode="${1%-mail}"; bw=500; rest=4
  if [ "$1" != rpr-mail ]; then
    [ $# -lt 4 ] || bw="${4:-$bw}"
    positional bandwidth "$bw"
    rest=5
  fi
  case "$station_mode" in rpr) title=RPR ;; mercury) title=Mercury ;; data2g) title=Data2G ;; aether) title='Aether HF' ;; ion) title='Ion HF' ;; esac
  require_hardware
  say "$title mail $MYCALL <-> $gw, centre $centre (dial $((centre - 1500))), BW$bw"
  rigctld_start none
  rig_power "$((centre - 1500))"
  gate_channel "$((centre - 1500))" "$station_mode" "$bw" "${@:$rest}"
  mkdir -p "$SESSION"
  SESSION="$(mktemp -d "$SESSION/$station_mode-XXXXXX")"
  witness_start "$((centre - 1500))" "$gw"
  mail_args=()
  bound_args=()
  while [ ${#KEY_ARGS[@]} -gt 0 ]; do
    mail_word_count "${KEY_ARGS[@]}"
    if [ "$MAIL_VALUE" = 1 ]; then
      mail_args+=("${KEY_ARGS[@]:0:$MAIL_WORD_COUNT}"); KEY_ARGS=("${KEY_ARGS[@]:$MAIL_WORD_COUNT}")
      continue
    fi
    case "${KEY_ARGS[0]}" in
      --mycall|--idcall) KEY_ARGS=("${KEY_ARGS[@]:2}") ;;
      --mycall=*|--idcall=*) KEY_ARGS=("${KEY_ARGS[@]:1}") ;;
      --cwid-optional) bound_args+=("${KEY_ARGS[0]}"); mail_args+=("${KEY_ARGS[0]}"); KEY_ARGS=("${KEY_ARGS[@]:1}") ;;
      --mail-fetch|--mail-radiopost) mail_args+=("${KEY_ARGS[0]}"); KEY_ARGS=("${KEY_ARGS[@]:1}") ;;
      *) die "unknown $1 flag ${KEY_ARGS[0]}" ;;
    esac
  done
  "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/rpr_mail.py" prepare \
    "${HFMODEM_STATION:-$REPO/station.toml}" "$centre" "$SESSION" --rigctld-port "$RIGCTLD_PORT" --mode "$station_mode" ${mail_args[@]+"${mail_args[@]}"}
  echo "  captures: $SESSION (station.toml, capture-*/, mail/)"
  mail_stop_bound=$("${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/rpr_mail.py" stop-bound \
    "$SESSION/station.toml" ${bound_args[@]+"${bound_args[@]}"})
  # A stop goes to the station once, as SIGUSR1: a terminal gives it the Ctrl-C as
  # well, and the generic cleanup's SIGTERM would read as a second signal and panic
  # before the closing ID. Any later signal here is a real second one.
  # The wait runs outside the trap, because bash defers a signal's trap while
  # that trap is still running.
  mail_stop_rc=0; mail_stopping=0; mail_again=0; mail_asked=0; mail_deadline=
  station_mail_stop() {
    if [ "$mail_stopping" = 1 ]; then
      [ -z "$mail_deadline" ] || [ "$mail_deadline" -le $((SECONDS + QRT_ANSWER_S)) ] || \
        mail_deadline=$((SECONDS + QRT_ANSWER_S))
      mail_again=1
      [ "$mail_asked" = 0 ] || kill -INT "$CLAIM_PID" 2>/dev/null || true
    else
      mail_stop_rc=$1
      mail_stopping=1
    fi
  }
  trap 'station_mail_stop 130' INT USR1
  # A copy of that Ctrl-C, from the console or a pounce.
  trap '[ "$mail_stopping" = 1 ] || station_mail_stop 130' USR2
  trap 'station_mail_stop 143' TERM
  trap 'station_mail_stop 129' HUP
  rc=0
  claim_pending modem
  if claim_start "${HFMODEM_PYTHON:-$VENV/python}" -u "$REPO/tools/rpr_mail.py" run \
      "$SESSION/station.toml" "$gw" --bandwidth "$bw" ${mail_args[@]+"${mail_args[@]}"}; then
    while [ "$mail_stopping" = 0 ]; do
      rc=0; wait "$CLAIM_PID" || rc=$?
      kill -0 "$CLAIM_PID" 2>/dev/null || break
    done
    if [ "$mail_stopping" = 1 ]; then
      mail_deadline=$((SECONDS + mail_stop_bound))
      # Its own Ctrl-C first: behind this one it would count as a second.
      sleep 0.5 || true
      kill -USR1 "$CLAIM_PID" 2>/dev/null || true
      mail_asked=1
      if [ "$mail_again" = 1 ]; then
        sleep 0.1 || true
        kill -INT "$CLAIM_PID" 2>/dev/null || true
      fi
      while kill -0 "$CLAIM_PID" 2>/dev/null; do
        if [ "$SECONDS" -ge "$mail_deadline" ]; then
          echo '  the station does not answer; ending it'
          kill -KILL "$CLAIM_PID" 2>/dev/null || true
          break
        fi
        sleep 0.1 || true  # a terminal's Ctrl-C ends the sleep too
      done
      exit "$mail_stop_rc"
    fi
    wait "$CLAIM_RELAY" || rc=1
  else
    rc=$?
  fi
  [ "$mail_stopping" = 0 ] || exit "$mail_stop_rc"
  trap 'exit 130' INT
  trap '' USR1 USR2
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  lane="$("${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/rpr_mail.py" receive-lane "$SESSION")" || lane=
  if [ -n "$lane" ]; then
    WITNESS_ROOT="${lane%%|*}"
    WITNESS_STREAM="${lane#*|}"
  fi
  unkey_and_exit "$rc" "$((centre - 1500))" "$title mail"
  ;;

vara-mail)   # The same exchange over a held VARA link. PTT does NOT go through the
             # daemon here: the key on this station is RTS on $PTT_PORT, and kestrel
             # drives that line itself, so a transmit path that has to work while the
             # antenna is radiating does not depend on a socket that RF can wedge.
             # rigctld is left to tune, which it does before there is any RF about —
             # hence ptt_type=None, so nothing else opens the line we are holding.
             # `hfmodem mail --protocol vara` prints this line.
  require_vara_line_ptt || exit $?
  gw="${2:?gateway callsign}"; centre="${3:?channel centre Hz}"
  positional centre "$centre"
  # THE BANDWIDTH IS OPTIONAL AND STANDS WHERE IT DOES ON `vara`, so every line
  # already pasted -- `vara-mail GW CENTRE --mail-fetch` -- still reads its flags
  # as flags. A bare word here is only ever a bandwidth, and one kestrel does not
  # call is refused rather than carried into the gate as a band nobody named.
  bw=2300; rest=4
  case "${4:-}" in
    ''|-*)         ;;
    500|2300|2750) bw="$4"; rest=5 ;;
    *) die "BW '$4' is not one this station calls -- 500, 2300 or 2750" ;;
  esac
  require_hardware
  say "VARA mail $MYCALL <-> $gw, centre $centre (dial $((centre - 1500))), BW$bw"
  rigctld_start none
  rig_power "$((centre - 1500))"
  gate_channel "$((centre - 1500))" vara "$bw" "${@:$rest}"
  witness_start "$((centre - 1500))" "$gw"
  rc=0
  claim_pending modem
  goodbye_run "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/kestrel_connect.py" \
      --gateway "$gw" --mycall "$MYCALL" --bw "$bw" \
      --tx-device "$AUDIO_OUT" --rx-device "$AUDIO_IN" \
      --rigctld "127.0.0.1:$RIGCTLD_PORT" --freq "$(printf '%d.%03d' "$(((centre - 1500) / 1000))" "$(((centre - 1500) % 1000))")" \
      --arm --expect-model "$RIG_EXPECT_MODEL" --ptt-device "$PTT_PORT" --line-ptt \
      $KEY_FORCE ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} \
      --run-dir "${RECORDING_DESTINATION:-$SESSION}" \
      --gateways "${HFMODEM_DATA_DIR:-$REPO/operator-data}/cache/winlink-vara-gateways.csv" || rc=$?
  unkey_and_exit "$rc" "$((centre - 1500))" kestrel_connect.py
  ;;

sabir)   # One-way beacon or prepared DATAGRAM proof; no peer reply is expected.
         # Independent reception is verified from a remote recording. This
         # launcher does not establish an ARQ session (see sabir/ONAIR.md).
  centre="${2:?authorized clear channel centre Hz required}"
  require_hardware
  say "sabir one-way transmission on centre $centre (dial $((centre - 1500))) — no reply expected"
  rigctld_start none
  rig_power "$((centre - 1500))"
  # `--force` goes on rather than being consumed here: sabir senses the channel
  # itself in the last moment before key-down, the way kestrel does.
  #
  # The emission profile is sabir's too, and this launcher does not choose it.
  # sabir takes `--regulatory`/`--licence` when given, else [station] regulatory
  # and licence from the station file; with none set it warns and transmits
  # with no emission limits applied. Everything after the centre reaches sabir
  # unchanged:
  #
  #   ./tools/onair.sh sabir 14100000 --regulatory part97 --licence general
  #
  # On a band that carries its own power limit -- 30 m, 60 m -- `--power <watts
  # PEP>` goes the same way; sabir's gate demands it there rather than let an
  # unknown amount into a capped band. If sabir refuses for want of a
  # declaration, that refusal is its own and says what it wants.
  gate_channel "$((centre - 1500))" sabir "" "${@:3}"
  witness_start "$((centre - 1500))"
  out="$SESSION"
  mkdir -p "$out"
  # --grid is the station's own and only the wspr beacon carries it; without one
  # the beacon_grid fallback sends the presence beacon instead of refusing.
  # --wav keeps exactly what went out beside the run: the far end's decode
  # arrives days later, and a one-way test is that recording against this file.
  beacon_grid ${KEY_ARGS[@]+"${KEY_ARGS[@]}"}
  rc=0
  claim_pending modem
  claim_run "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.sabir.onair --transmit \
      --radio "$RIG_NAME" --rigctld "127.0.0.1:$RIGCTLD_PORT" \
      --ptt-device "$PTT_PORT" --line-ptt \
      --channel "$centre" \
      --audio-in "$AUDIO_IN" --audio-out "$AUDIO_OUT" \
      --mycall "$MYCALL" ${GRID_ARGS[@]+"${GRID_ARGS[@]}"} \
      --run-dir "${RECORDING_DESTINATION:-$out}" \
      $KEY_FORCE ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} ${GRID_FALLBACK[@]+"${GRID_FALLBACK[@]}"} || rc=$?
  # No tool named: sabir spends exit 2 on every refusal ahead of the key,
  # including "something else is already transmitting", and that is the one
  # answer that must reach prove_unkeyed rather than die in front of it.
  echo "  captures: $out"
  # A beacon that never went out is not a quiet band, and this status is the only
  # place that difference survives into whatever ran the launcher.
  unkey_and_exit "$rc" "$((centre - 1500))"
  ;;

vara-chat)   # The attended VARA chat session: the calling frequency in Hz, then the terminal's
             # own arguments. Nothing keys until the operator answers, calls or calls CQ,
             # or a station calls us and auto-answer is on.
  dial="${2:?the calling frequency in Hz}"
  chat_args=("${@:3}")
  [ -z "${RECORDING_DESTINATION:-}" ] || chat_args+=(--session "$RECORDING_DESTINATION")
  require_hardware
  rigctld_start none
  positional dial "$dial"
  tune "$dial"
  rig_power "$dial"
  vara_chat_readout() { rig_power "$dial"; prove_unkeyed || true; }
  CLAIM_AFTER_DOWN=vara_chat_readout
  rc=0
  claim_pending modem
  claim_run "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/kestrel_host.py" --chat \
      --mycall "$MYCALL" --expect-model "$RIG_EXPECT_MODEL" \
      --rigctld "127.0.0.1:$RIGCTLD_PORT" \
      --ptt-device "$PTT_PORT" --tx-device "$AUDIO_OUT" --rx-device "$AUDIO_IN" \
      "${chat_args[@]}" || rc=$?
  CLAIM_AFTER_DOWN=
  unkey_and_exit "$rc" "$dial" "kestrel_host.py --chat"
  ;;

pactor-chat) # The same attended chat with PACTOR chat stations, its modem shrike's PACTOR
             # stack in-process behind a private PTC. Nothing keys until the operator
             # answers, calls or calls CQ, or a station calls us and auto-answer is on.
  dial="${2:?the calling frequency in Hz}"
  chat_args=("${@:3}")
  [ -z "${RECORDING_DESTINATION:-}" ] || chat_args+=(--session "$RECORDING_DESTINATION")
  require_hardware
  rigctld_start none
  positional dial "$dial"
  tune "$dial"
  rig_power "$dial"
  pactor_chat_readout() { rig_power "$dial"; prove_unkeyed || true; }
  CLAIM_AFTER_DOWN=pactor_chat_readout
  rc=0
  claim_pending modem
  claim_run "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/chat_terminal.py" --pactor \
      --mycall "$MYCALL" --expect-model "$RIG_EXPECT_MODEL" \
      --rigctld "127.0.0.1:$RIGCTLD_PORT" \
      --ptt-device "$PTT_PORT" --tx-device "$AUDIO_OUT" --rx-device "$AUDIO_IN" \
      "${chat_args[@]}" || rc=$?
  CLAIM_AFTER_DOWN=
  unkey_and_exit "$rc" "$dial" "chat_terminal.py --pactor"
  ;;

chat)        # VARA chat and PACTOR chat in one attended session, both in-process on one
             # station that owns CAT and the keying line; the starting channel's dial.
             # Nothing keys until the operator acts, a station calls, or a hop beacons.
  dial="${2:?the calling frequency in Hz}"
  chat_args=("${@:3}")
  [ -z "${RECORDING_DESTINATION:-}" ] || chat_args+=(--session "$RECORDING_DESTINATION")
  require_hardware
  rigctld_start none
  positional dial "$dial"
  tune "$dial"
  rig_power "$dial"
  any_chat_readout() { rig_power "$dial"; prove_unkeyed || true; }
  CLAIM_AFTER_DOWN=any_chat_readout
  rc=0
  claim_pending modem
  claim_run "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/chat_terminal.py" --all-protocols \
      --mycall "$MYCALL" --expect-model "$RIG_EXPECT_MODEL" \
      --rigctld "127.0.0.1:$RIGCTLD_PORT" \
      --ptt-device "$PTT_PORT" --tx-device "$AUDIO_OUT" --rx-device "$AUDIO_IN" \
      "${chat_args[@]}" || rc=$?
  CLAIM_AFTER_DOWN=
  unkey_and_exit "$rc" "$dial" "chat_terminal.py --all-protocols"
  ;;

vara-txcal)  # Stepped VARA drives with the meters read while keyed, on the dial the rig
             # sits on (`-`) or the one named. The console runs it only with --execute.
  dial="${2:?a dial in Hz, or - to leave the rig where it is}"
  require_hardware
  rigctld_start none
  if [ "$dial" = - ]; then
    dial="$(printf '+\\get_freq\nq\n' | nc -w 5 127.0.0.1 "$RIGCTLD_PORT" 2>/dev/null \
            | sed -n 's/^Frequency: //p' | head -1)"
  fi
  positional dial "$dial"
  tune "$dial"
  rig_power "$dial"
  vara_txcal_readout() { rig_power "$dial"; prove_unkeyed || true; }
  CLAIM_AFTER_DOWN=vara_txcal_readout
  rc=0
  mkdir -p "$SESSION"
  claim_pending modem
  # A --session among the console's own arguments comes later and wins.
  claim_run "${HFMODEM_PYTHON:-$VENV/python}" "$REPO/tools/vara_txcal.py" \
      --mycall "$MYCALL" --expect-model "$RIG_EXPECT_MODEL" \
      --rigctld "127.0.0.1:$RIGCTLD_PORT" \
      --ptt-device "$PTT_PORT" --tx-device "$AUDIO_OUT" --rx-device "$AUDIO_IN" \
      --session "$SESSION" "${@:3}" || rc=$?
  CLAIM_AFTER_DOWN=
  unkey_and_exit "$rc" "$dial" "vara_txcal.py"
  ;;

rtty)    # Keyboard-to-keyboard RTTY, and the operator keys every over by hand. No
         # gate_channel: they listen before they key, and a sense per over would
         # delay every turnover. The rig goes to its data USB mode on either
         # path, where the terminal's mark (audio 2295 Hz) is the high tone on
         # RF, at dial + 2295. `-` for the dial keeps the dial and reads it back.
  dial="${2:?a dial in Hz, or - to leave the rig where it is}"
  require_hardware
  say "RTTY terminal as $MYCALL -- nothing transmits until you key"
  rigctld_start none
  printf '+\\set_mode %s %s\nq\n' "$RIG_MODE" "$(mode_passband 3000)" | nc -w 5 127.0.0.1 "$RIGCTLD_PORT" >/dev/null || true
  mode="$(printf '+\\get_mode\nq\n' | nc -w 5 127.0.0.1 "$RIGCTLD_PORT" 2>/dev/null \
          | sed -n 's/^Mode: //p' | head -1)"
  # The terminal owns the screen and this stderr goes only to arm.log, so the
  # warning also rides into the session, which holds it on its status line.
  warn=()
  if [ "$mode" != "$RIG_MODE" ]; then
    printf '\n!! the rig reads mode %s, not %s: mark RF and the log assume %s\n' \
      "${mode:-unread}" "$RIG_MODE" "$RIG_MODE" >&2
    warn=(--warn "rig mode ${mode:-unread}, not $RIG_MODE")
  fi
  if [ "$dial" = - ]; then
    dial="$(printf '+\\get_freq\nq\n' | nc -w 5 127.0.0.1 "$RIGCTLD_PORT" 2>/dev/null \
            | sed -n 's/^Frequency: //p' | head -1)"
    case "$dial" in
      ''|*[!0-9]*) die "DIAL UNREAD -- the rig reported no frequency. Name the dial." ;;
    esac
    printf '  dial %s, as the rig sits\n' "$dial"
  else
    positional dial "$dial"
    tune "$dial"
  fi
  rig_power "$dial"
  # In the background and waited for, so a signal to this shell runs its trap at
  # once rather than after the terminal exits: TERM or HUP halts the terminal (its
  # TERM unkeys), and the verdict still runs once it has gone, after `down` has
  # read the line low. INT forwards the operator's stop to the terminal too,
  # including a signal to this shell only.
  rtty_readout() { rig_power "$dial"; prove_unkeyed || true; }
  CLAIM_AFTER_DOWN=rtty_readout
  rc=0
  claim_pending modem
  claim_run "${HFMODEM_PYTHON:-$VENV/python}" -m hfmodem.lanner.qso --dial "$dial" --rig "$RIG_NAME" \
      --ptt-device "$PTT_PORT" --audio-in "$AUDIO_IN" --audio-out "$AUDIO_OUT" \
      --mycall "$MYCALL" --launcher "$$" ${warn[@]+"${warn[@]}"} "${@:3}" || rc=$?
  CLAIM_AFTER_DOWN=
  unkey_and_exit "$rc" "$dial" "lanner qso"
  ;;

pounce)  # ./tools/onair.sh pounce <verb> <gw> <centre> [more…]
         # Run the verb with a bounded wait for occupancy to clear. VARA waits
         # inside its initialized caller; other verbs wait in the shell gate.
         # --force records one measurement and waives occupancy, not a deaf
         # receiver. An expired wait spends 3 and is terminal. Only an immediate
         # occupancy refusal spends CHANNEL_BUSY and can retry here; protocol,
         # rig, and receiver failures do not invite another attempt.
  case "${2:-}" in vara|vara-mail) require_vara_line_ptt || exit $? ;; esac
  verb="${2:?vara-mail|ardop-mail|pactor}"; gw="${3:?gateway callsign}"
  centre="${4:?channel centre Hz}"
  # Claimed out here rather than left to the verb: two pounces on one channel
  # would otherwise both wait it out and both go when it cleared, which is the
  # collision this file exists to prevent arriving on a timer. The verb below
  # inherits this one.
  claim_rig pounce || exit $?
  run=claim_run
  case "$verb" in
    vara|vara-mail|ardop|ardop-mail|rpr-mail|mercury-mail|data2g-mail|aether-mail|ion-mail)
      run=goodbye_run
      # One daemon serves every attempt and the CAT readback after the last.
      cat_settings=$(claim_processes settings) || die "CAT settings failed"
      if [ "${cat_settings%%$'\n'*}" = rigctld ]; then
        require_hardware
        rigctld_start none
        export ONAIR_CAT_DELEGATED=1
      fi ;;
  esac
  say "waiting for $((centre / 1000)).$((centre % 1000 / 100)) kHz to clear, then $verb -> $gw"
  CLAIM_ACK_S=$(pounce_acknowledge "${POUNCE_WAIT:-900}") || exit $?
  for attempt in 1 2 3 4 5; do
    rc=0
    destination_args=()
    [ -z "${RECORDING_DESTINATION:-}" ] || destination_args=(--run-dir "$RECORDING_DESTINATION")
    parent_capture_args=()
    if [ "${CAPTURE_KIND:-}" = launch-group ]; then
      parent_capture_args=(--capture-parent-id "$CAPTURE_ID" --capture-parent-kind launch-group)
      if [ -n "${RECORDING_DESTINATION:-}" ]; then
        destination_args=(--run-dir "$RECORDING_DESTINATION/$CAPTURE_ID-attempt-$attempt")
      fi
    fi
    echo 'Ctrl-C: stop at once; nothing is keyed until the call begins'
    POUNCE_WAIT="${POUNCE_WAIT:-900}" "$run" "$0" ${WITNESS:+--witness} "${@:2}" \
      ${destination_args[@]+"${destination_args[@]}"} \
      ${parent_capture_args[@]+"${parent_capture_args[@]}"} || rc=$?
    [ "$rc" -eq 3 ] && die "channel never cleared"
    [ "$rc" -eq "$CHANNEL_BUSY" ] || exit "$rc"
    echo "  the channel was taken again before we keyed — back to waiting"
  done
  die "gave up after five attempts"
  ;;


# The header, however long it grows. This was `sed -n '2,36p'`, and adding a
# paragraph to the usage above silently cut the last one off the bottom of it.
*) awk 'NR > 1 && !/^#/ {exit} NR > 1' "${BASH_SOURCE[0]}" ;;
esac

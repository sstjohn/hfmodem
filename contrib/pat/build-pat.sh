#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
# Build Pat with ptc-go fixes for CRC-hostmode frame splitting and macOS PTYs.
# Stock reads can lose coalesced data polls; stock macOS serial ioctls reject
# PTYs. The hfmodem_pat_patched build tag identifies this build in Go metadata.
#
# usage: sh build-pat.sh <pat-version-or-tag> [output]   (default output ./pat)
# needs: go, git, network access for the clones, and a Go module cache. Fetches
# Pat and ptc-go v2.2.4 into a temp directory, applies
# ptc-go-{crc-frames,darwin-pty,disconnect-drain,serial}.patch (next to this script),
# and builds with a go.mod replace. Dependencies stay in Pat's module graph.
# Refuses any Pat version that does not pin ptc-go v2.2.4.
set -eu

[ $# -ge 1 ] || { echo "usage: $0 <pat-version-or-tag> [output]" >&2; exit 2; }
ref=$1
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd "$(dirname "${2:-pat}")" && pwd)/$(basename "${2:-pat}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 130' INT TERM

git -c advice.detachedHead=false clone -q --depth 1 --branch "$ref" https://github.com/la5nta/pat "$tmp/pat"
pin=$(awk '{ for (i = 1; i < NF; i++) if ($i == "github.com/harenber/ptc-go/v2") print $(i + 1) }' "$tmp/pat/go.mod")
[ "$pin" = v2.2.4 ] || { echo "Pat $ref pins ptc-go '${pin:-none}', not v2.2.4; the patch does not apply" >&2; exit 1; }

git -c advice.detachedHead=false clone -q --depth 1 --branch v2.2.4 https://github.com/harenber/ptc-go "$tmp/ptc-go"
git -C "$tmp/ptc-go" apply "$here/ptc-go-crc-frames.patch"
git -C "$tmp/ptc-go" apply "$here/ptc-go-darwin-pty.patch"
git -C "$tmp/ptc-go" apply "$here/ptc-go-disconnect-drain.patch"
git -C "$tmp/ptc-go" apply "$here/ptc-go-serial.patch"
(cd "$tmp/pat" && go mod edit -replace "github.com/harenber/ptc-go/v2=$tmp/ptc-go" && go build -tags hfmodem_pat_patched -o "$out" .)
echo "built $out (Pat $ref, patched ptc-go v2.2.4)"

<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# ARDOP host and gateway integration

ARDOP gained host-client and gateway integration during 2016–2017. The public
[beta-integration announcement](https://winlink.org/content/ardop_and_vara_now_beta_testing_winlink_software)
records that period. This page describes the integration requirements relevant
to hfmodem; it does not define the waveform or wire format.

## Modem and host interface

A client needs a modem it can open, configure, connect, disconnect and exchange
bytes with. hfmodem's ARDOP host interface provides those operations. Integration
tests exercise the command and data streams separately from the radio waveform.

A portable implementation lets a client or gateway use the same interface on
multiple operating systems. Packaging must supply the executable, its runtime
dependencies and a reproducible configuration.

## Gateway operation

A gateway needs an ARDOP listener and a way to coordinate it with its other
protocols. The operator selects scan channels and listening schedules. During a
connection, the gateway keeps that session's modem and message-routing state
together until the session ends.

## Requirements for another mode

A proposed mode needs a versioned format description, a working host interface,
a portable modem and a tested gateway integration path. Capture-backed results
should state throughput, failure cases and the equipment and channels measured.
Maintainer coverage and reproducible tests allow later changes to be assessed
against the same results.

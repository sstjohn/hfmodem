<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Classic bulletin board (BBS)

Radio callers can read messages and play text games on the station's
bulletin board. On macOS and Linux you can
[share one board between radios](#two-radios-one-station)
and [admit SSH callers](#admit-ssh-callers). Windows runs the single-console
board without Zork or LORD.

The radio entrance accepts callers in every connected mode: VARA, PACTOR, ARDOP,
Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73, JS8, Robust Packet, HF packet, SITOR-A and Sabir.

On a calling channel, type `BBS` to arrange a move before entering. A chat
client exchanges the counted records and QSY tags. A plain modem terminal gets
a frequency in kHz USB dial and a request to type `OK` (`YES`, `QSY` or `GO`
also work, including in a short line). After the countdown message is delivered,
both stations wait ten seconds, retune and keep the ARQ link. Send any text on
the new dial to confirm arrival, as the invitation asks; the BBS menu then opens. No acceptance within
60 seconds leaves both stations on the calling dial. Failed arrival returns
our station to the calling dial and sends a plain explanation.

On a clear non-calling dial selected with `/channel`, a saved channel, `--dial`
or `/band N`, callers enter directly with `BBS`, then `PLAY zork` when that
game is installed. Automatic answering works there on every protocol.
Beacons that carry services advertise the configured BBS. The channel table
determines whether the dial is a calling channel, regardless of the link mode.

To answer callers with the board, park the multimode console on a clear dial with
`--bbs-answer`:

```sh
hfmodem console chat --band 20 --dial 14110000 --bbs-answer
```

Add `--modes vara,ardop,pactor` to answer in those modes alone; see
[Multimode chat](CONSOLE.md#multimode-chat). Callers in every mode reach the same board, with its messages, games
and players. Chat programs on VARA, PACTOR and ARDOP can also list and download the
station's files with a checksum; see [Chat BBS files](VCHAT-BBS.md). A caller at a plain terminal gets a prompt, or simply types: the
menu opens and the line is their first command. A chat client opens chat, and
its user types `BBS`; `CHAT` leaves the board again. After three entries in
a row that it does not recognise, the board says goodbye and ends the contact. The
second is answered with a warning. A command that the board refuses does not count. To open the menu for
everyone at once, give the board an SSID, `1 = "bbs"` under
[`[listener.services]`](CONFIG.md). Typing at the console takes the link back
for ordinary chat. `/bbs answer off` leaves
entry to the caller's `BBS`, and `/bbs answer on` resumes. On a calling channel
callers still type `BBS` and move off first.

A Robust Packet caller gets the board as plain lines ending in CR, with no tags or
control codes and pages of at most 240 bytes. `B` or `BYE` ends the contact from the
menus and from the greeting. While they write a message or play a game, those words
go to the message or the game.

A SITOR-A caller gets lines of 69 characters, games included. Telex has no
underscore and shows a hyphen for it, so `AREA local-news` also opens an area
named `local_news`. Don't name two areas that differ only in that.

The board can also go and find its callers. `--advertise "40 20 every 30"`, or
`/advertise` at the console, sends the station on advertising trips from its home
dial (`--dial`, or `/home HZ`) to the calling frequencies of those bands. At each
stop it beacons and broadcasts where the board is in every mode, listens, and
returns home. A caller who answers on a calling frequency is invited to the home
dial and enters the board there. See
[Advertising trips](CONSOLE.md#advertising-trips).

To enable an existing board configuration, add this to `station.toml`:

```toml
[bbs]
config = "bbs.toml"
```

The path is relative to `station.toml`. An omitted or empty setting leaves the
interactive service disabled unless an explicit BBS config is supplied.
The setting selects the board configuration; it does not install games.
`hfmodem bbs local --config bbs.toml` opens the board in a terminal without a
radio, `hfmodem bbs doors` installs games and `hfmodem bbs messages` manages
messages.

## Run the board unattended at 500 Hz

Use `--answer-bw 500` to keep every incoming link at a nominal 500 Hz or
less, including upgrades. On 20 m, use a clear USB dial such as 14.099700 MHz.

```sh
hfmodem console chat --band 20 --dial 14099700 --bbs-answer --answer-bw 500
```

Allow room for the whole signal. VARA at 500 Hz measures about 790 Hz wide
at −26 dB. For the US band checks, set `control = "automatic"` and
`regulatory = "part97"` under `[station]` in `station.toml`.

## Board mail

Run `hfmodem mail` at the station to read [operator mail](MAIL.md).
Callers type `MAIL` at the board menu over radio, SSH or a local terminal.

1. Type `LIST` to see five messages at a time. Use `NEXT` for more.
   Type `READ 3` or `REPLY 3` with the number beside a message. The
   board lists attached files and displays the text.
2. Type `SEND` and choose `1` Winlink, `2` RadioPost, `3` CHAT,
   `4` e-mail or `5` this board. For RadioPost, choose or enter the
   office first. For e-mail, enter the name and domain on separate
   lines. No choice needs an `@`. You can also type `SEND wl:K1ABC`
   or `SEND bbs:K1ABC`. Use `SYSOP` followed by a subject to write
   to the operator.
3. Enter the subject if asked. Write up to 2048 bytes of text.
   Use `.blank` for a blank line, `.preview` to check the draft and
   `.cancel` to discard it. Finish with `/EX` or `.send`. Check the
   mailbox, route and anything the other network will leave out.
   Answer `Y` to file or `N` to discard.
4. Type `STATUS` to check your submissions. Use `KILL 3` to withdraw
   a waiting copy. Type `Q` to return to the menu.

Local mail waits here for pickup. A caller signed in with a RadioPost
code writes from that mailbox. For other networks, see
[carrying mail and returning replies](MAIL.md#carry-mail-between-networks).

### Sign in

A callsign alone lets you collect Winlink and CHAT mail for that call
and board mail left without sign-in. Anyone claiming that callsign can
read those messages. Operator mail stays private. Radio traffic is public.

[Issue or revoke a mailbox code](MAIL.md#use-the-board) at the station.
Set the caller's authenticator to six-digit HOTP with counter zero.
Type `MAIL CODE` followed by the next code. A personal SSH key signs
you in automatically. Sign-in opens all local mailboxes for that call
and shows submissions from earlier visits. A station key admits a radio
entrance. Its callers still need their own codes. Three wrong codes end
the call. Ten failures in a day suspend code sign-in for an hour.

### Read operator mail

Run `hfmodem bbs messages --config bbs.toml list` offline to see board mail
with an `M` before each number. Keep that letter for `read` and `reply`.
Public areas keep their own numbers.

## Two radios, one station

On macOS or Linux, run one hfmodem per radio and one board for both.
Start and stop either console as needed. The other callers stay on the board.

1. Stop the console that owns the board. Keep its BBS file, games and
   `state_root`. In that file (`board.toml` here), add a socket under
   `[bbs]`. Use a directory that only the board owner can write.

   ```toml
   [bbs]
   title = "County BBS"
   state_root = "/var/lib/hfboard"
   socket = "/var/lib/hfboard-link/board.sock"
   ```

2. Run as the station account (`operator` here). For a new board, prepare
   the directories first.

   ```sh
   sudo mkdir -p /var/lib/hfboard /var/lib/hfboard-link
   sudo chown operator /var/lib/hfboard /var/lib/hfboard-link
   chmod 700 /var/lib/hfboard /var/lib/hfboard-link
   hfmodem bbs serve --config board.toml
   ```

3. Give each radio its own station file, data directory, CAT and PTT
   connections and audio devices. Use distinct device names. For two
   directly connected radios, set these ports in the station files.

   | Service | 40 m | 20 m |
   | --- | ---: | ---: |
   | Web console (`[station] port`) | 8737 | 8738 |
   | rigctld (`[rig] port`) | 4532 | 4533 |
   | VARA host, if enabled (`cmd_port`, `data_port`) | 8300, 8301 | 8310, 8311 |

   Give every enabled modem host separate ports and PTY paths. Allow
   two adjacent ports for each WMHI service. For a rigctld relay give
   each local proxy its own `RIGCTLD_PORT` as well. Monitor ports and
   private ARDOP port pairs are automatic.

   Put `config = "bbs.toml"` under `[bbs]` in each station file. Beside each
   one, write a short `bbs.toml`. Give the second radio a different
   `entrance`, such as `20m`.

   ```toml
   [bbs]
   socket = "/var/lib/hfboard-link/board.sock"
   entrance = "40m"
   ```

4. Start each console as the board owner in its own terminal. Use
   absolute paths. Keep the same exports for that radio's web console,
   monitor and shutdown commands. Choose clear dials for your bands.

   ```sh
   # First terminal
   export HFMODEM_MULTI_RADIO=1
   export HFMODEM_STATION="$HOME/40m/station.toml" HFMODEM_DATA_DIR="$HOME/40m/data"
   hfmodem console chat --band 40 --dial 7091000 --bbs-answer

   # Second terminal
   export HFMODEM_MULTI_RADIO=1
   export HFMODEM_STATION="$HOME/20m/station.toml" HFMODEM_DATA_DIR="$HOME/20m/data"
   hfmodem console chat --band 20 --dial 14110000 --bbs-answer
   ```

   A single-radio session holds the whole station by default. Stop it
   before switching. In multi-radio mode the second console refuses
   a station file, data directory, device name or port already in use.

5. Visit with `hfmodem bbs local --config board.toml --peer W1ABC`.
   Type `G` at the menu to leave. Stop the board with Ctrl-C. This ends
   board visits and leaves the radio links in chat. After a restart the
   consoles reconnect and radio callers can type `BBS` again.

[Board mail](#board-mail) uses the data directory of the board service.

A [second computer](#bring-a-radio-from-another-computer) needs its own
hfmodem, station file, data directory, devices and approved SSH station
key. One radio per computer needs no multi-radio setting. The remote
caller can use `MAIL` through the board.

Sharing is off by default. Without `socket`, `serve` listens on
`board.sock` in `state_root`. A console or local terminal using that board
finds the socket or opens the board itself if the socket is absent.
An explicit socket keeps the console looking for the service even during
a restart. The radio name defaults to the board `id` (`bbs`). Use 1 to 64
letters, digits, dots, hyphens or underscores, starting with a letter or
digit. The names `SSH` and `local` are reserved.

The board supplies the title, available games, player records, messages
and text bulletins. Native chat file transfers and `/bbs reload` require
the single-console board. Stop the shared board before using
`hfmodem bbs messages` or changing games or policy.

## Talk together

At the shared board menu, type `ROOM`. You see who's there, where each
caller came in and up to three recent lines. Type a line to speak or
`LEAVE` to return to Main. `CHAT` on a chat link still returns to the
one-to-one contact.

In the board's `[bbs]` table, list the entrances whose lines may go
out by radio. For two radios and the operator, use

```toml
room_to_radio = ["40m", "20m", "local"]
```

The list starts empty. Add `"SSH"` to include personal SSH logins.
A station key uses its approved radio name. Restart the board after
changing the list. Callers outside the list see a warning. Their lines
reach terminals only, including when someone reads the recent lines.

SSH and local terminals receive lines as they arrive. On radio, the
board sends waiting lines after four quiet seconds. A typing notice
restarts the wait. After each batch you get at least as long to answer
as the batch took to send. Send a line or a single dot to hear replies
right away. On RTTY, end your turn with `K` to hear them.

Each connected caller gets up to six waiting lines together, including
arrivals and departures. If they won't fit, the board gives the number
skipped and the newest lines. Nothing goes out to an empty link.

Use plain text, up to 96 UTF-8 bytes a line and four lines in ten
seconds per callsign. The room forgets its lines when the board stops.
To moderate, join from the operator terminal with `hfmodem bbs local
--config board.toml --peer W1ABC`, then type `ROOM`. In the room,
`KICK K2XYZ` removes that callsign for the rest of its current visits.

## Admit SSH callers

Use one login account, `bbs`, for every caller. Run the board as
`operator` and keep that account's home, station files and keys private.
The example uses the directories above. Install hfmodem once where both
accounts can run it, outside either home. Use the same installation for
`keys` and `serve`. Its Python path and the socket path must contain only
letters, digits, slash, dot, plus, hyphen and underscore.

1. Create the login and its group. On Linux run

   ```sh
   sudo groupadd --system bbs
   sudo useradd --system --gid bbs --home-dir /var/empty/bbs --shell /bin/sh --password '*' bbs
   ```

   On macOS, choose an unused local user and group number. Check that
   neither list contains 495 before using this example.

   ```sh
   dscl . -list Users UniqueID
   dscl . -list Groups PrimaryGroupID
   sudo dscl . -create Groups/bbs
   sudo dscl . -create Groups/bbs PrimaryGroupID 495
   sudo dscl . -create Users/bbs
   sudo dscl . -create Users/bbs UniqueID 495
   sudo dscl . -create Users/bbs PrimaryGroupID 495
   sudo dscl . -create Users/bbs NFSHomeDirectory /var/empty/bbs
   sudo dscl . -create Users/bbs UserShell /bin/sh
   sudo dscl . -create Users/bbs Password '*'
   sudo dscl . -create Users/bbs IsHidden 1
   ```

2. On either system, give `bbs` access to the socket. Keep its home
   empty and owned by root. The board checks the connecting account
   and creates the socket with mode 0660 in the directory's group.

   ```sh
   sudo mkdir -p /var/empty/bbs
   sudo chown root /var/empty/bbs
   sudo chmod 755 /var/empty/bbs
   sudo chown operator:bbs /var/lib/hfboard-link
   sudo chmod 2710 /var/lib/hfboard-link
   chmod 700 /var/lib/hfboard
   ```

3. Add these settings under `[bbs]` in `board.toml`. Keep the separate
   `socket` path. Restart the board. The board accepts four personal
   visits at once by default. Choose 1 to 32. Each callsign gets one
   SSH visit, each radio its own place outside this limit.

   ```toml
   ssh_user = "bbs"
   ssh_limit = 4
   ```

4. Have the caller send just their Ed25519 public key. Check the
   fingerprint with them. As `operator`, approve the key and note its ID.

   ```sh
   ssh-keygen -lf w1abc.pub
   hfmodem bbs keys --config board.toml add W1ABC w1abc.pub
   hfmodem bbs keys --config board.toml list
   ```

5. Configure the computer's OpenSSH server. Set `PermitUserEnvironment no`
   globally. Keep client choices like `PATH`, `ENV`, `BASH_ENV` and loader
   variables out of `AcceptEnv`. Put this block at the end of
   `/etc/ssh/sshd_config`, replacing `operator` with the board account.
   Check for earlier matching rules. The server reads the private
   authorized keys as that account. Each generated line has
   `restrict,pty` and a forced command with a fixed identity. Leave this
   file to `bbs keys`. A plain key line would give shell access.

   ```text
   Match User bbs
       AuthenticationMethods publickey
       PubkeyAuthentication yes
       PubkeyAcceptedAlgorithms ssh-ed25519
       PasswordAuthentication no
       KbdInteractiveAuthentication no
       AuthorizedKeysFile none
       AuthorizedKeysCommand /bin/cat /var/lib/hfboard/authorized_keys
       AuthorizedKeysCommandUser operator
       DisableForwarding yes
       PermitTunnel no
       PermitUserRC no
       PermitTTY yes
   ```

6. Check the configuration with `sudo /usr/sbin/sshd -t` and the effective
   settings with `sudo /usr/sbin/sshd -T -C user=bbs,host=localhost,addr=127.0.0.1`.
   On Linux reload with `sudo systemctl reload sshd` (`ssh` on Debian and
   Ubuntu). On macOS turn on [Remote Login](https://support.apple.com/guide/mac-help/allow-a-remote-computer-to-access-your-mac-mchlp1066/mac)
   in System Settings under General, Sharing. Include `bbs` in the allowed
   accounts. Leave full disk access off.

7. Have the caller check the host fingerprint and log in. They see the
   board menu. Commands supplied to SSH have no effect. Type `G` to leave.

   ```sh
   ssh -o IdentitiesOnly=yes -i ~/.ssh/id_ed25519 -t bbs@board.example.org
   ```

8. To revoke a key, use the ID from `list`. Removing a key ends its
   live visit too. Other keys for that callsign keep working.

   ```sh
   hfmodem bbs keys --config board.toml remove 0123456789ab
   ```

### Bring a radio from another computer

Approve a separate station key on the board. Anyone holding it can
state a radio caller's callsign. Its entrance name is fixed on approval.

```sh
hfmodem bbs keys --config board.toml add --station 20m radio.pub
```

On the remote station, put the host and private key in the station
account's SSH config. Verify the board's host key and add it to known
hosts before starting the console. Use a key available without a prompt.

```text
Host county-board
    HostName board.example.org
    User bbs
    IdentityFile ~/.ssh/radio
    IdentitiesOnly yes
```

In the remote station's `bbs.toml`, use just

```toml
[bbs]
ssh_host = "county-board"
```

Start the console as for the second radio above. It connects through
the system SSH client and tries again if the connection breaks.
`ssh_host` takes a host alias with the same spelling rules as an entrance.
Leave out `socket` and `ssh_user` on the remote station.

### Messages and games

A message header shows where it was written, for example `W1ABC [SSH]`
or `W1ABC [40m]`. Public posts are available to radio callers as soon as
they are posted. Posting sends nothing on the air by itself. Radio
callsigns remain claims, even for a player who also has an SSH key.

One callsign can visit by radio and SSH together. Both visits share
preferences, saves and daily time. Play one game at a time per player.
Different players can play Zork at the same time in separate games. LORD has one
world and one game node. When it is busy the board names the player.
Use another menu or retry `PLAY LORD` later. On a dropped visit the board
tries to save at the next game prompt. Use `BBS SAVE` in Zork and wait
for confirmation before leaving. LORD saves as you play.

OpenSSH documents the [key restrictions](https://man.openbsd.org/sshd.8#AUTHORIZED_KEYS_FILE_FORMAT)
and [login settings](https://man.openbsd.org/sshd_config.5).

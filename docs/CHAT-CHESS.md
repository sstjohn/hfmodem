<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Chess

Play chess with stations running hfmodem or VarAC. Connect to the station, move off the
calling frequency, and open **Games** on the Chat page. Press Invite; when the other
station accepts, the board is ready. Click a piece, then a square, or use the arrow keys
and Enter. Your move goes out as you make it, and the other station's appears on the board.

In the terminal chat:

| Command | What it does |
|---|---|
| `/game invite chess` | Invite the connected station |
| `/game accept`, `/game decline` | Answer an invitation |
| `/game is chess` | Say which game a message, or the open game, is |
| `/chess move Nf3` | Play and send a move, as `Nf3` or `g1f3` |
| `/chess board`, `/chess pgn` | Show the board, or the game as PGN |
| `/game resume` | Go on with a saved game on a new link |
| `/chess resign` | Resign, and tell the other station |
| `/game rematch`, `/game end` | Ask for another game, or end this one |

The station that invites has White. If the other station makes White's first move, or you
make it before they do, the board turns to match.

Each game is saved with both call signs and goes on over as many contacts as it needs. When
you connect again, the chat says that a game is waiting. Press Resume, or move: either
tells the other station where your board is. When they ask to go on, Resume lights up and
answers them. A last move lost with the link is brought over.

If the two boards differ, the chat shows both positions: agree which is right, make the
board match with `/chess undo` and `/chess move`, then `/chess settle`.

Moves are read from square to square (`e2e4`, `E2-E4`, `e7e8q`) or in standard notation
(`Nf3`, `exd8=N`, `O-O`, `0-0`). Yours go out in the form the other station uses. When a
move can't be read, the chat shows its text; play it on the board and the game goes on.

Chess and [Battleship](CHAT-BATTLESHIP.md) can go on side by side. When a message could be
of either, such as `e4`, the chat shows it and you say which with one press, or with
`/game is chess`.

A draw agreed in chat, or a resignation the other station writes, is recorded with the
page's buttons. `/exact TEXT` sends any game message by hand.

## On one station

`/chess new WHITE BLACK` starts a game that stays on this station; the page has the same
under New game. `/chess list` names every saved game, and the commands above take that
name: `/chess move GAME e4`. The page copies and loads PGN, and works without a chat
running.

## Hearing a game

When two other stations play, the chat and the monitor say so once and keep the
contact whole: each frame's bytes, time, level and text from the start of the link.
`KEEP-GAME.jsonl` beside the recording marks the session as one to keep.

`hfmodem console games [CALL]` prints the games in saved sessions in order; `--text`
prints everything in the contact. For chess it also says what the game shows of the
number, the way moves are written, who had White and how a game is resumed.

## Files

Games are under the chat's VMail directory: `chess/` holds one JSON record and one
PGN for each board, `games/` one JSON record for each game with a station. The rules
cover castling, en passant, promotion, check, mate, stalemate, insufficient material,
the fifty- and 75-move rules and repetition. PGN import takes one main line, without
variations.

`chess_engine.suggest(position, executable, milliseconds=200, timeout=5)` asks a UCI
engine you have installed for a move. It changes no game and sends nothing.

## Limits

hfmodem invites with chess's place after Battleship in VarAC's game list, 4, and follows
the number other stations use. If a station declines or starts another game, the chat offers
the next number. Moves start as `e2e4` until the other station's first move shows its form.
A resume counts half-moves, and also accepts a count of whole moves.

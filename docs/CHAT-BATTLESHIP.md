<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Battleship in the chat

Play Battleship with another CHAT station. Connect, move off the calling
frequency, and open **Games** on the Chat page: invite the other station, place your ships
and click a square to shoot. The arrow keys and Enter work too. In the terminal chat:

    /game invite battleship         ask for a game
    /game accept                    accept an invitation
    /battleship place random        place your ships, or one by one:
    /battleship place a1 5 down     from a1, a ship of 5, down (or across)
    /battleship e7                  shoot at e7
    /battleship                     show both boards and whose turn it is

Each station has ships of 5, 4, 3, 3 and 2. The chat answers a shot at you from your board.
The station that answered shoots next, after a hit too. Choose your next shot early and it
goes out in the same message as the answer. Either station may shoot first; if both do at
once, the shot of the one that invited is answered first. A shot that comes before its turn
is kept and answered in turn.

A game is saved with both call signs. After a break, connect again and choose
`/game resume`; the other operator answers the same way, and the chat says whether the
records agree. If your last message was lost, `/battleship again` sends it.

If the other station shoots again and its answer to your shot never came, enter the answer
with the page's buttons or `/battleship read M`, `H` or `S5`. Their shot is then answered.

When a message doesn't fit the game, the chat shows it and waits for you:

    /battleship read H              take the message as H, a hit
    /battleship ignore              play on without it
    /exact <PM:H>                   send any message by hand

## Limits

CHAT names each game by a number. hfmodem invites to Battleship as game 3 and follows the
number the other station uses. If it declines or starts another game, the chat offers the
next number. After a resume, compare the last shot with the other operator before you go on.

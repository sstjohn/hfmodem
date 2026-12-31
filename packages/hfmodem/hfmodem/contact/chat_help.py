# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The chat's slash commands: what `/help` lists and `/help COMMAND` explains."""
from difflib import get_close_matches
from typing import NamedTuple

from textwrap import fill

from .chat_channels import MODES


class Entry(NamedTuple):
    usage: str
    does: str
    detail: str = ''
    #: Works only where several modes share one session, in `console chat`.
    multimode: bool = False
    #: The full-screen chat takes it too.
    screen: bool = True
    #: Forms, by how they start, that the full-screen chat does not take.
    line_only: tuple[str, ...] = ()

    @property
    def word(self):
        return self.usage.split()[0]


def spoken(names):
    *most, last = names
    return f'{", ".join(most)} or {last}'


ALL_MODES = fill(spoken(MODES), width=76)
BROADCAST_MODES = spoken(name for name, mode in MODES.items() if mode.broadcasts)

CALL_DETAIL = """\
VARA uses --bw for calls and CQ. /answer uses the CQ's width.
On PACTOR, add p1, p2, p3 or p4 for the highest level to use, and normal,
robust or longpath for the kind of call."""

GROUPS = (
    ('Talk', (
        Entry('/heard', 'list the stations and CQs heard, numbered'),
        Entry('/answer N', 'answer number N in that list', CALL_DETAIL),
        Entry('/cq', 'call CQ', """\
/cq                  call CQ and wait for an answer
/cq SLOT             wait on that VARA slot instead of a free one
/cq repeat           keep calling until someone answers or you type /stop
In console chat, end the line with a mode to choose it, as in /cq pactor."""),
        Entry('/call CALL', 'call a station', """\
/call CALL           call it here; console chat uses the mode it was heard in
/call CALL SLOT      on VARA, call it on that slot
/call CALL cf        stay on the calling frequency
In console chat, end the line with a mode to choose it, or with a channel,
such as pchat40, to move there first. More words can follow the mode:
  mercury 2300       call this wide, in Hz, where the channel is set narrower
  vara terminal      call a BBS; plain is for a person at a keyboard
  packet             HF packet at 300 baud; rpr is Robust Packet
  packet via DIGI,DIGI
                     go through packet digipeaters; so can rpr
  sitor as NUMBER    call a SITOR station by its number
""" + CALL_DETAIL),
        Entry('/bye [TEXT]', 'say goodbye and close the contact',
              'Sends TEXT, or 73, then closes the link. /stop closes it at once.'),
        Entry('/stop', 'cancel what is going on, or drop the link', """\
Cancels a call, a broadcast or a wait; so does Enter on an empty line. On a
link with nothing pending it drops the link and any unsent text, where /bye
closes it politely."""),
        Entry('/all TEXT', 'broadcast to everyone, after /all cf or /all slot N', """\
Choose the place first; that sends nothing:
/all cf              the calling frequency
/all slot N          a slot
Then broadcast there:
/all TEXT            when the channel is clear
/all force [TEXT]    now, busy or not
/all status          show the broadcast in progress
/all clear           forget frames that may still be waiting
/all yes, /all no    answer the question about retuning
/all off             stop and go back to normal monitoring
Nobody acknowledges a broadcast. /stop ends the wait for a clear channel.
In console chat, name the mode first, as in /all pactor TEXT. Choose
""" + BROADCAST_MODES + """.
Later /all lines use the same mode.
An ARDOP broadcast carries about 36 bytes of text."""),
        Entry('/js8 CALL TEXT', 'send one line in JS8', """\
/js8 CALL TEXT       to one station; a group such as @ALLCALL works too
/js8 auto on|off     answer JS8 queries by itself, or not
/js8 heartbeat MINUTES
                     send a heartbeat on a timer; off stops it
/js8 speed SPEED     slow, normal, fast, turbo or ultra
/js8 info TEXT       what your station answers when asked about itself
/js8 status TEXT     what it answers when asked how it is
/js8 inbox           the messages kept here""", multimode=True, screen=False),
        Entry('/as plain|terminal|chat', 'say what the linked station runs',
              'Use it when the program took a person for a BBS, or the other way round.', screen=False),
        Entry('/exact TEXT', 'send TEXT as it is, with no line end'),
        Entry('/inquire heard', 'ask the linked station what it has heard'),
        Entry('/tag TAG [VALUE]', 'send a chat tag exactly as typed'),
        Entry('/clear', 'empty the transmit buffer'),
    )),
    ('Automatic', (
        Entry('/auto [on|off]', 'answer incoming calls, or not', """\
/auto                say whether calls are answered
/auto on             answer calls, in every mode
/auto off            answer no calls, in any mode
--answer-bw HZ limits incoming calls in every mode, including upgrades.
It overrides [listener] answer_bw. VARA answers at the caller's width
up to that limit (500, 2300 or 2750 Hz). Each retune
checks the band rules for answers and leaves your call width alone.
With auto-answer off, a contact already up goes on, calls you place still
work, and answers to your own CQ are still taken. A console chat started with
--mail still answers calls to its mail callsign.
Start with --no-answer to have it off from the beginning."""),
        Entry('/beacon', 'send beacons on a timer; /beacon off stops', """\
/beacon [MINUTES]    beacon every 15 minutes, or every MINUTES (5 or more)
/beacon now          send one when the channel is clear
/beacon force        send one now, busy or not
/beacon off          stop beacons and hopping
/beacon min MINUTES  least time between automatic beacons on a band
/beacon hop BANDS [every MINUTES]
                     visit each band in turn, as in /beacon hop 80 40 every 15
/beacon hop auto [BANDS] [every MINUTES]
                     choose the band from what is heard
                     A last number of 15 or less is minutes; 15m is the band.
/beacon hop status   show the hopping schedule
In console chat, end /beacon, now or force with a mode:
""" + ALL_MODES + """.
With /beacon hop, put the mode after the bands.
A beacon skips a channel if the signal and identification cannot fit.""", line_only=('/beacon min',)),
        Entry('/away [TEXT]', 'answer calls, say you are away, and take mail',
              'Turns auto-answer on if it was off. /back ends the away reply and leaves\n'
              'auto-answer on; /auto off stops it.'),
        Entry('/back', 'end /away and show how much mail came'),
        Entry('/gateways', 'list unsigned mail reports and preview calls', screen=False),
        Entry('/advertise BANDS', 'tell other bands about your home frequency', """\
/advertise BANDS [MODES] [every MINUTES] [dwell SECONDS]
                     beacon and broadcast on each band's calling frequency,
                     listen, then come home (every 30 min, dwell 120 s)
/advertise text TEXT
                     set the broadcast; text default goes back to the usual
/advertise mail off|on
                     send one mail report in place of both (automatic control)
                     e.g. /advertise 20 sabir,vara every 30
                     or /advertise vchat20 sabir to name one channel
/advertise names off|on
                     include calls with waiting mail. Both settings start off.
/advertise status    show the next trip and the last one
/advertise off       stop
Needs a home frequency: see /home.""", multimode=True, screen=False),
        Entry('/services [LETTERS]', 'show or set the services you offer', """\
V VMail, E email, A AI, B BBS, C cluster, as in /services V B.
Beacons and the opening of a contact carry the letters.""", screen=False),
        Entry('/pskreporter', 'show PSKReporter reporting', """\
/pskreporter status  show it
/pskreporter off     stop it
To turn it on, start the chat with --pskreporter."""),
    )),
    ('Mode and frequency', (
        Entry('/mode [MODE [on|off|only]]', 'choose the mode you send in, or those that are on', """\
/mode MODE           send in MODE
/mode MODE off       stop listening and answering in it; on starts it again
/mode MODES only     leave just those on, as in /mode vara,ardop only
MODE is one of these:
""" + ALL_MODES + """.
The mode you send in is what /cq, /beacon and /call use when they name none,
until you change it or move with /channel or /band N MODE.
Every mode that is on keeps receiving; /monitor shows them.""", multimode=True, screen=False),
        Entry('/channel ID', 'move to a channel', """\
On 20 m, vchat20 and pchat20 name the narrow and wide CHAT calling channels.
js820 names the JS8 channel. A channel from --channels goes by its own ID.""", multimode=True, screen=False),
        Entry('/band N', "move to a band's calling frequency",
              'N is in metres. In console chat, end the line with pactor or\n'
              'js8 to move to the wide CHAT or JS8 calling frequency.'),
        Entry('/home [HZ]', 'show or set your home frequency',
              'HZ is the USB dial, off the calling frequencies; setting it moves you there.\n'
              '--dial sets it at the start.',
              multimode=True, screen=False),
        Entry('/qsy SLOT', 'move this link to another slot'),
        Entry('/follow WHERE', 'show the text of other contacts', """\
/follow all          everything inside the receiver's passband
/follow cf           the calling frequency; also returns to it
/follow SLOT         one slot, retuning if needed
/follow KHZ          a dial frequency in kHz, retuning if needed
/follow off          show none"""),
        Entry('/slots', 'show which slots are busy, and with whom'),
        Entry('/monitor [MODE on|off]', 'choose the modes that listen and answer', """\
/monitor             show which are on
/monitor MODE on     turn one on; off turns it off
/monitor MODE only   leave that one on alone
/monitor all         turn on every mode
MODE is one of these, or several, as in /monitor vara,ardop only:
""" + ALL_MODES + """.
A mode that is off is not heard, answered, beaconed or advertised, and takes
no computing. One with a contact turns off when that ends. console chat
--modes sets what is on at the start.
On PACTOR, p1, p2, p3, p4 and robust choose the decoders that show other
stations' contacts, as in /monitor p4 only.""", screen=False),
    )),
    ('Mail and files', (
        Entry('/vmail', 'list, read, send and collect VMail', """\
/vmail               list it; /vmail N reads message N
/vmail send SUBJECT  write to the linked station
/vmail send CALL SUBJECT  with no link, write mail and hold it here for CALL
/vmail collect CALL  connect to a station holding mail for you
/vmail pending       list the notices of held mail; dismiss CALL removes one
/vmail park CALL SUBJECT  the same, linked or not
/vmail parked [N]    list held mail, or read one; cancel N removes one
/vmail notify CALL   tell a station you hold mail for it
/vmail parking on|off  hold mail for others, or don't
/vmail relay on|off  send notices of held mail, or don't
While you write, each line is text and a line with only . finishes. Commands
that show or set something, such as /status and /auto, keep the draft; those
that call, send or move drop it.""", line_only=('/vmail send CALL', '/vmail park', '/vmail notify', '/vmail relay')),
        Entry('/email', 'send email through the linked station', """\
/email send TO_EMAIL REPLY_EMAIL SUBJECT
                     then type the text; a line with only . sends it
/email status        show how it is going
Replies go to REPLY_EMAIL, not to this chat."""),
        Entry('/bbs', "the linked station's files and board, or yours", """\
/bbs list            list the linked station's files
/bbs get N           download file N, checked (32 KiB compressed at most)
/bbs request N       ask for the offer of file N without accepting it
/bbs capture         record the raw transfer; not a checked download
/bbs enter           open the linked station's board
/bbs term plain      show it as plain text; ansi16 80 24 for colour
/bbs answer on|off   send your callers into your own board, or don't
/bbs reload          read your board's settings again
VARA, PACTOR, ARDOP and Sabir support files and boards. Nothing is asked
of the other station until you type one of these.""", line_only=('/bbs answer',)),
        Entry('/game', 'play chess or Battleship with the linked station', """\
/game                list the games
/game invite GAME    ask for a game: chess or battleship
/game accept [GAME]  take up an invitation; /game decline turns it down
/game is GAME        say which game an unclear message belongs to
/game resume [GAME]  go on after a break
/game rematch        ask for another
/game end [GAME]     end it"""),
        Entry('/battleship [SQUARE]', 'show the Battleship game, or shoot', """\
/battleship B4       shoot at B4
/battleship place random
                     place the ships by chance
/battleship place A1 4 across
                     place a ship of 4 from A1; down places it downwards
/battleship place clear
                     take the ships back
/battleship again    send the last message again
/battleship read TEXT
                     take an unclear message as TEXT; M, H or S5 is a
                     miss, a hit or a sunk ship of 5
/battleship ignore   leave it out
Invitations go out, and are answered, with /game."""),
        Entry('/chess', 'move in a chess game, or keep one by mail', """\
GAME can be left out in a game with the linked station.
/chess move [GAME] MOVE    move, as in e4 or e2e4
/chess board [GAME]        show the board; /chess pgn [GAME] the moves
/chess undo [GAME]         take a move back, before the station has it
/chess settle [GAME]       go on from this board, once you both agree on it
/chess draw [GAME]         end it as a draw
/chess resign [GAME] [COLOUR]  end it; COLOUR is white or black
/chess new WHITE BLACK     start a game on this station alone
/chess list                show the saved games"""),
    )),
    ('Session', (
        Entry('/status', 'show what is going on now'),
        Entry('/power [WATTS]', 'show or set the RF power',
              'Never above the limit in the station file. While sending, it changes\n'
              'after the key drops.', screen=False),
        Entry('/report', 'pack a contact that went wrong into one file', """\
For the developers: its recording, log, settings and computer details.
You see what is in it first and can leave any of it out. Nothing is uploaded."""),
        Entry('/verbose on|off', 'show every frame and decode, or not'),
        Entry('/help [COMMAND]', 'this list, or more about one command'),
        Entry('/quit', 'leave the chat',
              'Closes any link and exits at once, dropping unsent text. /bye sends it first.'),
    )),
)

ENTRIES = {entry.word: entry for _, entries in GROUPS for entry in entries}

START = 'commands: /heard, /answer N, /cq, /call CALL, /auto on|off, /quit; more: /help'


def overview(*, multimode=False, screen=False):
    """`/help`: the commands this session takes, one line each."""
    said = ['Type text and press Enter to send it to the linked station.']
    for title, entries in GROUPS:
        said.append(title)
        said += [f'  {e.usage:<23} {e.does}' for e in entries
                 if (multimode or not e.multimode) and (e.screen or not screen)]
    return said + ['/help COMMAND says more, as in /help beacon.']


def explain(topic, *, multimode=False, screen=False):
    """`/help COMMAND`, with or without its slash."""
    entry = ENTRIES.get('/' + topic.lower().removeprefix('/'))
    if entry is None:
        return [unknown('/' + topic.removeprefix('/'))]
    detail = [line for line in entry.detail.splitlines()
              if not (screen and line.startswith(entry.line_only or '\0'))]
    if screen and not entry.screen:
        detail.append('Not in the full-screen chat; start with --ui line.')
    elif entry.multimode and not multimode:
        detail.append('Only in console chat, where the modes share one session.')
    return [f'{entry.usage}: {entry.does}', *(f'  {line}' for line in detail)]


def lines(words, **session):
    """What `/help` followed by WORDS says."""
    return explain(words[0], **session) if words else overview(**session)


def unknown(line):
    """One line for a command that is mistyped or not finished."""
    word = (line.split() or [''])[0]
    if word in ENTRIES:
        return f'usage: {ENTRIES[word].usage}; /help {word[1:]} says more'
    near = get_close_matches(word[1:], [known[1:] for known in ENTRIES], 1)
    return f'No command {word}.' + (f' Did you mean /{near[0]}?' if near else '') + ' /help lists them.'

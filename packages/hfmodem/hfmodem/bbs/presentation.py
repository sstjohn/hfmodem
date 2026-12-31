# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Canonical mutable styled text, bounded control filtering and safe paging.

Only color and intensity survive parsing. The parser never returns an ESC in
text; renderers generate their own SGR sequences from the canonical styles.
"""
from dataclasses import dataclass, field, replace
import unicodedata

from .model import Presentation


@dataclass(frozen=True)
class Style:
    foreground: int | None = None
    background: int | None = None
    bold: bool = False


@dataclass
class Span:
    text: str
    style: Style = field(default_factory=Style)


@dataclass
class StyledText:
    spans: list[Span] = field(default_factory=list)

    @property
    def text(self):
        return ''.join(span.text for span in self.spans)

    def append(self, text, style=None):
        if not text:
            return
        style = style or Style()
        if self.spans and self.spans[-1].style == style:
            self.spans[-1].text += text
        else:
            self.spans.append(Span(text, style))


def cell_width(char):
    if unicodedata.combining(char) or unicodedata.category(char) in ('Mn', 'Me', 'Cf'):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1


class StyleParser:
    """Incremental escape parser with constant-size escape state.

    Unsupported control strings are discarded through their terminator, even
    after the length bound is exceeded. CR is retained only to normalize CRLF.
    Standalone CR and all other raw active C0/C1 controls are discarded.
    """
    def __init__(self, max_escape=128, tab_width=8):
        self.max_escape = max_escape
        self.tab_width = tab_width
        self.style = Style()
        self.state = 'text'
        self.sequence = ''
        self.column = 0
        self.cr = False
        self.string_escape = False

    def feed(self, text, *, final=False):
        result = StyledText()
        for char in text:
            if self.state == 'string':
                if char in ('\x07', '\x9c') or self.string_escape and char == '\\':
                    self.state = 'text'
                    self.string_escape = False
                else:
                    self.string_escape = char == '\x1b'
                continue
            if self.state == 'escape':
                if char == '[':
                    self.state, self.sequence = 'csi', ''
                elif char in ']PX^_':
                    self.state, self.string_escape = 'string', False
                elif '\x20' <= char <= '\x2f':
                    self.state = 'escape_intermediate'
                else:
                    self.state = 'text'
                continue
            if self.state == 'escape_intermediate':
                if '\x30' <= char <= '\x7e':
                    self.state = 'text'
                continue
            if self.state in ('csi', 'csi_drop'):
                if '\x40' <= char <= '\x7e':
                    if self.state == 'csi' and char == 'm':
                        self._sgr(self.sequence)
                    self.state, self.sequence = 'text', ''
                elif self.state == 'csi':
                    self.sequence += char
                    if len(self.sequence) > self.max_escape:
                        self.state, self.sequence = 'csi_drop', ''
                continue
            if self.cr:
                self.cr = False
                if char == '\n':
                    result.append('\n', self.style)
                    self.column = 0
                    continue
            if char == '\r':
                self.cr = True
            elif char == '\x1b':
                self.state = 'escape'
            elif char == '\x9b':
                self.state, self.sequence = 'csi_drop', ''
            elif char in ('\x90', '\x9d', '\x98', '\x9e', '\x9f'):
                self.state, self.string_escape = 'string', False
            elif char == '\n':
                result.append(char, self.style)
                self.column = 0
            elif char == '\t':
                spaces = self.tab_width - self.column % self.tab_width
                result.append(' ' * spaces, self.style)
                self.column += spaces
            elif ord(char) >= 32 and not 127 <= ord(char) <= 159 and not 0xd800 <= ord(char) <= 0xdfff:
                result.append(char, self.style)
                self.column += cell_width(char)
        if final:
            self.state, self.sequence, self.cr = 'text', '', False
            self.string_escape = False
        return result

    def _sgr(self, sequence):
        if any(c not in '0123456789;' for c in sequence):
            return
        codes = [int(c) if c else 0 for c in sequence.split(';')]
        # Reject the whole unsupported SGR, rather than treating 38;5;1 as bold.
        allowed = lambda c: c in (0, 1, 22, 39, 49) or 30 <= c <= 37 or 40 <= c <= 47 or 90 <= c <= 97 or 100 <= c <= 107
        if not all(allowed(c) for c in codes):
            return
        fg, bg, bold = self.style.foreground, self.style.background, self.style.bold
        for c in codes:
            if c == 0:
                fg, bg, bold = None, None, False
            elif c in (1, 22):
                bold = c == 1
            elif c == 39:
                fg = None
            elif c == 49:
                bg = None
            elif 30 <= c <= 37 or 90 <= c <= 97:
                fg = c
            else:
                bg = c
        self.style = Style(fg, bg, bold)


def parse(text):
    return StyleParser().feed(text, final=True)


def _sgr(style):
    codes = [0]
    if style.bold:
        codes.append(1)
    if style.foreground is not None:
        codes.append(style.foreground)
    if style.background is not None:
        codes.append(style.background)
    return '\x1b[' + ';'.join(map(str, codes)) + 'm'


def wire_bytes(text):
    """Count UTF-8 after LF expansion and the stream's final CRLF."""
    return len((text.replace('\n', '\r\n') + '\r\n').encode('utf-8'))


def pages(document, presentation=None, *, continuation='', crlf=False, sgr_budget=None):
    """Wrap visible cells and bound every self-contained UTF-8 wire page.

    Input span text is filtered again, so constructing mutable spans cannot
    bypass the terminal boundary. Pages retain whole wrapped lines; oversized
    lines split at whitespace when possible, otherwise at character boundaries.
    Set crlf to include stream newline expansion and the final CRLF in the limit.
    An SGR budget includes the final reset and suppresses further style changes.
    """
    presentation = presentation or Presentation()
    size = wire_bytes if crlf else lambda text: len(text.encode('utf-8'))
    if isinstance(document, str):
        document = parse(document)
    safe = StyledText()
    for span in document.spans:
        clean = parse(span.text)
        # Styles produced by untrusted callers must also be in the allowlist.
        style = span.style
        if (style.foreground not in (None, *range(30, 38), *range(90, 98))
                or style.background not in (None, *range(40, 48), *range(100, 108))):
            style = Style()
        safe.spans.extend(Span(part.text, style) for part in clean.spans)
    ansi = presentation.mode == 'ansi16' and presentation.ansi_capable
    reset = '\x1b[0m' if ansi else ''
    # First wrap visible lines, retaining styles and whitespace. Whether a line
    # is split must not depend on how many bytes the preceding lines used.
    logical, line = [], []
    for span in safe.spans:
        for char in span.text:
            line.append((char, span.style))
            if char == '\n':
                logical.append(line)
                line = []
    if line:
        logical.append(line)

    fresh_style = (None, 0, True)

    def render_unit(char, style, state):
        current, sgr_bytes, styling = state
        sequence = _sgr(style) if ansi and styling and current != style else ''
        if sgr_budget is not None and sgr_bytes + len(sequence) + len(reset) > sgr_budget:
            sequence, styling = '', False
        return sequence + char, (style, sgr_bytes + len(sequence), styling)

    def render(units, state):
        # Measuring a candidate line must not spend the page's colour budget.
        result = []
        for char, style in units:
            encoded, state = render_unit(char, style, state)
            result.append(encoded)
        return ''.join(result), state

    def word_cut(units, limit):
        # Keep whitespace on the preceding piece, so paging loses no text.
        return next((i for i in range(limit, 0, -1)
                     if units[i-1][0].isspace()), limit)

    wrapped = []
    for line in logical:
        while line:
            column, limit = 0, 0
            for char, _ in line:
                width = 0 if char == '\n' else cell_width(char)
                if column + width > presentation.width:
                    break
                column += width
                limit += 1
            if limit == len(line):
                wrapped.append(line)
                break
            cut = word_cut(line, limit)
            wrapped.append(line[:cut] + [('\n', line[cut-1][1])])
            line = line[cut:]

    reserve = size(reset + continuation)
    budget = presentation.page_bytes - reserve
    max_lines = presentation.height - 2 - bool(continuation)
    rendered, chunk, count, state = [], '', 0, fresh_style

    def emit():
        nonlocal chunk, count, state
        rendered.append(chunk + reset + continuation)
        chunk, count, state = '', 0, fresh_style

    for line in wrapped:
        # Only an oversized line may be split across wire pages. Measure each
        # piece with this page's style and colour allowance; emit() resets both.
        while line:
            encoded, next_state = render(line, state)
            if chunk and (size(chunk + encoded + reset + continuation) > presentation.page_bytes
                          or count == max_lines):
                emit()
                encoded, next_state = render(line, state)
            if size(encoded + reset + continuation) <= presentation.page_bytes:
                chunk += encoded
                state = next_state
                count += 1
                break
            piece_bytes, piece_state, limit = 0, fresh_style, 0
            for char, style in line:
                encoded, next_state = render_unit(char, style, piece_state)
                piece_bytes += len(encoded.encode()) + int(crlf and char == '\n')
                if piece_bytes > budget:
                    break
                piece_state = next_state
                limit += 1
            if not limit:
                raise ValueError('Page budget cannot fit a character and continuation')
            cut = word_cut(line, limit)
            chunk, state = render(line[:cut], state)
            emit()
            line = line[cut:]
    if chunk:
        rendered.append(chunk + reset)
    return rendered


def plain(document):
    return parse(document).text if isinstance(document, str) else ''.join(parse(s.text).text for s in document.spans)


def duration(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds} sec' if seconds < 60 else f'{seconds // 60} min'


def menu(view, *, title='BBS', games=(), blocked='', expert=True, room=False):
    group = '  ROOM' if room else ''
    if expert:
        if view == 'doors':
            choices = '\n'.join(f'{n} {name}' for n, name in enumerate(games, 1))
            return f'Doors: {blocked or choices or "none"}\nDoor: ? help; Q back'
        return {'main': f'{title}\nMain: D doors; ? help{group}',
                'bulletins': 'Bulletin: ? help; Q back', 'files': 'File: ? help; Q back',
                'mail': 'MAIL LIST SEND READ n REPLY n STATUS KILL n Q back',
                'messages': 'Messages: M areas; AREA name; READ id; POST subject; REPLY id; SYSOP subject; Q back',
                'preferences': 'Prefs: MENUS ON/OFF; P pause; L n; C color setup; Q back'}[view]
    if view == 'mail':
        return 'MAIL LIST SEND READ n REPLY n STATUS KILL n Q back'
    if view == 'main':
        return f'{title}\n[D] Doors  [B] Bulletins  [F] Files  [N] News  [M] Messages  MAIL{group}\n[T] Time left  [P] Preferences  [?] Help  [G] Goodbye\nMENUS ON: classic; MENUS OFF: terse\nMain:'
    if view == 'doors':
        choices = '\n'.join(f'[{n}] {name}' for n, name in enumerate(games, 1))
        return f'Doors\n{blocked or choices or "No games installed and available."}\n[Q] Main menu  [T] Time left  [G] Goodbye\nDoor:'
    if view in ('files', 'bulletins'):
        return f'{view.title()}\nREAD N reads a text bulletin. GET N requests a supported transfer.\n[Q] Main menu  [G] Goodbye'
    if view == 'messages':
        return 'Messages\nM areas; AREA name; READ id; POST subject; REPLY id; SYSOP subject; Q back.'
    return 'Preferences\nMENUS ON: classic menus; MENUS OFF: terse (default)\n[E] Toggle terse mode  [P] Pause pages  [L N] Page length\n[C] Color setup (explicit per attachment)\n[Q] Main menu  [G] Goodbye'


def classic_heading(text, *, colour=False):
    heading, separator, body = text.partition('\n')
    if colour:
        heading = '\x1b[36m' + heading + '\x1b[0m'
    return heading + separator + body


def classic_title(title):
    value = plain(title or 'BBS').replace('\n', ' ').strip() or 'BBS'
    while len(value.encode('utf-8')) > 20:
        value = value[:-1]
    return value


def classic_pages(text, presentation, *, pause=True, force=False):
    rendered = pages(text, presentation, crlf=True, sgr_budget=48)
    if len(rendered) > 1 and (pause or force):
        rendered = pages(text, presentation, continuation='\n[BBS MORE | R | Q]',
                         crlf=True, sgr_budget=48)
    return rendered


def _classic_fits(text, presentation, budget, *, pause=True, force=False):
    presentation = replace(presentation, page_bytes=min(presentation.page_bytes, budget))
    rendered = classic_pages(classic_heading(text, colour=presentation.mode == 'ansi16'),
                             presentation, pause=pause, force=force)
    return sum(wire_bytes(page) for page in rendered) <= budget


def classic_menu(view, *, title='BBS', games=(), left='', allowance='',
                 presentation=None, pause=True, room=False):
    group = ' ROOM' if room else ''
    presentation = presentation or Presentation()
    if view == 'main':
        text = (f'{classic_title(title)}\n--------------------\n'
                '[D] Doors  [M] Conferences  [B] Bulletins  [F] Files\n'
                '[N] News  [T] Time left  [P] Preferences  MAIL\n'
                f'[?] Help  [G] Goodbye{group}\nMain: ({left} left)')
        if _classic_fits(text, presentation, 320, pause=pause):
            return text
        text = (f'{classic_title(title)}\n[D] Doors [M] Conferences\n'
                '[B] Bulletins [F] Files\n[N] News [T] Time left\n'
                f'[P] Prefs [?] Help [G] Goodbye{group}\nMain: ({left} left)')
        if _classic_fits(text, presentation, 320, pause=pause):
            return text
        # Whole-line paging can need an extra page on the smallest terminals.
        # Keep every label, tightening only the spacing after its hotkey.
        heading, separator, body = text.partition('\n')
        return heading + separator + body.replace('] ', ']')
    names = [plain(name).replace('\n', ' ')[:20] for name in games]
    choices = '\n'.join(f'[{n}] {name}' for n, name in enumerate(names, 1))
    return (f'Doors\nDoors today: {allowance} left\n'
            f'{choices or "No games available."}\n'
            f'[Q] Main [T] Time [G] Goodbye\nDoor: ({left} left)')


def classic_logon(*, title, callsign, sysop, news, left, allowance, presentation):
    sysop = plain(sysop).replace('\n', ' ').strip()[:40]
    news = plain(news).replace('\n', ' ').strip()
    preview = news[:80]
    rule = '--------------------\n'
    while True:
        index = 'Bulletins / News: B texts; N for full news'
        if preview or news:
            index += '\n' + preview + ('...' if preview != news else '')
        text = (f'{classic_title(title)}\n{rule}'
                f'Welcome, {callsign}.\n'
                + (f'Sysop: {sysop}\n' if sysop else '')
                + f'Connection: {left} left\nDoors today: {allowance} left\n'
                + index + '\n[BBS MORE | R | Q]')
        if _classic_fits(text, presentation, 448, force=True):
            return text
        if preview:
            preview = preview[:-1]
        elif sysop:
            sysop = sysop[:-1]
        elif rule:
            rule = ''
        else:
            return (f'{classic_title(title)}\nWelcome, {callsign}.\n'
                    f'Connection: {left} left\nDoors: {allowance} left today\n'
                    'B texts; N for full news' + ('\n...' if news else '')
                    + '\n[BBS MORE | R | Q]')

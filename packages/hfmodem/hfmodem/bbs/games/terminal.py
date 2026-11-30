# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded terminal reconstruction at explicit door input boundaries."""
import codecs
import re
import unicodedata

from ..presentation import cell_width

SUBSTITUTIONS = {'ß':'ss','ẞ':'SS','æ':'ae','Æ':'AE','œ':'oe','Œ':'OE','ø':'o','Ø':'O',
                 'ł':'l','Ł':'L','ð':'d','Ð':'D','þ':'th','Þ':'Th','’':"'",'‘':"'",
                 '“':'"','”':'"','–':'-','—':'-','…':'...','♠':'S','♥':'H','♦':'D','♣':'C'}


def ascii_text(text):
    result = []
    for char in text:
        if char in SUBSTITUTIONS:
            result.append(SUBSTITUTIONS[char])
        elif ord(char) < 128:
            result.append(char)
        else:
            decomposed = unicodedata.normalize('NFKD', char)
            plain = ''.join(c for c in decomposed if ord(c) < 128 and not unicodedata.combining(c))
            result.append(plain or ('' if unicodedata.combining(char) else '?'))
    return ''.join(result)


class Screen:
    rows = 24
    columns = 80
    limit = 32768

    def __init__(self):
        self.grid = [[' '] * self.columns for _ in range(self.rows)]
        self.sent = [''] * self.rows
        self.erased = set()
        self.row = self.column = self.top = 0
        self.wrap = False
        self.state = 'text'
        self.sequence = ''
        self.queued = []
        self.decoder = codecs.getincrementaldecoder('utf-8')('strict')

    def _line(self, row):
        return ''.join(c or '' for c in self.grid[row]).rstrip()

    def _changed(self):
        for row in range(self.rows):
            line = self._line(row)
            if line != self.sent[row] or row in self.erased:
                self.queued.append((self.top + row, line))
                self.sent[row] = line
        self.erased.clear()

    def _bound(self):
        if sum(len(self._line(row).encode()) for row in range(self.rows)) + sum(len(s.encode())+1 for _,s in self.queued) > self.limit:
            raise ValueError('terminal retention limit')

    def _down(self):
        self.wrap = False
        if self.row < self.rows - 1:
            self.row += 1
        else:
            line = self._line(0)
            if line and line != self.sent[0]:
                self.queued.append((self.top, line))
            self.grid.pop(0)
            self.grid.append([' '] * self.columns)
            self.sent.pop(0)
            self.sent.append('')
            self.erased = {row-1 for row in self.erased if row > 0}
            self.top += 1

    def _erase(self, row, start, end):
        cells = self.grid[row]
        if start and cells[start] is None:
            cells[start-1] = ' '
        if end < self.columns and cells[end] is None:
            cells[end] = ' '
        cells[start:end] = [' '] * (end-start)

    def _csi(self, command):
        if not re.fullmatch(r'[0-9;]*', self.sequence):
            raise ValueError('unsupported terminal control')
        fields = self.sequence.split(';')
        if len(fields) > 16 or any(len(p)>4 for p in fields):
            raise ValueError('terminal parameter bound')
        args = [int(p or 0) for p in fields]
        n = args[0] or 1
        if command == 'm':
            return
        self.wrap = False
        if command in 'Hf' and len(args)<=2:
            self.row = min(self.rows-1, max(0, n-1))
            self.column = min(self.columns-1, max(0, (args[1] or 1)-1)) if len(args)>1 else 0
        elif command in 'CD' and len(args)==1:
            self.column = max(0,min(self.columns-1,self.column + (n if command=='C' else -n)))
        elif command in 'JK' and len(args)==1 and args[0] in (0,1,2):
            mode = args[0]
            if command == 'J':
                self._changed()
                for row in range(self.rows):
                    before = self._line(row)
                    if mode==2 or mode==0 and row>self.row or mode==1 and row<self.row:
                        self._erase(row,0,self.columns)
                    elif row==self.row:
                        self._erase(row,self.column if mode==0 else 0,self.column+1 if mode==1 else self.columns)
                    if self._line(row) != before:
                        self.erased.add(row)
            else:
                self._erase(self.row,self.column if mode==0 else 0,self.column+1 if mode==1 else self.columns)
        else:
            raise ValueError('unsupported terminal control')

    def feed(self, text):
        if isinstance(text, bytes):
            text = self.decoder.decode(text)
        if len(text.encode('utf-8')) > self.limit:
            raise ValueError('terminal raw event limit')
        for char in text:
            if self.state == 'escape':
                if char != '[':
                    raise ValueError('unsupported terminal escape')
                self.state,self.sequence = 'csi',''
                continue
            if self.state == 'csi':
                if '@' <= char <= '~':
                    self._csi(char)
                    self.state,self.sequence = 'text',''
                else:
                    self.sequence += char
                    if len(self.sequence)>64:
                        raise ValueError('terminal CSI limit')
                continue
            if char == '\x1b':
                self.state = 'escape'
            elif char == '\r':
                self.column,self.wrap = 0,False
            elif char == '\n':
                self._down()
            elif char == '\b':
                self.column,self.wrap = max(0,self.column-1),False
            elif ord(char)<32 or 127<=ord(char)<=159 or 0xd800<=ord(char)<=0xdfff:
                raise ValueError('unsupported terminal character')
            else:
                width = cell_width(char)
                if width == 0:
                    column = self.column if self.wrap else self.column-1
                    if column>=0:
                        if self.grid[self.row][column] is None: column-=1
                        if column>=0: self.grid[self.row][column] += char
                else:
                    if self.wrap or self.column+width>self.columns:
                        self._down()
                        self.column = 0
                    self._erase(self.row,self.column,self.column+width)
                    self.grid[self.row][self.column] = char
                    if width==2: self.grid[self.row][self.column+1] = None
                    self.column += width
                    if self.column==self.columns:
                        self.column,self.wrap = self.columns-1,True
            self._bound()

    def changed_rows(self, *, final=False):
        if final:
            self.decoder.decode(b'',final=True)
            if self.state!='text': raise ValueError('incomplete terminal control')
        self._changed()
        self._bound()
        result,self.queued = self.queued,[]
        return result

    def flush(self, *, final=False):
        return ''.join(line+'\n' for _,line in self.changed_rows(final=final))


class Projection:
    def __init__(self, *, utf8=False):
        self.screen = Screen()
        self.utf8 = utf8
        self.echo = None
        self.menus = set()
        self.redraw = False

    def feed(self, text):
        self.screen.feed(text)

    def submitted(self, text):
        if text == '?':
            self.redraw = True
        screen = self.screen
        row,column = screen.top+screen.row,screen.column
        if screen.wrap:
            row,column = row+1,0
        self.echo = {}
        for char in text:
            width = cell_width(char)
            if column+width>screen.columns:
                row,column = row+1,0
            start,part = self.echo.get(row,(column,''))
            self.echo[row] = start,part+char
            column += width

    def flush(self, *, final=False):
        lines = []
        for row,line in self.screen.changed_rows(final=final):
            if self.echo and row in self.echo:
                column,text = self.echo[row]
                offset = cells = 0
                while offset<len(line) and cells<column:
                    cells += cell_width(line[offset])
                    offset += 1
                tail = line[offset:]
                if tail.startswith(text):
                    line = tail[len(text):]
                elif tail and text.startswith(tail):
                    line = ''
            mapped = []
            for char in line:
                if '\u2500'<=char<='\u257f':
                    name = unicodedata.name(char,'')
                    mapped.append('-' if 'HORIZONTAL' in name and 'VERTICAL' not in name and not any(x in name for x in ('DOWN','UP'))
                                  else '|' if 'VERTICAL' in name and not any(x in name for x in ('LEFT','RIGHT','HORIZONTAL')) else '+')
                else:
                    mapped.append(char)
            line = re.sub(r' {3,}','  ',''.join(mapped).strip())
            if not line or all(c in ' -=+|_~*\u2580\u2584\u2588\u258c\u2590\u2591\u2592\u2593\u25a0' for c in line):
                continue
            if line.upper() in ('<MORE>','<CLICK>','<MORE>\x00'):
                continue
            lines.append(line)
        self.echo = None
        choices = tuple(line for line in lines if re.search(r'[\[(][A-Z][\])]',line))
        if choices:
            if choices in self.menus and not self.redraw:
                keys = [match.group(1) for line in choices for match in re.finditer(r'[\[(]([A-Z])[\])]',line)]
                lines = [line for line in lines if line not in choices]
                lines.insert(0,'Keys: '+','.join(keys))
            self.menus.add(choices)
            if sum(sum(len(s) for s in menu) for menu in self.menus)>8192:
                self.menus = {choices}
            self.redraw = False
        result = ''.join(line+'\n' for line in lines)
        return result if self.utf8 else ascii_text(result)

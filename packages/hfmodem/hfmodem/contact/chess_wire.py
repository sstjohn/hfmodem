# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How chess is written between two stations."""
import re

from .chess_game import name, square

#: The chat programs' number for chess, after 1 Tic-Tac-Toe, 2 Connect Four and 3 Battleship.
NUMBER = '4'
#: Who has White: the station that invited, until a first move shows otherwise.
WHITE = 'inviter'
#: How a move is written until the other station's own moves show its way.
FORM = dict(san=False, separator='', upper=False, promotion='q', castling='squares', checks=True)
#: Ways to count the moves in a resume, ours first.
COUNTS = (lambda half: half, lambda half: (half + 1) // 2)

FROM_TO = re.compile(r'[KQRBNP]?([a-h][1-8])\s*([-x:]?)\s*([a-h][1-8])(\s*[=/(]?\s*([QRBN])\)?)?[+#]*', re.I)
PAWN_UPPER = re.compile(r'[A-H][1-8](=?[QRBN])?[+#]*')
PIECE = re.compile(r'([KQRBN])([a-h]?)([1-8]?)[x:-]?([a-h][1-8])[+#]*')
PAWN = re.compile(r'(?:([a-h])[1-8]?[x:]?)?([a-h][1-8])(\s*[=/(]?\s*([QRBNqrbn])\)?)?[+#]*')
CASTLED = re.compile(r'([O0])-?\1(-?\1)?[+#]*', re.I)


def read(position, text):
    """The legal move `text` means in `position`, however it is spelled, or None."""
    text = re.sub(r'\s*e\.?p\.?$', '', text.strip().rstrip('!?').replace('\u2013', '-'))
    text = text[0].lower() + text[1:] if PAWN_UPPER.fullmatch(text) else text
    legal = position.legal_moves()
    kings = [m for m in legal if position.cells[square(m[:2])] in 'Kk']
    if match := CASTLED.fullmatch(text):
        return next((m for m in kings if square(m[2:4]) - square(m[:2]) == (-2 if match[2] else 2)), None)
    if match := FROM_TO.fullmatch(text):
        move, promoted = (match[1] + match[3]).lower(), (match[5] or 'q').lower()
        start, end = square(move[:2]), square(move[2:])
        if position.cells[start] in 'Kk' and position.cells[end] == ('R' if position.turn == 'w' else 'r'):
            move = move[:2] + name(start + (2 if end > start else -2))
            return move if move in kings else None
        return next((m for m in (move, move + promoted) if m in legal), None)
    for spelled in dict.fromkeys((text, text[:1].upper() + text[1:])):
        if match := PIECE.fullmatch(spelled):
            piece, file, rank, end, promoted = *match.groups(), ''
        elif match := PAWN.fullmatch(spelled):
            piece, file, rank, end, promoted = 'P', match[1] or '', '', match[2], (match[4] or 'q').lower()
        else:
            continue
        found = [m for m in legal if m[2:4] == end and position.cells[square(m[:2])].upper() == piece
                 and m[0].startswith(file) and m[1].startswith(rank) and m[4:] in ('', promoted)
                 and (piece != 'P' or file or m[0] == end[0])]
        if len(found) == 1:
            return found[0]


def castles(position, move):
    return position.cells[square(move[:2])] in 'Kk' and abs(square(move[2:4]) - square(move[:2])) == 2


def write(position, move, form):
    """`move` as a station that writes in `form` would send it."""
    form = FORM | form
    if castles(position, move) and (form['san'] or form['castling'] not in ('squares', 'rook')):
        text = position.san(move) if form['san'] else 'O-O' if move[2] == 'g' else 'O-O-O'
        text = text.replace('O', '0') if form['castling'] == '0' else text
    elif form['san']:
        text = position.san(move)
        text = text if form['promotion'].startswith('=') or len(move) < 5 else text.replace('=', '')
    else:
        end = move[2:4]
        if castles(position, move) and form['castling'] == 'rook':
            end = ('h' if move[2] == 'g' else 'a') + move[3]
        text = move[:2] + form['separator'] + end
        text = text.upper() if form['upper'] else text
        if len(move) == 5:
            letter = move[4].upper() if form['promotion'][-1].isupper() else move[4]
            text += form['promotion'][:-1] + letter
    return text if form['checks'] else text.rstrip('+#')


def learn(position, move, text, form):
    """`form` after a station wrote `move` as `text`: what the text shows, over what was known."""
    form, text = dict(form), text.strip()
    if CASTLED.fullmatch(text):
        form['castling'] = '0' if text[0] == '0' else 'O'
    elif match := FROM_TO.fullmatch(text):
        form.update(san=False, separator=match[2] if match[2] == '-' else '', upper=match[1][0].isupper())
        if castles(position, move):
            form['castling'] = 'rook' if match[3][0].lower() in 'ah' else 'squares'
    else:
        form['san'] = True
    if len(move) == 5 and (tail := re.search(r'[1-8]\s*(=?)[/(]?([QRBNqrbn])\)?[+#]*$', text)):
        form['promotion'] = tail[1] + ('Q' if tail[2].isupper() else 'q')
    if form.get('san') and position.san(move)[-1] in '+#':
        form['checks'] = text[-1] in '+#'
    return form

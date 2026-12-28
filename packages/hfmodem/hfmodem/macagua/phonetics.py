# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Spoken-form transcript -> amateur callsigns."""
from difflib import get_close_matches
import re
from hfmodem.contact.calls import CALL

# Old-alphabet words that are also names or everyday speech ("Roger", "how", "David")
# are left out: on air they are far more often words than letters.
_LETTERS = {}
for letters, words in {
    "A": "alpha alfa", "B": "bravo baker boston", "C": "charlie",
    "D": "delta", "E": "echo", "F": "foxtrot fox",
    "G": "golf gulf", "H": "hotel", "I": "india",
    "J": "juliet juliett juliette japan", "K": "kilo king", "L": "lima",
    "M": "mike mic mexico", "N": "november", "O": "oscar",
    "P": "papa", "Q": "quebec", "R": "romeo",
    "S": "sierra sugar", "T": "tango", "U": "uniform",
    "V": "victor", "W": "whiskey whisky", "X": "xray", "Y": "yankee",
    "Z": "zulu",
}.items():
    for w in words.split():
        _LETTERS[w] = letters

_DIGITS = {"zero": "0", "one": "1", "two": "2", "three": "3", "tree": "3", "four": "4",
           "fower": "4", "five": "5", "fife": "5", "six": "6", "seven": "7", "eight": "8",
           "nine": "9", "niner": "9"}

# Single-letter prefixes exist only for these ITU blocks; anything else needs two characters.
_RAW = re.compile(r"[a-z]|[a-z]{1,2}[0-9]{1,2}|[0-9]+|(?=[a-z0-9]*[0-9])[a-z0-9]{3,7}")
_TOKEN = re.compile(r"[a-z0-9]+|[.!?;]")
_GRID = re.compile(r"[A-R]{2}[0-9]{2}(?:[A-X]{2})?")


_WORDS = "|".join(sorted(_LETTERS, key=len, reverse=True))
# "Whiskey9", "K5Tango", "Kilo5TangoMic": spelled words and digits written together.
_GLUED = re.compile(rf"([a-z]{{1,2}}[0-9]+)?((?:{_WORDS}|[0-9]+)*(?:{_WORDS})(?:{_WORDS}|[0-9]+)*)")


def _tokens(text):
    out = []
    for tok in _TOKEN.findall(text.lower().replace("x-ray", "xray")):
        glued = _GLUED.fullmatch(tok)
        if glued:
            out += [glued[1]] * bool(glued[1]) + re.findall(rf"{_WORDS}|[0-9]+", glued[2])
        else:
            out.append(tok)
    return out


def _pieces(text):
    out, tokens = [], _tokens(text)
    for tok in tokens:
        if tok in _LETTERS:
            out.append(_LETTERS[tok])
        elif tok in _DIGITS:
            out.append(_DIGITS[tok])
        elif tok in ("a", "i") or not _RAW.fullmatch(tok):
            out.append(None)
        else:
            out.append(tok.upper())
    return out, tokens


def _locator(pieces, tokens):
    """(start, end, locator) of the first one spelled after the word grid."""
    for i, tok in enumerate(tokens):
        if tok not in ("grid", "locator"):
            continue
        while i < len(pieces) and pieces[i] is None:
            i += 1
        for j in range(min(len(pieces), i + 6), i, -1):
            if all(pieces[i:j]) and _GRID.fullmatch("".join(pieces[i:j])):
                return i, j, "".join(pieces[i:j])
    return None


def locator(text):
    found = _locator(*_pieces(text))
    return found[2] if found else ""


def _ends(p, i):
    """(end, call) for every valid call starting at piece i, shortest first.
    A call already written as one token ("K7L, Whiskey four...") is never extended."""
    if len(p[i]) > 1 and CALL.fullmatch(p[i]):
        return [(i + 1, p[i])]
    out, s = [], ""
    for j in range(i, len(p)):
        if p[j] is None:
            break
        s += p[j]
        if len(s) > 7:
            break
        if CALL.fullmatch(s):
            out.append((j + 1, s))
    return out


def _pick(p, i):
    ends = _ends(p, i)
    for j, s in ends:
        if "".join(x or " " for x in p[j:j + len(s)]).startswith(s):
            return j, s
    return ends[-1] if ends else None


def _cut(p, tokens, j, call):
    """Whether a letter was misheard after the spelled call that ends at j: "Kilo five Tango lake Hotel" is not K5T."""
    if len(p[j - 1]) > 1 or j == len(p) or p[j] is not None:
        return False
    return bool(get_close_matches(tokens[j], _LETTERS, 1, .7)
                or call[-2].isdigit() and tokens[j].isalpha() and j + 1 < len(p) and tokens[j + 1] in _LETTERS)


def callsigns(text):
    """Leftmost-longest calls, preferring the shorter call when it is spoken twice in a row
    and a letter-led call over a digit-led one with the same end ("five nine W9SSJ")."""
    (p, tokens), found = _pieces(text), []
    for at, tok in enumerate(tokens):
        if tok in ("grid", "locator"):      # EM12KX holds the shape of a call, M12KX
            for i in range(at + 1, min(at + 9, len(p))):
                if tokens[i] in (".", "!", "?", ";", "my", "this", "name"):
                    break
                p[i] = None
    i = 0
    while i < len(p):
        best = p[i] and _pick(p, i)
        if not best:
            i += 1
            continue
        nxt = p[i][0].isdigit() and _pick(p, i + 1)
        if nxt and nxt[0] == best[0]:
            i += 1
            continue
        grid = i and p[i - 1] and _GRID.fullmatch(p[i - 1] + best[1])
        if not grid and not _cut(p, tokens, *best):
            found.append(best[1])
        i = best[0]
    return found

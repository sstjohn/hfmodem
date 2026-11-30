# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Wire page boundary regressions, runnable with unittest on macOS."""
import re
import unittest

from hfmodem.bbs.games.terminal import Projection
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.presentation import (Span, Style, StyledText, cell_width, classic_heading,
                                      classic_menu, classic_pages, pages, plain, wire_bytes)

MORE = '\n[BBS MORE | R | Q]'


class WirePagingTests(unittest.TestCase):
    def content(self, rendered):
        return [plain(page.removesuffix(MORE)) for page in rendered]

    def test_projection_keeps_final_prompt_on_one_wire_page(self):
        projection = Projection()
        # Synthetic rows retain the captured lengths and byte-budget trigger.
        lengths = [38, 43, 33, 35, 39, 32, 33, 30, 29, 34, 30, 29, 37]
        lines = [f'Synthetic row {i:02d} '.ljust(length, 'x')
                 for i, length in enumerate(lengths)]
        prompt = 'Fixture input, TestPilot? [12:34] :'
        self.assertEqual(len(prompt), 35)
        lines.append(prompt)
        for byte in '\r\n'.join(lines).encode():
            projection.feed(bytes([byte]))
        text = projection.flush()
        # StreamPump reserves CRLF expansion and its final wire newline.
        rendered = pages(text, Presentation(width=80, height=12, page_bytes=255), continuation=MORE)
        chunks = self.content(rendered)
        self.assertEqual(''.join(chunks), text)
        self.assertEqual([len(chunk.splitlines()) for chunk in chunks], [6, 7, 1])
        self.assertTrue(all(chunk.endswith('\n') for chunk in chunks))
        self.assertEqual(sum(prompt in chunk for chunk in chunks), 1)
        for page in rendered:
            self.assertLessEqual(len((page+'\n').replace('\n','\r\n').encode()), 512)

    def test_fitting_line_moves_intact_past_remaining_byte_budget(self):
        text = 'previous line with some padding\nFixture input, TestPilot?\n'
        rendered = pages(text, Presentation(page_bytes=64), continuation=MORE)
        self.assertEqual(self.content(rendered), text.splitlines(keepends=True))
        self.assertTrue(all(len(page.encode()) <= 64 for page in rendered))

    def test_same_style_across_ten_lines_stays_within_colour_allowance(self):
        text = 'red line\n' * 10
        doc = StyledText([Span(text, Style(31))])
        rendered = pages(doc, Presentation('ansi16', ansi_capable=True))
        self.assertEqual(len(rendered), 1)
        self.assertEqual(plain(rendered[0]), text)
        colour_bytes = len(rendered[0].encode()) - len(text.encode())
        self.assertEqual(colour_bytes, 11)
        self.assertLessEqual(colour_bytes, 48)

    def test_style_is_reestablished_after_byte_and_height_page_boundaries(self):
        text = 'red line\n' * 10
        doc = StyledText([Span(text, Style(31))])
        for height, byte_limit in ((20, 64), (8, 600)):
            with self.subTest(height=height, byte_limit=byte_limit):
                rendered = pages(doc, Presentation('ansi16', height=height,
                                                  page_bytes=byte_limit, ansi_capable=True),
                                 continuation=MORE)
                self.assertGreater(len(rendered), 1)
                self.assertEqual(''.join(self.content(rendered)), text)
                for page in rendered:
                    self.assertTrue(page.startswith('\x1b[0;31m'))
                    self.assertEqual(page.count('\x1b[0;31m'), 1)
                    self.assertTrue(page.removesuffix(MORE).endswith('\x1b[0m'))
                    self.assertLessEqual(len(page.encode()), byte_limit)

    def test_oversized_line_splits_at_words_and_preserves_text(self):
        text = 'alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo\n'
        rendered = pages(text, Presentation(width=160, page_bytes=64), continuation=MORE)
        chunks = self.content(rendered)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(''.join(chunks), text)
        self.assertTrue(all(chunk.endswith(' ') for chunk in chunks[:-1]))
        self.assertTrue(all(len(page.encode()) <= 64 for page in rendered))

    def test_classic_wire_budget_moves_utf8_line_intact_with_its_style(self):
        lines = ['é' * 12 + '\n', '界' * 8 + '\n']
        doc = StyledText([Span(lines[0], Style(31)), Span(lines[1], Style(32))])
        rendered = pages(doc, Presentation('ansi16', page_bytes=64, ansi_capable=True),
                         continuation=MORE, crlf=True, sgr_budget=48)
        self.assertEqual(self.content(rendered), lines)
        for page, colour in zip(rendered, (31, 32)):
            self.assertTrue(page.startswith(f'\x1b[0;{colour}m'))
            self.assertTrue(page.removesuffix(MORE).endswith('\x1b[0m'))
            self.assertLessEqual(wire_bytes(page), 64)

    def test_colour_allowance_resets_after_a_whole_line_moves_to_next_page(self):
        first, second = 'RG' * 10 + '\n', 'red line ' * 5 + '\n'
        doc = StyledText([Span(char, Style(31 + i % 2)) for i, char in enumerate(first)])
        doc.spans.append(Span(second, Style(31)))
        rendered = pages(doc, Presentation('ansi16', page_bytes=128, ansi_capable=True),
                         continuation=MORE, crlf=True, sgr_budget=48)
        self.assertEqual(self.content(rendered), [first, second])
        self.assertTrue(rendered[1].startswith('\x1b[0;31m'))
        self.assertEqual(rendered[1].count('\x1b[0;31m'), 1)
        for page in rendered:
            self.assertLessEqual(wire_bytes(page), 128)
            self.assertLessEqual(sum(len(s) for s in re.findall(r'\x1b\[[0-9;]*m', page)), 48)

    def test_classic_oversized_styled_line_restarts_colour_allowance_per_page(self):
        text = '界é' * 50 + '\n'
        doc = StyledText([Span(char, Style(31 + i % 2)) for i, char in enumerate(text)])
        rendered = pages(doc, Presentation('ansi16', width=160, page_bytes=64,
                                          ansi_capable=True),
                         continuation=MORE, crlf=True, sgr_budget=48)
        self.assertGreater(len(rendered), 1)
        self.assertEqual(''.join(self.content(rendered)), text)
        for page in rendered:
            self.assertTrue(page.startswith('\x1b['))
            self.assertTrue(page.removesuffix(MORE).endswith('\x1b[0m'))
            self.assertLessEqual(wire_bytes(page), 64)
            self.assertLessEqual(sum(len(s) for s in re.findall(r'\x1b\[[0-9;]*m', page)), 48)

    def test_small_classic_main_menu_keeps_all_labels_within_screen_budget(self):
        presentation = Presentation('ansi16', width=20, height=8, page_bytes=64,
                                    ansi_capable=True)
        text = classic_menu('main', title='T' * 20, left='1440 min',
                            presentation=presentation)
        rendered = classic_pages(classic_heading(text, colour=True), presentation)
        self.assertLessEqual(sum(map(wire_bytes, rendered)), 320)
        visible = ''.join(self.content(rendered)).replace('\n', '')
        for key, label in (('D', 'Doors'), ('M', 'Conferences'), ('B', 'Bulletins'),
                           ('F', 'Files'), ('N', 'News'), ('T', 'Time left'),
                           ('P', 'Prefs'), ('?', 'Help'), ('G', 'Goodbye')):
            self.assertIn(f'[{key}]', visible)
            self.assertIn(label, visible)

    def test_utf8_styles_resets_and_suffix_fit_even_without_word_boundaries(self):
        for mode in ('plain', 'ansi16'):
            with self.subTest(mode=mode):
                # Each character changes style; reopened styles count too.
                text = '界é'*50+'\n'
                doc = StyledText([Span(c, Style(31+i%2)) for i,c in enumerate(text)])
                rendered = pages(doc, Presentation(mode, width=160, page_bytes=64,
                                                  ansi_capable=mode=='ansi16'), continuation=MORE)
                self.assertEqual(''.join(self.content(rendered)), text)
                self.assertTrue(all(len(page.encode()) <= 64 for page in rendered))
                if mode=='ansi16':
                    self.assertTrue(all(page.startswith('\x1b[') for page in rendered))
                    self.assertTrue(all(page.removesuffix(MORE).endswith('\x1b[0m') for page in rendered))

    def test_width_wrap_prefers_words_and_height_pages_keep_lines(self):
        text = ('one two three four five six seven eight\n')*8
        rendered = pages(text, Presentation(width=20, height=8, page_bytes=600), continuation=MORE)
        chunks = self.content(rendered)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.endswith('\n'))
            self.assertLessEqual(len(chunk.splitlines()), 5)
            for line in chunk.splitlines():
                self.assertLessEqual(sum(map(cell_width, line)), 20)
                self.assertTrue(all(word in text.split() for word in line.split()))


if __name__ == '__main__':
    unittest.main()

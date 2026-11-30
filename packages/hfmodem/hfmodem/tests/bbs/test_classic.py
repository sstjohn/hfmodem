# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
import re

import pytest

from hfmodem.bbs.config import BBSConfig, Limits
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.presentation import (classic_heading, classic_logon, classic_menu,
                                      classic_pages, classic_title, pages)
from hfmodem.bbs.store import Store
from hfmodem.contact.bbs import HostCatalog
from hfmodem.tests.bbs.test_core import Clock, Game, settle


def wire(text):
    return (text.replace('\n', '\r\n') + '\r\n').encode('utf-8')


def collect(core, sid):
    result = []
    for _ in range(400):
        settle(core)
        if core.session.paused:
            assert core.input(sid, f'more-{len(core.session.input_ids)}', '')
        events = core.poll(sid)
        if not events:
            return result
        event = events[0]
        result.append(event.farewell or event.text)
        assert core.output_done(sid, event.output_id)
    pytest.fail('Classic display did not finish')


def command(core, sid, text):
    assert core.input(sid, f'command-{len(core.session.input_ids)}', text)
    return collect(core, sid)


@pytest.fixture
def classic(tmp_path):
    clock = Clock()
    config = BBSConfig(state_root=tmp_path, title='Radio Board', sysop='W9SSJ', news='Board news.',
                       aliases={'W9ALT': 'K1ABC'},
                       message_areas={'general': 'General discussion', 'radio': 'Radio'})
    with Store(tmp_path) as store:
        store.set_preferences(store.player('K1ABC').id, expert=False)
        core = BBSCore(config, store, games={'adventure': Game}, clock=clock, utcnow=clock.utc)
        yield core, clock, store
        core.shutdown()
        settle(core)
        core.shutdown()


@pytest.mark.parametrize('page_bytes', [512, 255])
@pytest.mark.parametrize('colour', [False, True])
def test_logon_is_explicit_bounded_and_not_a_news_dump(classic, page_bytes, colour):
    core, _, store = classic
    store.set_preferences(store.player('K1ABC').id, pause=False)
    core.config = replace(core.config, news='Long news. ' * 1000)
    sid = core.open('W9ALT-3', Presentation(mode='ansi16' if colour else 'plain',
                    width=72, height=12, page_bytes=page_bytes, ansi_capable=colour))
    settle(core)
    event = core.poll(sid)[0]
    assert event.text.startswith('\x1b[0;36mRadio Board' if colour else 'Radio Board')
    assert event.more
    core.output_done(sid, event.output_id)
    assert core.session.paused  # Logon always asks, even with automatic paging selected.
    assert core.poll(sid) == []
    remaining = command(core, sid, '')
    logon = [event.text, *remaining[:-1]]
    main = remaining[-1]
    welcome = '\n'.join(logon)
    assert 'Welcome, K1ABC.' in welcome
    assert 'Sysop: W9SSJ' in welcome
    assert 'Connection: 60 min left' in welcome
    assert 'Doors today: 60 min left' in welcome
    assert 'Bulletins / News:' in welcome and 'N for full news' in welcome
    assert 'Long news.' in welcome and '...' in welcome
    assert sum(len(wire(text)) for text in logon) <= 448
    assert 'Main: (60 min left)' in main
    assert len(wire(main)) <= 320
    assert sum(len(wire(text)) for text in [*logon, main]) <= 768
    for text in [*logon, main]:
        assert len(wire(text)) <= page_bytes
        escapes = re.findall(r'\x1b\[[0-9;]*m', text)
        assert sum(len(value) for value in escapes) <= 48
        assert '\x1b[2J' not in text
        if not colour:
            assert not escapes


def test_classic_logon_preserves_configured_sysop_and_news(classic):
    core, _, _ = classic
    sid = core.open('K1ABC', Presentation(width=72, height=12, page_bytes=512))
    logon = collect(core, sid)
    assert 'Sysop: W9SSJ' in logon[0]
    assert 'Bulletins / News: B texts; N for full news\nBoard news.' in logon[0]
    assert sum(len(wire(text)) for text in logon[:-1]) <= 448
    assert len(wire(logon[-1])) <= 320
    assert sum(len(wire(text)) for text in logon) <= 768


def test_classic_news_limits_sgr_bytes_without_losing_text(classic):
    core, _, _ = classic
    core.config = replace(core.config, news='\x1b[31mR\x1b[32mG' * 10)
    sid = core.open('K1ABC', Presentation('ansi16', ansi_capable=True,
                    width=72, height=12, page_bytes=255))
    collect(core, sid)
    news = command(core, sid, 'N')
    assert ''.join(re.sub(r'\x1b\[[0-9;]*m', '', page) for page in news) == 'RG' * 10
    assert any('\x1b[' in page for page in news)
    for page in news:
        assert sum(len(s.encode('utf-8')) for s in re.findall(r'\x1b\[[0-9;]*m', page)) <= 48
        assert len(wire(page)) <= 255
        assert page.endswith('\x1b[0m')


@pytest.mark.parametrize('pause', [False, True])
def test_classic_sgr_budget_restarts_on_each_page(pause):
    presentation = Presentation('ansi16', ansi_capable=True,
                                width=72, height=12, page_bytes=64)
    rendered = classic_pages('\x1b[31mR\x1b[32mG' * 100, presentation, pause=pause)
    assert len(rendered) > 1
    visible = []
    for page in rendered:
        assert sum(len(s) for s in re.findall(r'\x1b\[[0-9;]*m', page)) <= 48
        assert len(wire(page)) <= 64
        assert page.startswith('\x1b[')
        body = page.removesuffix('\n[BBS MORE | R | Q]')
        assert body.endswith('\x1b[0m')
        visible.append(re.sub(r'\x1b\[[0-9;]*m', '', body))
    # Visible lines wrap at 72 columns before they split across wire pages.
    assert ''.join(visible) == '\n'.join(['RG' * 36, 'RG' * 36, 'RG' * 28])


def test_menus_persist_across_core_sessions_and_entrances(tmp_path):
    config = BBSConfig(state_root=tmp_path, aliases={'W9ALT': 'K1ABC'})
    for first in (True, False):
        with Store(tmp_path) as store:
            core = BBSCore(config, store)
            try:
                sid = core.open('K1ABC-1', mode='varac')
                output = collect(core, sid)
                if first:
                    assert output == ['BBS\nMain: D doors; ? help']
                    command(core, sid, 'MENUS ON')
                else:
                    assert output[0].startswith('BBS\n')
                player_id = core.session.player.id
                assert not store.preferences(player_id)['expert']
                core.close(sid)
                settle(core)
                sid = core.open('W9ALT-2', mode='ptc')
                output = collect(core, sid)
                assert core.session.player.id == player_id
                assert 'Welcome, K1ABC.' in output[0]
                assert 'Main:' in output[-1]
                assert core.session.presentation.mode == 'plain'
            finally:
                core.shutdown()
                settle(core)
                core.shutdown()


def test_hotkeys_time_left_back_and_goodbye(classic):
    core, clock, _ = classic
    sid = core.open('K1ABC', Presentation(width=72, height=12, page_bytes=512))
    collect(core, sid)
    clock.now = 120
    main = command(core, sid, '?')
    assert len(main) == 1 and len(wire(main[0])) <= 320
    for key in 'DMBFNTP?G':
        assert f'[{key}]' in main[0]
    doors = command(core, sid, 'D')
    assert len(doors) == 1 and len(wire(doors[0])) <= 256
    assert '[1] adventure' in doors[0]
    assert 'Door: (58 min left)' in doors[0]
    assert 'Doors today: 60 min left' in doors[0]
    assert 'Main:' in '\n'.join(command(core, sid, 'Q'))
    areas = '\n'.join(command(core, sid, 'M'))
    assert 'Conferences' in areas and 'general General discussion' in areas and 'radio Radio' in areas
    assert 'Main:' in '\n'.join(command(core, sid, 'Q'))
    for key, heading in [('B', 'Bulletins'), ('F', 'Files')]:
        assert heading in '\n'.join(command(core, sid, key))
        command(core, sid, 'Q')
    assert command(core, sid, 'N') == ['Board news.']
    assert 'Connection: 58 min left' in '\n'.join(command(core, sid, 'T'))
    assert 'Preferences' in '\n'.join(command(core, sid, 'P'))
    command(core, sid, 'Q')
    goodbye = command(core, sid, 'G')
    assert goodbye == ['Goodbye, K1ABC.\nSession: 2 min; doors: 0 sec.\n73.']
    assert len(wire(goodbye[0])) <= 128


def test_long_indexes_page_with_repeat_and_no_automatic_redraw(classic, tmp_path):
    core, _, _ = classic
    exports = tmp_path / 'exports'
    exports.mkdir()
    for number in range(40):
        (exports / f'bulletin-{number:02}.txt').write_text(f'Curated text {number}.')
    catalog = HostCatalog()
    catalog.enable(exports)
    core.catalog = catalog
    core.config = replace(core.config, message_areas={f'area{n}': f'Conference {n}' for n in range(32)})
    core.message_ui.reload()
    try:
        sid = core.open('K1ABC', Presentation(width=72, height=12, page_bytes=512))
        collect(core, sid)
        for key in ('B', 'F', 'M'):
            assert core.input(sid, f'index-{key}', key)
            settle(core)
            first = core.poll(sid)[0]
            assert first.more and first.text.endswith('[BBS MORE | R | Q]')
            assert len(wire(first.text)) <= 384
            core.output_done(sid, first.output_id)
            assert core.session.paused and core.poll(sid) == []
            assert core.input(sid, f'repeat-{key}', 'R')
            repeated = core.poll(sid)[0]
            assert repeated.text == first.text
            core.output_done(sid, repeated.output_id)
            rest = collect(core, sid)
            assert rest and all(len(wire(text)) <= 384 for text in rest)
            if key in ('B', 'F'):
                assert 'Curated text' in '\n'.join(command(core, sid, 'READ 1'))
            command(core, sid, 'Q')
    finally:
        catalog.close()


def test_goodbye_summarizes_door_occupancy(classic):
    core, clock, _ = classic
    sid = core.open('K1ABC')
    collect(core, sid)
    command(core, sid, 'PLAY adventure')
    for elapsed in range(5, 31, 5):
        clock.now = elapsed
        settle(core)
    command(core, sid, 'BBS MENU')
    command(core, sid, 'BBS CONFIRM')
    goodbye = command(core, sid, 'G')
    assert 'Session: 30 sec; doors: 30 sec.' in goodbye[0]
    assert len(wire(goodbye[0])) <= 128


@pytest.mark.parametrize('colour', [False, True])
def test_long_doors_and_public_text_budgets(classic, colour):
    core, _, _ = classic
    core.games = {f'adventure{n}': Game for n in range(40)}
    core.config = replace(core.config, news='A long news line.\n' * 100)
    sid = core.open('K1ABC', Presentation(mode='ansi16' if colour else 'plain',
                    width=72, height=12, page_bytes=512, ansi_capable=colour))
    collect(core, sid)
    assert core.input(sid, 'doors', 'D')
    doors = []
    for number in range(100):
        settle(core)
        event = core.poll(sid)[0]
        doors.append(event.text)
        assert core.output_done(sid, event.output_id)
        if not event.more:
            break
        assert core.session.paused and core.poll(sid) == []
        assert core.input(sid, f'doors-more-{number}', 'BBS MORE')
    else:
        pytest.fail('Doors list did not finish')
    assert len(doors) > 1
    assert all(len(wire(text)) <= 256 for text in doors)
    visible = '\n'.join(doors)
    for number in range(40):
        assert re.search(rf'\[{number + 1}\] adventure{number}(?!\d)', visible)
    assert all(text.endswith('[BBS MORE | R | Q]') for text in doors[:-1])
    assert 'Doors today: 60 min left' in doors[0]
    assert 'Door: (60 min left)' in doors[-1]
    assert all(sum(len(s) for s in re.findall(r'\x1b\[[0-9;]*m', text)) <= 48 for text in doors)
    command(core, sid, 'Q')
    news = command(core, sid, 'N')
    assert len(news) > 1 and all(len(wire(text)) <= 512 for text in news)


def test_classic_title_is_short_and_has_a_neutral_fallback(classic):
    core, _, _ = classic
    core.config = replace(core.config, title='')
    sid = core.open('K1ABC', Presentation(width=72, height=12, page_bytes=512))
    logon = collect(core, sid)
    assert logon[0].startswith('BBS\n')
    core.close(sid)
    settle(core)
    core.config = replace(core.config, title='Board ' * 100)
    sid = core.open('K1ABC', Presentation(width=72, height=12, page_bytes=512))
    logon = collect(core, sid)
    assert len(logon[0].split('\n')[0].encode()) <= 20
    assert logon[0].split('\n')[0] == logon[-1].split('\n')[0]
    assert sum(len(wire(text)) for text in logon) <= 768


def test_logon_repeat_help_and_skip_keep_main_available(classic):
    core, _, store = classic
    store.set_preferences(store.player('K1ABC').id, pause=False)
    sid = core.open('K1ABC', Presentation(width=72, height=12, page_bytes=512))
    settle(core)
    first = core.poll(sid)[0]
    core.output_done(sid, first.output_id)
    assert core.input(sid, 'help', '?')
    help_page = core.poll(sid)[0]
    core.output_done(sid, help_page.output_id)
    assert core.session.paused
    assert core.input(sid, 'repeat', 'R')
    repeated = core.poll(sid)[0]
    assert repeated.text == first.text
    core.output_done(sid, repeated.output_id)
    main = command(core, sid, 'Q')
    assert len(main) == 1 and 'Main:' in main[0]
    assert 'Door:' in '\n'.join(command(core, sid, 'D'))


@pytest.mark.parametrize('colour', [False, True])
@pytest.mark.parametrize('continuation', ['', '\n[BBS MORE | R | Q]'])
def test_classic_pager_counts_exact_crlf_wire_bytes(colour, continuation):
    presentation = Presentation(mode='ansi16' if colour else 'plain',
        ansi_capable=colour, width=72, height=12, page_bytes=64)
    text = ('\x1b[36m' if colour else '') + 'é' * 200
    rendered = pages(text, presentation, continuation=continuation, crlf=True)
    assert len(rendered) > 1
    for page in rendered:
        encoded = wire(page)
        assert encoded.endswith(b'\r\n')
        assert len(encoded) <= presentation.page_bytes
    first = wire(rendered[0])
    # A further two-byte character would cross the exact wire ceiling.
    assert len(first) + len('é'.encode('utf-8')) > presentation.page_bytes


def test_classic_pager_counts_embedded_and_final_crlf():
    presentation = Presentation(width=72, height=12, page_bytes=64)
    rendered = pages('x' * 30 + '\n' + 'y' * 30 + 'z', presentation, crlf=True)
    # Move the fitting second line intact; each page also has its final CRLF.
    assert [wire(page) for page in rendered] == [
        b'x' * 30 + b'\r\n\r\n', b'y' * 30 + b'z\r\n']


@pytest.mark.parametrize('mode', ['plain', 'ansi16'])
@pytest.mark.parametrize('page_bytes', [64, 127, 255, 512, 32768])
@pytest.mark.parametrize('width,height', [(20, 8), (20, 9), (72, 12), (160, 100)])
@pytest.mark.parametrize('pause', [False, True])
def test_classic_totals_include_all_pages_markers_and_colour(mode, page_bytes, width, height, pause):
    presentation = Presentation(mode=mode, ansi_capable=True, width=width,
                                height=height, page_bytes=page_bytes)

    def render(text, budget, force=False, per_page=False):
        result = classic_pages(classic_heading(text, colour=mode == 'ansi16'),
            replace(presentation, page_bytes=min(page_bytes, budget)), pause=pause, force=force)
        assert all(len(wire(page)) <= page_bytes for page in result)
        if per_page:
            assert all(len(wire(page)) <= budget for page in result)
        else:
            assert sum(len(wire(page)) for page in result) <= budget
        return result

    for title in ('T' * 64, '界é' * 32):
        assert len(classic_title(title).encode()) <= 20
        logon = render(classic_logon(title=title, callsign='A' * 32, sysop='界' * 1000,
            news='Long news. 界é' * 1000, left='1440 min', allowance='1440 min',
            presentation=presentation), 448, True)
        main = render(classic_menu('main', title=title, left='1440 min',
            presentation=presentation, pause=pause), 320)
        doors = render(classic_menu('doors', games=['界' * 64] * 40, left='1440 min',
            allowance='1440 min', presentation=presentation, pause=pause), 256, per_page=True)
        assert sum(len(wire(page)) for page in logon + main) <= 768
        visible = ''.join(re.sub(r'\x1b\[[0-9;]*m|\n\[BBS MORE \| R \| Q\]', '', page)
                          for page in logon)
        visible = visible.replace('\n', '')
        assert '...' in visible
        assert 'full news' in visible
        assert doors


@pytest.mark.parametrize('page_bytes', [64, 127])
@pytest.mark.parametrize('mode', ['plain', 'ansi16'])
def test_review_769_byte_logon_and_smallest_page_totals(classic, page_bytes, mode):
    core, _, _ = classic
    core.reload_policy(replace(core.config, title='T' * 64, news='Long news. ' * 1000,
        limits=Limits(connection_seconds=86400, door_seconds_per_day=86400)))
    sid = core.open('K1ABC', Presentation(mode=mode, ansi_capable=True,
                    width=20, height=9, page_bytes=page_bytes))
    logon = collect(core, sid)
    assert sum(len(wire(page)) for page in logon) <= 768
    main = command(core, sid, '?')
    assert sum(len(wire(page)) for page in main) <= 320
    doors = command(core, sid, 'D')
    assert all(len(wire(page)) <= 256 for page in doors)
    goodbye = command(core, sid, 'G')
    assert sum(len(wire(page)) for page in goodbye) <= 128


@pytest.mark.parametrize('command_text,reason', [('EXIT', 'exit'), ('G', 'goodbye')])
def test_classic_close_keeps_reason_and_separate_summary(classic, command_text, reason):
    core, _, _ = classic
    sid = core.open('K1ABC')
    collect(core, sid)
    assert core.input(sid, 'leave', command_text)
    event = core.poll(sid)[0]
    assert event.text == reason
    assert event.farewell == 'Goodbye, K1ABC.\nSession: 0 sec; doors: 0 sec.\n73.'

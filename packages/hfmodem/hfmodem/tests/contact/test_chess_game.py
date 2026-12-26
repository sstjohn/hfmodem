# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
import sys

import pytest

from hfmodem.contact.chess_game import Game, Games, Position, START


def perft(position, depth):
    return 1 if not depth else sum(perft(position._push(m), depth-1) for m in position.legal_moves())


def test_start_position_and_independent_perft_counts():
    position = Position.from_fen()
    assert position.fen() == START
    assert [perft(position, d) for d in (1, 2, 3)] == [20, 400, 8902]
    kiwipete = Position.from_fen('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1')
    assert perft(kiwipete, 1) == 48
    assert perft(kiwipete, 2) == 2039


def test_castling_en_passant_promotion_and_self_check():
    position = Position.from_fen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
    assert position.push('O-O').cells[5:8] == ('R', 'K', '.')
    assert position.push('O-O-O').cells[0:5] == ('.', '.', 'K', 'R', '.')
    position = Position.from_fen('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2')
    assert position.push('exd6').cells[35] == '.'
    pinned = Position.from_fen('4k3/8/8/r4pPK/8/8/8/8 w - f6 0 1')
    assert 'g5f6' not in pinned.legal_moves()
    promotion = Position.from_fen('7k/P7/8/8/8/8/8/7K w - - 0 1')
    assert {m for m in promotion.legal_moves() if m.startswith('a7')} == {'a7a8q', 'a7a8r', 'a7a8b', 'a7a8n'}
    assert promotion.push('a8=N').cells[56] == 'N'
    with pytest.raises(ValueError):
        promotion.push('a8')
    attacked = Position.from_fen('4kr2/8/8/8/8/8/8/4K2R w K - 0 1')
    assert 'e1g1' not in attacked.legal_moves()


def test_mate_stalemate_and_illegal_received_move_are_atomic():
    game = Game('White', 'Black')
    for ply, move in enumerate(('f3', 'e5', 'g4', 'Qh4#')):
        game.move(move, expected_ply=ply, delivery='received')
    assert game.result == '0-1'
    before = game.pgn()
    with pytest.raises(ValueError):
        game.move('e4', expected_ply=4)
    assert game.pgn() == before
    assert Position.from_fen('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1').result() == '1/2-1/2'
    game = Game('a', 'b')
    with pytest.raises(ValueError):
        game.move('e5', expected_ply=0, delivery='received')
    assert game.position.fen() == START and game.moves == []


def test_days_later_persistence_pgn_and_uncertain_delivery(tmp_path):
    game = Game('W9SSJ', 'K7QB')
    game.move('e4', expected_ply=0, delivery='pending')
    game.delivery(1, 'unknown')
    store = Games(tmp_path)
    store.save(game)
    restored = store.load(game.id)
    assert restored.position == game.position
    assert restored.moves == game.moves
    with pytest.raises(ValueError, match='reconciliation'):
        restored.move('e5', expected_ply=1)
    with pytest.raises(ValueError):
        restored.delivery(1, 'acknowledged')
    with pytest.raises(ValueError):
        restored.reconcile([])
    restored.reconcile(['e2e4'])
    restored.move('e5', expected_ply=1, delivery='received')
    restored.move('Nf3', expected_ply=2)
    store.save(restored)
    pgn = (tmp_path / (game.id + '.pgn')).read_text()
    imported = Game.from_pgn(pgn)
    assert imported.pgn() == pgn and imported.position == restored.position
    assert '8 r n b q k b n r' in imported.position.board()
    path = tmp_path / (game.id + '.json')
    record = json.loads(path.read_text())
    record['fen'] = START
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='mismatch'):
        store.load(game.id)


def test_custom_start_black_to_move_and_pgn_escaping():
    game = Game('A "name"', 'B\\name', initial='4k3/8/8/8/8/8/P7/4K3 b - - 0 12')
    game.move('Kd7', expected_ply=0)
    assert '12... Kd7' in game.pgn()
    assert Game.from_pgn(game.pgn()).pgn() == game.pgn()


def test_optional_runtime_engine_is_validated_and_reaped(tmp_path):
    from hfmodem.contact.chess_engine import suggest
    engine = tmp_path / 'engine'
    engine.write_text('#!/usr/bin/env python3\nimport sys\nfor line in sys.stdin:\n'
                      ' if line.strip() == "uci": print("uciok", flush=True)\n'
                      ' elif line.strip() == "isready": print("readyok", flush=True)\n'
                      ' elif line.startswith("go"): print("bestmove e2e4", flush=True)\n'
                      ' elif line.strip() == "quit": break\n')
    engine.chmod(0o755)
    assert suggest(Position.from_fen(), sys.executable, arguments=(str(engine),)) == 'e2e4'
    engine.write_text(engine.read_text().replace('bestmove e2e4', 'bestmove e2e5'))
    with pytest.raises(ValueError, match='illegal'):
        suggest(Position.from_fen(), sys.executable, arguments=(str(engine),))


def test_chess_entry_and_board_are_offline_and_preserve_chat_draft(tmp_path):
    from hfmodem.contact import chat_state as s
    from hfmodem.contact.game_desk import GameDesk
    from hfmodem.tests.contact.test_chat_outcomes import adapter, execute
    desk, port, _ = adapter(connected=True)
    se = desk.session
    se.mailbox.root, se.games = tmp_path, GameDesk(se, tmp_path / 'games')
    execute(port, s.VMailCompose('subject'))
    draft = port.project().application.draft
    before = desk.sent, desk.texts, list(desk.tunes)
    _, result = execute(port, s.ChessCommand('new W9SSJ K7QB'))
    assert result.state == 'done'
    ident = next((tmp_path / 'chess').glob('*.json')).stem
    assert execute(port, s.ChessCommand(f'move {ident} e4'))[1].state == 'done'
    assert 'a b c d e f g h' in execute(port, s.ChessCommand(f'board {ident}'))[1].result.text
    assert port.project().application.draft == draft
    assert (desk.sent, desk.texts, desk.tunes) == before
    desk.do(f'/chess pgn {ident}')
    assert '1. e4 *' in desk.said[-1]


def test_draw_claim_repetition_automatic_result_and_resignation_persist(tmp_path):
    game = Game('White', 'Black')
    with pytest.raises(ValueError, match='draw claim'):
        game.claim_draw()
    for move in ('Nf3', 'Nf6', 'Ng1', 'Ng8') * 2:
        game.move(move, expected_ply=len(game.moves))
    game.claim_draw()
    assert game.result == '1/2-1/2'
    store = Games(tmp_path)
    store.save(game)
    assert store.load(game.id).pgn() == game.pgn()
    automatic = Game('White', 'Black')
    for move in ('Nf3', 'Nf6', 'Ng1', 'Ng8') * 4:
        automatic.move(move, expected_ply=len(automatic.moves))
    assert automatic.result == '1/2-1/2'
    resigned = Game('White', 'Black')
    resigned.resign('white')
    store.save(resigned)
    assert store.load(resigned.id).result == '0-1'
    assert Game.from_pgn(resigned.pgn()).result == '0-1'
    with pytest.raises(ValueError, match='after its result'):
        Game.from_pgn(resigned.pgn() + 'e4')


@pytest.mark.parametrize('initial,move', (
    ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'O-O-O'),
    ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2', 'exd6'),
    ('7k/P7/8/8/8/8/8/7K w - - 0 1', 'a8=N'),
))
def test_special_move_pgn_roundtrip(initial, move):
    game = Game('White', 'Black', initial=initial)
    game.move(move, expected_ply=0)
    assert Game.from_pgn(game.pgn()).position == game.position
    assert Game.from_pgn(game.pgn()).pgn() == game.pgn()

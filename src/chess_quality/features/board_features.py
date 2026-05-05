from __future__ import annotations

import chess


PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
}


def _material(board: chess.Board, color: chess.Color, include_pawns: bool = True) -> int:
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        if not include_pawns and piece_type == chess.PAWN:
            continue
        total += len(board.pieces(piece_type, color)) * value
    return total


def _count_piece_states(board: chess.Board, owner: chess.Color, attacker: chess.Color) -> tuple[int, int, int]:
    attacked = 0
    undefended = 0
    hanging = 0
    for square, piece in board.piece_map().items():
        if piece.color != owner or piece.piece_type == chess.KING:
            continue
        is_attacked = board.is_attacked_by(attacker, square)
        is_defended = board.is_attacked_by(owner, square)
        if is_attacked:
            attacked += 1
        if not is_defended:
            undefended += 1
        if is_attacked and not is_defended:
            hanging += 1
    return attacked, undefended, hanging


def _king_ring_attack_count(board: chess.Board, king_color: chess.Color, attacker: chess.Color) -> int:
    king_square = board.king(king_color)
    if king_square is None:
        return 0
    ring = chess.BB_KING_ATTACKS[king_square]
    count = 0
    for square in chess.SquareSet(ring):
        if board.is_attacked_by(attacker, square):
            count += 1
    return count


def _count_passed_pawns(board: chess.Board, color: chess.Color) -> int:
    count = 0
    direction = 1 if color == chess.WHITE else -1
    enemy = not color
    enemy_pawns = board.pieces(chess.PAWN, enemy)

    for square in board.pieces(chess.PAWN, color):
        file_idx = chess.square_file(square)
        rank_idx = chess.square_rank(square)
        is_passed = True
        for enemy_square in enemy_pawns:
            enemy_file = chess.square_file(enemy_square)
            enemy_rank = chess.square_rank(enemy_square)
            if abs(enemy_file - file_idx) > 1:
                continue
            if direction == 1 and enemy_rank > rank_idx:
                is_passed = False
                break
            if direction == -1 and enemy_rank < rank_idx:
                is_passed = False
                break
        if is_passed:
            count += 1
    return count


def compute_board_features(board: chess.Board) -> dict:
    own = board.turn
    opp = not own
    legal_moves = list(board.legal_moves)
    captures_count = sum(1 for move in legal_moves if board.is_capture(move))
    checking_moves_count = sum(1 for move in legal_moves if board.gives_check(move))

    own_attacked, own_undefended, own_hanging = _count_piece_states(board, own, opp)
    opp_attacked, opp_undefended, opp_hanging = _count_piece_states(board, opp, own)

    return {
        "legal_moves_count": len(legal_moves),
        "captures_count": captures_count,
        "checks_count": checking_moves_count,
        "checking_moves_count": checking_moves_count,
        "in_check": board.is_check(),
        "material_balance_cp_like": _material(board, own) - _material(board, opp),
        "non_pawn_material_own": _material(board, own, include_pawns=False),
        "non_pawn_material_opp": _material(board, opp, include_pawns=False),
        "own_hanging_pieces_count": own_hanging,
        "opp_hanging_pieces_count": opp_hanging,
        "own_undefended_pieces_count": own_undefended,
        "opp_undefended_pieces_count": opp_undefended,
        "own_attacked_pieces_count": own_attacked,
        "opp_attacked_pieces_count": opp_attacked,
        "king_ring_attacks_own": _king_ring_attack_count(board, own, opp),
        "king_ring_attacks_opp": _king_ring_attack_count(board, opp, own),
        "passed_pawns_own": _count_passed_pawns(board, own),
        "passed_pawns_opp": _count_passed_pawns(board, opp),
    }

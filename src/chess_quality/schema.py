
CANDIDATE_COLUMNS = [
    "game_id",
    "source_file",
    "event",
    "site",
    "utc_date",
    "white_player",
    "black_player",
    "white_rating",
    "black_rating",
    "player_color",
    "player_rating",
    "player_rating_bucket",
    "opponent_rating",
    "rating_diff",
    "time_control_raw",
    "speed",
    "initial_time_secs",
    "increment_secs",
    "time_left_secs",
    "time_left_ratio",
    "time_spent_prev_move_secs",
    "clock_available",
    "game_result",
    "termination",
    "ply",
    "move_number",
    "phase",
    "fen_before",
    "played_move_uci",
    "side_to_move",
]

FEATURE_COLUMNS = [
    "legal_moves_count",
    "captures_count",
    "checks_count",
    "checking_moves_count",
    "in_check",
    "material_balance_cp_like",
    "non_pawn_material_own",
    "non_pawn_material_opp",
    "own_hanging_pieces_count",
    "opp_hanging_pieces_count",
    "own_undefended_pieces_count",
    "opp_undefended_pieces_count",
    "own_attacked_pieces_count",
    "opp_attacked_pieces_count",
    "king_ring_attacks_own",
    "king_ring_attacks_opp",
    "passed_pawns_own",
    "passed_pawns_opp",
]

PREMOVE_ENGINE_COLUMNS = [
    "sf_depth",
    "sf_analyzed_pv_count",
    "sf_best_move_uci",
    "sf_best_eval_cp",
    "sf_second_eval_cp",
    "sf_eval_gap_top1_top2_cp",
    "sf_num_good_moves_50cp",
    "sf_num_reasonable_moves_100cp",
    "sf_nodes_before",
    "is_mate_before",
    "mate_distance_before",
]

POSTMOVE_ENGINE_COLUMNS = [
    "sf_played_eval_cp",
    "sf_nodes_after",
    "is_mate_after",
    "mate_distance_after",
    "eval_loss_cp",
    "is_best_move",
]

TARGET_COLUMNS = [
    "is_good_move",
    "is_inaccuracy",
    "is_mistake",
    "is_blunder",
    "move_quality_class",
]

LABELED_COLUMNS = (
    CANDIDATE_COLUMNS
    + FEATURE_COLUMNS
    + PREMOVE_ENGINE_COLUMNS
    + POSTMOVE_ENGINE_COLUMNS
    + TARGET_COLUMNS
)

"""Unit tests verifying ExactSolver correctness against brute-force minimax."""

import random
from connect4_ai.game import MAX_MOVES, Connect4State
from connect4_ai.solver import ExactSolver


def _minimax_bruteforce(state: Connect4State, memo: dict) -> int:
    if state.has_winner:
        return -((MAX_MOVES + 2 - state.moves) // 2)
    if state.moves >= MAX_MOVES:
        return 0
    if state.key in memo:
        return memo[state.key]
    best = -1000
    for col in state.legal_moves():
        val = -_minimax_bruteforce(state.play(col), memo)
        if val > best:
            best = val
    memo[state.key] = best
    return best


def test_exact_solver_matches_bruteforce_endgames():
    rng = random.Random(7)
    solver = ExactSolver(table_pow2=18)
    memo = {}
    tested = 0

    while tested < 30:
        st = Connect4State()
        # Play 31..35 random non-winning moves to get deep exact endgames
        target = rng.randint(31, 35)
        for _ in range(target):
            if st.is_terminal:
                break
            non_win = [c for c in st.legal_moves() if not st.is_winning_move(c)]
            if not non_win:
                break
            st = st.play(rng.choice(non_win))
        if st.is_terminal or st.moves < 30:
            continue

        expected = _minimax_bruteforce(st, memo)
        actual = solver.solve_score(st)
        assert actual == expected, f"Mismatch at moves={st.moves}: expected {expected}, got {actual}"

        res = solver.analyze(st, evaluate_all_columns=True)
        assert res.score == expected
        tested += 1


def test_solver_finds_immediate_win_and_blocks_mate_in_1():
    # P1 has 3 in a row at cols 0,1,2 bottom -> col 3 wins immediately
    st_win = Connect4State.from_moves([0, 6, 1, 6, 2, 5])
    solver = ExactSolver(table_pow2=16)
    res = solver.analyze(st_win, evaluate_all_columns=False)
    assert res.best_move == 3
    assert res.score == (MAX_MOVES + 1 - st_win.moves) // 2
    assert res.wdl == 1

    # 24-ply tactical position: col 2 loses immediately (-9), cols 4/5 draw (0), col 1 wins (+8), col 0 wins fastest (+9)
    st_tactical = Connect4State.from_moves([1, 4, 6, 6, 6, 0, 2, 0, 3, 6, 3, 3, 5, 3, 6, 1, 0, 3, 0, 4, 3, 5, 0, 6])
    res_tac = solver.analyze(st_tactical, evaluate_all_columns=True)
    assert res_tac.column_scores == {2: -9, 4: 0, 1: 8, 5: 0, 0: 9}
    assert res_tac.best_move == 0
    assert res_tac.score == 9
    assert res_tac.wdl == 1

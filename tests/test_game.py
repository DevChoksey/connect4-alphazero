"""Unit tests for bitboard Connect Four rules, win detection, symmetry, and encoding."""

import random
import numpy as np
import pytest

from connect4_ai.game import COLS, ROWS, Connect4State


def _naive_has_won(grid, player: int) -> bool:
    for r in range(ROWS):
        for c in range(COLS):
            if c + 3 < COLS and all(grid[r][c + k] == player for k in range(4)):
                return True
            if r + 3 < ROWS and all(grid[r + k][c] == player for k in range(4)):
                return True
            if r + 3 < ROWS and c + 3 < COLS and all(grid[r + k][c + k] == player for k in range(4)):
                return True
            if r - 3 >= 0 and c + 3 < COLS and all(grid[r - k][c + k] == player for k in range(4)):
                return True
    return False


def test_vertical_horizontal_diagonal_wins():
    # Vertical P1 win in col 3
    s = Connect4State.from_moves([3, 2, 3, 2, 3, 2, 3])
    assert s.has_winner
    assert s.winner == 1
    assert s.terminal_value_for_current() == -1.0
    line = s.winning_line()
    assert line is not None and len(line) == 4
    assert all(c == 3 for _, c in line)

    # Horizontal P2 win on bottom row (cols 0,1,2,3)
    s2 = Connect4State.from_moves([6, 0, 6, 1, 5, 2, 4, 3])
    assert s2.has_winner
    assert s2.winner == 2

    # Diagonal / win for P1
    s3 = Connect4State.from_moves([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3])
    assert s3.has_winner
    assert s3.winner == 1

    # Diagonal \ win for P1
    s4 = Connect4State.from_moves([6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3])
    assert s4.has_winner
    assert s4.winner == 1


def test_random_games_match_naive_grid_and_bijective_keys():
    rng = random.Random(42)
    seen_keys = {}
    for _ in range(250):
        st = Connect4State()
        while not st.is_terminal:
            grid = st.to_grid()
            # Key bijection check
            if st.key in seen_keys:
                assert seen_keys[st.key] == grid
            else:
                seen_keys[st.key] = grid

            # Encoding consistency
            enc = st.encode()
            assert enc.shape == (3, ROWS, COLS)
            p_cur = st.current_player
            p_opp = 3 - p_cur
            for r in range(ROWS):
                for c in range(COLS):
                    assert enc[0, r, c] == (1.0 if grid[r][c] == p_cur else 0.0)
                    assert enc[1, r, c] == (1.0 if grid[r][c] == p_opp else 0.0)
            assert np.all(enc[2] == (1.0 if p_cur == 1 else 0.0))

            # is_winning_move matches naive win check
            for col in st.legal_moves():
                nxt = st.play(col)
                nxt_grid = nxt.to_grid()
                naive_win = _naive_has_won(nxt_grid, p_cur)
                assert st.is_winning_move(col) == naive_win
                assert nxt.has_winner == naive_win

            col = rng.choice(st.legal_moves())
            st = st.play(col)

        if st.has_winner:
            w = st.winner
            assert _naive_has_won(st.to_grid(), w)
            line = st.winning_line()
            assert line is not None and len(line) == 4
            grid = st.to_grid()
            assert all(grid[r][c] == w for r, c in line)


def test_horizontal_mirror_symmetry():
    st = Connect4State.from_moves([3, 2, 3, 0, 1, 6, 4])
    m = st.mirrored()
    assert m.moves == st.moves
    assert m.current_player == st.current_player
    enc = st.encode()
    enc_m = m.encode()
    assert np.allclose(enc_m, enc[:, :, ::-1])
    assert m.mirrored().key == st.key

"""Unit tests for MCTS PUCT selection, sign backup, tactical wins/blocks, and batched MCTS."""

import numpy as np

from connect4_ai.game import COLS, Connect4State
from connect4_ai.mcts import BatchedSelfPlayMCTS, MCTS, policy_from_visits


def _uniform_evaluator(states_np: np.ndarray, legal_np: np.ndarray):
    batch = states_np.shape[0]
    probs = legal_np / np.maximum(1.0, legal_np.sum(axis=-1, keepdims=True))
    vals = np.zeros(batch, dtype=np.float32)
    return probs.astype(np.float32), vals


def test_mcts_finds_immediate_win():
    # P1 has 3 in a row horizontally at cols 0,1,2 -> col 3 wins immediately
    st = Connect4State.from_moves([0, 6, 1, 6, 2, 5])
    mcts = MCTS(_uniform_evaluator, c_puct=1.75, batch_size=8)
    res = mcts.search(st, num_simulations=200, temperature=0.0)
    assert res.action == 3
    assert res.q_values[3] > 0.9
    assert res.win_chance > 95.0
    assert abs(res.visit_probs.sum() - 1.0) < 1e-5


def test_mcts_blocks_opponent_immediate_win():
    # P2 has 3 in a row vertically in col 2 (Wait: let's build P2 vertical threat in col 2, P1 must play col 2)
    # Moves: P1->0, P2->2, P1->0, P2->2, P1->6, P2->2 (P2 has 3 in col 2!) -> P1 turn, must block col 2
    st = Connect4State.from_moves([0, 2, 0, 2, 6, 2])
    mcts = MCTS(_uniform_evaluator, c_puct=1.75, batch_size=8)
    res = mcts.search(st, num_simulations=400, temperature=0.0)
    assert res.action == 2


def test_mcts_finds_mate_in_3_plies():
    # P1 has 2 in a row with open ends at (bottom col 2 and col 3) and can create unstoppable double threat!
    # Moves: P1->2, P2->6, P1->3, P2->6 -> P1 plays col 1 or 4 to create _XXX_ double threat!
    st = Connect4State.from_moves([2, 6, 3, 6])
    mcts = MCTS(_uniform_evaluator, c_puct=1.75, batch_size=8)
    res = mcts.search(st, num_simulations=600, temperature=0.0)
    assert res.action in (1, 4)
    assert res.win_chance > 75.0


def test_policy_temperature_scaling():
    counts = np.array([10, 20, 30, 100, 10, 5, 5], dtype=np.int32)
    legal = np.ones(COLS, dtype=np.float32)
    pi_greedy = policy_from_visits(counts, legal, temperature=0.0)
    assert pi_greedy[3] == 1.0
    assert pi_greedy.sum() == 1.0

    pi_t1 = policy_from_visits(counts, legal, temperature=1.0)
    assert np.allclose(pi_t1, counts / counts.sum(), atol=1e-5)

    pi_sharp = policy_from_visits(counts, legal, temperature=0.5)
    assert pi_sharp[3] > pi_t1[3]


def test_batched_self_play_mcts_produces_valid_actions():
    rng = np.random.default_rng(9)
    batched = BatchedSelfPlayMCTS(_uniform_evaluator, c_puct=1.75)
    states = [
        Connect4State.from_moves([0, 6, 1, 6, 2, 5]),  # winning col 3
        Connect4State.from_moves([0, 2, 0, 2, 6, 2]),  # blocking col 2
    ]
    out = batched.search_batch(states, num_simulations=200, temperatures=[0.0, 0.0], add_dirichlet_noise=False, rng=rng)
    assert out[0][0] == 3
    assert out[1][0] == 2

"""Self-play reinforcement learning trainer for Connect Four AlphaZero."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import random
import time
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from .game import COLS, Connect4State
from .mcts import BatchedSelfPlayMCTS, MCTS, make_torch_evaluator
from .model import Connect4ResNet, alphazero_loss
from .solver import ExactSolver, solve_moves_batch_fast


@dataclass
class TrainConfig:
    iterations: int = 24
    games_per_iteration: int = 128
    parallel_games: int = 128
    mcts_sims: int = 160
    eval_mcts_sims: int = 160
    c_puct: float = 1.75
    temp_threshold_moves: int = 12
    replay_buffer_size: int = 120_000
    batch_size: int = 512
    epochs_per_iteration: int = 4
    lr: float = 1.5e-3
    lr_min: float = 2e-4
    l2_coeff: float = 1e-4
    num_res_blocks: int = 4
    channels: int = 64
    arena_games: int = 40
    arena_win_threshold: float = 0.525
    eval_every: int = 2
    solver_eval_positions: int = 40
    checkpoint_dir: str = "checkpoints"
    seed: int = 42


def save_checkpoint(
    path: Path | str,
    model: Connect4ResNet,
    iteration: int,
    config: TrainConfig,
    extra: Optional[Dict] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "iteration": iteration,
        "model_config": model.config_dict(),
        "state_dict": model.state_dict(),
        "train_config": asdict(config),
        "extra": extra or {},
    }
    torch.save(payload, p)


def load_checkpoint(
    path: Path | str,
    device: Optional[torch.device] = None,
) -> Tuple[Connect4ResNet, Dict]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(path, map_location=device, weights_only=False)
    mcfg = payload["model_config"]
    model = Connect4ResNet(
        num_res_blocks=int(mcfg["num_res_blocks"]),
        channels=int(mcfg["channels"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def generate_self_play_games(
    model: Connect4ResNet,
    num_games: int,
    parallel_games: int,
    mcts_sims: int,
    c_puct: float,
    temp_threshold_moves: int,
    device: torch.device,
    rng: np.random.Generator,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float]], Dict[str, float]]:
    """Generate `num_games` self-play games using lockstep batched MCTS.

    Includes horizontal board-flip symmetry augmentation (2x samples per move).
    """
    evaluator = make_torch_evaluator(model, device=device)
    mcts = BatchedSelfPlayMCTS(evaluator, c_puct=c_puct)

    samples: List[Tuple[np.ndarray, np.ndarray, float]] = []
    p1_wins = 0
    p2_wins = 0
    draws = 0
    total_moves = 0

    games_remaining = num_games
    while games_remaining > 0:
        batch_n = min(parallel_games, games_remaining)
        games_remaining -= batch_n

        states = [Connect4State() for _ in range(batch_n)]
        histories: List[List[Tuple[Connect4State, np.ndarray, int]]] = [[] for _ in range(batch_n)]
        active = list(range(batch_n))

        while active:
            cur_states = [states[i] for i in active]
            temps = [
                1.0 if states[i].moves < temp_threshold_moves else 0.0
                for i in active
            ]
            decisions = mcts.search_batch(
                cur_states,
                num_simulations=mcts_sims,
                temperatures=temps,
                add_dirichlet_noise=True,
                rng=rng,
            )

            next_active: List[int] = []
            for idx_in_batch, game_idx in enumerate(active):
                action, pi, _ = decisions[idx_in_batch]
                st = states[game_idx]
                histories[game_idx].append((st, pi, st.current_player))
                next_st = st.play(action)
                states[game_idx] = next_st

                if next_st.is_terminal:
                    winner = next_st.winner
                    total_moves += next_st.moves
                    if winner == 1:
                        p1_wins += 1
                    elif winner == 2:
                        p2_wins += 1
                    else:
                        draws += 1

                    for h_state, h_pi, h_player in histories[game_idx]:
                        if winner == 0:
                            z = 0.0
                        else:
                            z = 1.0 if winner == h_player else -1.0
                        # Original position
                        samples.append((h_state.encode(), h_pi.astype(np.float32), float(z)))
                        # Horizontal symmetry augmentation
                        m_state = h_state.mirrored()
                        m_pi = h_pi[::-1].copy().astype(np.float32)
                        samples.append((m_state.encode(), m_pi, float(z)))
                else:
                    next_active.append(game_idx)
            active = next_active

    stats = {
        "games": float(num_games),
        "p1_win_rate": p1_wins / max(1, num_games),
        "p2_win_rate": p2_wins / max(1, num_games),
        "draw_rate": draws / max(1, num_games),
        "avg_length": total_moves / max(1, num_games),
        "samples": float(len(samples)),
    }
    return samples, stats


def pit_models_batched(
    challenger: Connect4ResNet,
    defender: Connect4ResNet,
    num_games: int,
    mcts_sims: int,
    c_puct: float,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """Pit `challenger` vs `defender` in `num_games` batched games (half as P1, half as P2)."""
    c_eval = make_torch_evaluator(challenger, device=device)
    d_eval = make_torch_evaluator(defender, device=device)
    c_mcts = BatchedSelfPlayMCTS(c_eval, c_puct=c_puct)
    d_mcts = BatchedSelfPlayMCTS(d_eval, c_puct=c_puct)

    # First half: challenger is Player 1 (moves % 2 == 0). Second half: challenger is Player 2.
    challenger_is_p1 = [i < (num_games // 2) for i in range(num_games)]
    states = [Connect4State() for _ in range(num_games)]
    active = list(range(num_games))

    c_wins = 0
    d_wins = 0
    draws = 0

    while active:
        c_turn_indices: List[int] = []
        d_turn_indices: List[int] = []
        for g_idx in active:
            p1_to_move = (states[g_idx].moves & 1) == 0
            if p1_to_move == challenger_is_p1[g_idx]:
                c_turn_indices.append(g_idx)
            else:
                d_turn_indices.append(g_idx)

        # Tiny opening randomness on ply 0/1 to avoid playing identical deterministic games
        if c_turn_indices:
            c_states = [states[i] for i in c_turn_indices]
            c_temps = [0.4 if states[i].moves < 2 else 0.0 for i in c_turn_indices]
            c_dec = c_mcts.search_batch(c_states, mcts_sims, c_temps, add_dirichlet_noise=False, rng=rng)
            for k, g_idx in enumerate(c_turn_indices):
                states[g_idx] = states[g_idx].play(c_dec[k][0])

        if d_turn_indices:
            d_states = [states[i] for i in d_turn_indices]
            d_temps = [0.4 if states[i].moves < 2 else 0.0 for i in d_turn_indices]
            d_dec = d_mcts.search_batch(d_states, mcts_sims, d_temps, add_dirichlet_noise=False, rng=rng)
            for k, g_idx in enumerate(d_turn_indices):
                states[g_idx] = states[g_idx].play(d_dec[k][0])

        next_active: List[int] = []
        for g_idx in active:
            st = states[g_idx]
            if st.is_terminal:
                w = st.winner
                if w == 0:
                    draws += 1
                elif (w == 1 and challenger_is_p1[g_idx]) or (w == 2 and not challenger_is_p1[g_idx]):
                    c_wins += 1
                else:
                    d_wins += 1
            else:
                next_active.append(g_idx)
        active = next_active

    score = (c_wins + 0.5 * draws) / max(1, num_games)
    return {
        "challenger_wins": c_wins,
        "defender_wins": d_wins,
        "draws": draws,
        "score": score,
    }


def evaluate_vs_random(
    model: Connect4ResNet,
    num_games: int,
    mcts_sims: int,
    c_puct: float,
    device: torch.device,
    rng: np.random.Generator,
) -> float:
    """Return win+0.5*draw score of `model` against a uniformly random agent."""
    evaluator = make_torch_evaluator(model, device=device)
    mcts = BatchedSelfPlayMCTS(evaluator, c_puct=c_puct)
    ai_is_p1 = [i < (num_games // 2) for i in range(num_games)]
    states = [Connect4State() for _ in range(num_games)]
    active = list(range(num_games))
    points = 0.0

    while active:
        ai_turn = []
        rand_turn = []
        for g_idx in active:
            p1_turn = (states[g_idx].moves & 1) == 0
            if p1_turn == ai_is_p1[g_idx]:
                ai_turn.append(g_idx)
            else:
                rand_turn.append(g_idx)

        if ai_turn:
            dec = mcts.search_batch(
                [states[i] for i in ai_turn],
                num_simulations=mcts_sims,
                temperatures=[0.0] * len(ai_turn),
                add_dirichlet_noise=False,
                rng=rng,
            )
            for k, g_idx in enumerate(ai_turn):
                states[g_idx] = states[g_idx].play(dec[k][0])

        for g_idx in rand_turn:
            legal = states[g_idx].legal_moves()
            col = int(rng.choice(legal))
            states[g_idx] = states[g_idx].play(col)

        next_active = []
        for g_idx in active:
            st = states[g_idx]
            if st.is_terminal:
                w = st.winner
                if w == 0:
                    points += 0.5
                elif (w == 1 and ai_is_p1[g_idx]) or (w == 2 and not ai_is_p1[g_idx]):
                    points += 1.0
            else:
                next_active.append(g_idx)
        active = next_active

    return points / max(1, num_games)


def build_solver_benchmark_suite(
    solver: ExactSolver,
    num_positions: int = 40,
    seed: int = 123,
) -> List[Dict]:
    """Generate a reproducible midgame (ply 11..16) critical benchmark suite with exact solver labels.

    Filters for non-trivial positions where not every legal column preserves optimal WDL.
    """
    py_rng = random.Random(seed)
    seen = set()
    candidates: List[Tuple[Connect4State, List[int]]] = []

    pool_target = num_positions * 2
    attempts = 0
    while len(candidates) < pool_target and attempts < num_positions * 60:
        attempts += 1
        target_plies = py_rng.randint(11, 16)
        st = Connect4State()
        seq: List[int] = []
        for _ in range(target_plies):
            if st.is_terminal:
                break
            legal = st.legal_moves()
            non_win = [c for c in legal if not st.is_winning_move(c)]
            if not non_win:
                break
            col = py_rng.choice(non_win)
            seq.append(col)
            st = st.play(col)
        if st.is_terminal or st.moves < 11 or st.key in seen:
            continue
        seen.add(st.key)
        candidates.append((st, seq))

    batch_solved = solve_moves_batch_fast([seq for _, seq in candidates])
    critical: List[Dict] = []
    fallback: List[Dict] = []
    for (st, _), solved in zip(candidates, batch_solved):
        col_scores = {int(c): int(s) for c, s in solved["columnScores"].items()}
        best_score = int(solved["score"])
        optimal_cols = [c for c, sc in col_scores.items() if sc == best_score]
        best_wdl = 1 if best_score > 0 else (-1 if best_score < 0 else 0)
        wdl_preserving_cols = [
            c
            for c, sc in col_scores.items()
            if (1 if sc > 0 else (-1 if sc < 0 else 0)) == best_wdl
        ]
        item = {
            "state": st,
            "score": best_score,
            "wdl": best_wdl,
            "optimal_cols": optimal_cols,
            "wdl_preserving_cols": wdl_preserving_cols,
            "column_scores": col_scores,
        }
        if len(wdl_preserving_cols) < len(col_scores):
            critical.append(item)
        else:
            fallback.append(item)

    suite = (critical + fallback)[:num_positions]
    return suite


def evaluate_vs_solver_suite(
    model: Connect4ResNet,
    suite: List[Dict],
    mcts_sims: int,
    c_puct: float,
    device: torch.device,
) -> Dict[str, float]:
    """Measure exact-optimal move rate and WDL-preserving move rate against ExactSolver."""
    evaluator = make_torch_evaluator(model, device=device)
    states = [item["state"] for item in suite]
    enc = np.stack([s.encode() for s in states], axis=0)
    lm = np.stack([s.legal_mask() for s in states], axis=0)
    priors_batch, _ = evaluator(enc, lm)

    batched_mcts = BatchedSelfPlayMCTS(evaluator, c_puct=c_puct, leaves_per_step=8)
    decisions = batched_mcts.search_batch(
        states,
        num_simulations=mcts_sims,
        temperatures=[0.0] * len(states),
        add_dirichlet_noise=False,
    )

    exact_hits = 0
    wdl_hits = 0
    nn_prior_wdl_hits = 0
    for idx, item in enumerate(suite):
        chosen = decisions[idx][0]
        if chosen in item["optimal_cols"]:
            exact_hits += 1
        if chosen in item["wdl_preserving_cols"]:
            wdl_hits += 1
        nn_top = int(np.argmax(priors_batch[idx]))
        if nn_top in item["wdl_preserving_cols"]:
            nn_prior_wdl_hits += 1

    n = max(1, len(suite))
    return {
        "exact_move_acc": exact_hits / n,
        "wdl_optimal_acc": wdl_hits / n,
        "raw_nn_wdl_acc": nn_prior_wdl_hits / n,
        "positions": float(len(suite)),
    }


def record_showcase_game(
    strong_model: Connect4ResNet,
    opponent_model: Optional[Connect4ResNet],
    strong_sims: int,
    opponent_sims: int,
    strong_plays_p1: bool,
    c_puct: float,
    device: torch.device,
    title: str,
    subtitle: str,
    opening_moves: Optional[List[int]] = None,
) -> Dict:
    """Play and record a full game with per-move MCTS distributions and win confidence."""
    strong_mcts = MCTS(make_torch_evaluator(strong_model, device), c_puct=c_puct, batch_size=32)
    opp_model = opponent_model if opponent_model is not None else strong_model
    opp_mcts = MCTS(make_torch_evaluator(opp_model, device), c_puct=c_puct, batch_size=32)

    st = Connect4State()
    if opening_moves:
        for col in opening_moves:
            if not st.is_terminal and st.can_play(col):
                st = st.play(col)

    moves_log: List[Dict] = []
    ai_confidence_series: List[Dict] = []
    ai_move_num = 0

    while not st.is_terminal:
        is_strong_turn = ((st.moves & 1) == 0) == strong_plays_p1
        if is_strong_turn:
            ai_move_num += 1
            res = strong_mcts.search(st, num_simulations=strong_sims, temperature=0.0)
            chosen = res.action
            ai_confidence_series.append(
                {
                    "ai_move": ai_move_num,
                    "ply": st.moves + 1,
                    "win_chance": round(res.win_chance, 2),
                    "expected_value": round(res.expected_value, 4),
                    "chosen_col": chosen,
                    "visit_probs": [round(float(x), 4) for x in res.visit_probs],
                    "grid": st.play(chosen).to_grid(),
                }
            )
        else:
            res = opp_mcts.search(st, num_simulations=opponent_sims, temperature=0.0)
            chosen = res.action

        moves_log.append(
            {
                "ply": st.moves + 1,
                "player": st.current_player,
                "is_ai": is_strong_turn,
                "col": chosen,
                "landing_row": st.landing_row(chosen),
                "win_chance": round(res.win_chance, 2),
                "visit_probs": [round(float(x), 4) for x in res.visit_probs],
                "visit_counts": [int(x) for x in res.visit_counts],
                "prior_probs": [round(float(x), 4) for x in res.prior_probs],
                "simulations": res.simulations,
                "grid_before": st.to_grid(),
                "grid_after": st.play(chosen).to_grid(),
            }
        )
        st = st.play(chosen)

    return {
        "title": title,
        "subtitle": subtitle,
        "ai_player": 1 if strong_plays_p1 else 2,
        "winner": st.winner,
        "winning_line": st.winning_line(),
        "total_plies": st.moves,
        "final_grid": st.to_grid(),
        "ai_confidence_series": ai_confidence_series,
        "moves": moves_log,
    }


def train_alphazero(config: TrainConfig) -> Dict:
    """Run full AlphaZero self-play training loop and save checkpoints + telemetry."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(config.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = Connect4ResNet(
        num_res_blocks=config.num_res_blocks,
        channels=config.channels,
    ).to(device)
    best_model = Connect4ResNet(
        num_res_blocks=config.num_res_blocks,
        channels=config.channels,
    ).to(device)
    best_model.load_state_dict(model.state_dict())
    best_model.eval()

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.iterations), eta_min=config.lr_min
    )

    replay_buffer: Deque[Tuple[np.ndarray, np.ndarray, float]] = deque(
        maxlen=config.replay_buffer_size
    )
    rng = np.random.default_rng(config.seed)
    solver = ExactSolver(table_pow2=20)
    solver_suite = build_solver_benchmark_suite(solver, num_positions=config.solver_eval_positions, seed=config.seed)

    # Iteration 0 baseline (random untrained weights)
    save_checkpoint(ckpt_dir / "iter_000.pt", model, 0, config, {"label": "Untrained (Random)"})
    save_checkpoint(ckpt_dir / "best.pt", best_model, 0, config, {"label": "Best"})
    init_rand_score = evaluate_vs_random(model, 20, 50, config.c_puct, device, rng)
    init_solver = evaluate_vs_solver_suite(model, solver_suite, 100, config.c_puct, device)

    history: List[Dict] = [
        {
            "iteration": 0,
            "total_loss": None,
            "value_loss": None,
            "policy_loss": None,
            "l2_loss": None,
            "vs_random_score": round(init_rand_score, 4),
            "solver_wdl_acc": round(init_solver["wdl_optimal_acc"], 4),
            "solver_exact_acc": round(init_solver["exact_move_acc"], 4),
            "raw_nn_wdl_acc": round(init_solver["raw_nn_wdl_acc"], 4),
            "arena_score": 0.5,
            "promoted": True,
            "total_games": 0,
            "elapsed_sec": 0.0,
        }
    ]
    print(
        f"[Iter 00] Baseline | vs_random={init_rand_score:.1%} | "
        f"solver_wdl={init_solver['wdl_optimal_acc']:.1%} | solver_exact={init_solver['exact_move_acc']:.1%}",
        flush=True,
    )

    start_all = time.perf_counter()
    total_games = 0

    for it in range(1, config.iterations + 1):
        t_iter = time.perf_counter()

        # 1. Self-play with current best model (or latest model)
        model.eval()
        sp_samples, sp_stats = generate_self_play_games(
            model=model,
            num_games=config.games_per_iteration,
            parallel_games=config.parallel_games,
            mcts_sims=config.mcts_sims,
            c_puct=config.c_puct,
            temp_threshold_moves=config.temp_threshold_moves,
            device=device,
            rng=rng,
        )
        replay_buffer.extend(sp_samples)
        total_games += config.games_per_iteration

        # 2. Train neural network on replay buffer
        model.train()
        buf_list = list(replay_buffer)
        n_buf = len(buf_list)
        states_arr = np.stack([x[0] for x in buf_list], axis=0)
        pis_arr = np.stack([x[1] for x in buf_list], axis=0)
        zs_arr = np.array([x[2] for x in buf_list], dtype=np.float32)

        epoch_metrics = {"total_loss": 0.0, "value_loss": 0.0, "policy_loss": 0.0, "l2_loss": 0.0}
        steps = 0
        for _ in range(config.epochs_per_iteration):
            perm = rng.permutation(n_buf)
            for start_idx in range(0, n_buf, config.batch_size):
                batch_idx = perm[start_idx : start_idx + config.batch_size]
                if len(batch_idx) < 16:
                    continue
                xb = torch.from_numpy(states_arr[batch_idx]).to(device=device, dtype=torch.float32)
                pib = torch.from_numpy(pis_arr[batch_idx]).to(device=device, dtype=torch.float32)
                zb = torch.from_numpy(zs_arr[batch_idx]).to(device=device, dtype=torch.float32)

                optimizer.zero_grad(set_to_none=True)
                logits, vals = model(xb)
                loss, m_dict = alphazero_loss(logits, vals, pib, zb, model=model, l2_coeff=config.l2_coeff)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                for k in epoch_metrics:
                    epoch_metrics[k] += m_dict[k]
                steps += 1

        scheduler.step()
        for k in epoch_metrics:
            epoch_metrics[k] /= max(1, steps)

        # 3. Periodic arena gating & solver benchmark
        model.eval()
        arena_res = pit_models_batched(
            challenger=model,
            defender=best_model,
            num_games=config.arena_games,
            mcts_sims=config.eval_mcts_sims,
            c_puct=config.c_puct,
            device=device,
            rng=rng,
        )
        promoted = arena_res["score"] >= config.arena_win_threshold
        if promoted:
            best_model.load_state_dict(model.state_dict())
            save_checkpoint(ckpt_dir / "best.pt", best_model, it, config, {"arena_score": arena_res["score"]})

        save_checkpoint(ckpt_dir / "latest.pt", model, it, config)

        vs_random_score = None
        solver_metrics = None
        if (it % config.eval_every == 0) or (it == config.iterations):
            save_checkpoint(ckpt_dir / f"iter_{it:03d}.pt", model, it, config)
            vs_random_score = evaluate_vs_random(best_model, 24, 100, config.c_puct, device, rng)
            solver_metrics = evaluate_vs_solver_suite(best_model, solver_suite, 200, config.c_puct, device)

        iter_sec = time.perf_counter() - t_iter
        entry = {
            "iteration": it,
            "total_loss": round(epoch_metrics["total_loss"], 4),
            "value_loss": round(epoch_metrics["value_loss"], 4),
            "policy_loss": round(epoch_metrics["policy_loss"], 4),
            "l2_loss": round(epoch_metrics["l2_loss"], 4),
            "vs_random_score": round(vs_random_score, 4) if vs_random_score is not None else None,
            "solver_wdl_acc": round(solver_metrics["wdl_optimal_acc"], 4) if solver_metrics else None,
            "solver_exact_acc": round(solver_metrics["exact_move_acc"], 4) if solver_metrics else None,
            "raw_nn_wdl_acc": round(solver_metrics["raw_nn_wdl_acc"], 4) if solver_metrics else None,
            "arena_score": round(arena_res["score"], 4),
            "promoted": promoted,
            "avg_game_length": round(sp_stats["avg_length"], 2),
            "total_games": total_games,
            "buffer_size": n_buf,
            "elapsed_sec": round(time.perf_counter() - start_all, 1),
            "iter_sec": round(iter_sec, 1),
        }
        history.append(entry)

        extra_str = ""
        if solver_metrics is not None:
            extra_str = (
                f" | vs_rand={vs_random_score:.1%}"
                f" | solver_wdl={solver_metrics['wdl_optimal_acc']:.1%}"
                f" | solver_exact={solver_metrics['exact_move_acc']:.1%}"
            )
        print(
            f"[Iter {it:02d}/{config.iterations:02d}] "
            f"loss={epoch_metrics['total_loss']:.4f} "
            f"(v={epoch_metrics['value_loss']:.4f}, p={epoch_metrics['policy_loss']:.4f}) "
            f"| arena={arena_res['score']:.1%} ({'PROMOTED' if promoted else 'kept'})"
            f"{extra_str} | {iter_sec:.1f}s",
            flush=True,
        )

    # Save history
    history_payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "config": asdict(config),
        "history": history,
    }
    (ckpt_dir / "training_history.json").write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    # Record real showcase games for the UI "AI's win confidence, one real game" chart
    print("Recording showcase games with trained model...", flush=True)
    early_ckpt = ckpt_dir / "iter_002.pt"
    early_model = None
    if early_ckpt.exists():
        early_model, _ = load_checkpoint(early_ckpt, device=device)

    showcase_games = [
        record_showcase_game(
            strong_model=best_model,
            opponent_model=best_model,
            strong_sims=800,
            opponent_sims=2000,
            strong_plays_p1=True,
            c_puct=config.c_puct,
            device=device,
            title="AlphaZero (800 sims) vs 2,000-sim Opponent",
            subtitle="Self-play match from non-center opening (col 2, col 3)",
            opening_moves=[2, 3],
        ),
        record_showcase_game(
            strong_model=best_model,
            opponent_model=early_model if early_model is not None else best_model,
            strong_sims=800,
            opponent_sims=400,
            strong_plays_p1=False,
            c_puct=config.c_puct,
            device=device,
            title="Trained AlphaZero (Player 2) vs Early Checkpoint",
            subtitle="Comeback victory defending against early aggression",
            opening_moves=[3, 2],
        ),
        record_showcase_game(
            strong_model=best_model,
            opponent_model=best_model,
            strong_sims=1200,
            opponent_sims=1200,
            strong_plays_p1=True,
            c_puct=config.c_puct,
            device=device,
            title="AlphaZero Symmetric Mirror Match (1,200 sims)",
            subtitle="Standard center opening (col 3)",
            opening_moves=[3],
        ),
    ]
    (ckpt_dir / "showcase_games.json").write_text(json.dumps(showcase_games, indent=2), encoding="utf-8")
    return history_payload

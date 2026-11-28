"""CLI entrypoint for training and evaluating the Connect Four AlphaZero AI."""

from __future__ import annotations

import argparse
from .trainer import TrainConfig, train_alphazero


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Connect Four AlphaZero AI")
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--games-per-iter", type=int, default=128)
    parser.add_argument("--parallel-games", type=int, default=128)
    parser.add_argument("--mcts-sims", type=int, default=160)
    parser.add_argument("--eval-sims", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--res-blocks", type=int, default=4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--arena-games", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = TrainConfig(
        iterations=args.iterations,
        games_per_iteration=args.games_per_iter,
        parallel_games=args.parallel_games,
        mcts_sims=args.mcts_sims,
        eval_mcts_sims=args.eval_sims,
        epochs_per_iteration=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_res_blocks=args.res_blocks,
        channels=args.channels,
        arena_games=args.arena_games,
        eval_every=args.eval_every,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )
    train_alphazero(cfg)


if __name__ == "__main__":
    main()

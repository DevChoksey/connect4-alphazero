"""Exact Connect Four bitboard Negamax solver (Pascal Pons algorithm).

Provides:
- Exact distance-to-mate score in [-21, +21]:
    score > 0: current player forces a win; score = (MAX_MOVES + 1 - winning_ply) // 2
    score == 0: exact draw with perfect play
    score < 0: current player loses against perfect play; score = -(MAX_MOVES + 1 - losing_ply) // 2
- Per-column exact evaluations & optimal move selection
- Optional Node.js / cached opening book acceleration for shallow positions (ply < 12)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path
import shutil
import subprocess
import time

from .game import (
    BOARD_MASK,
    BOTTOM_MASK,
    CENTER_ORDER,
    COLS,
    COL_MASKS,
    MAX_MOVES,
    ROWS,
    Connect4State,
    winning_cells_mask,
)

MIN_SCORE = -(MAX_MOVES // 2) + 3  # -18 (fastest loss is ply 7 -> -(43-7)//2 = -18, safest lower -22)
MAX_SCORE = (MAX_MOVES + 1) // 2 - 3  # +18


@dataclass
class SolverResult:
    score: int  # exact game-theoretic score from current player's perspective
    wdl: int  # +1 win, 0 draw, -1 loss
    best_move: Optional[int]
    column_scores: Dict[int, int]
    nodes_searched: int
    elapsed_ms: float
    exact: bool = True


class _TranspositionTable:
    """Fixed-capacity power-of-two open-addressed transposition table using 64-bit keys."""

    def __init__(self, size_pow2: int = 21) -> None:
        # 2^21 = 2,097,152 slots (~32MB memory in Python lists -> fast integer lookup)
        self.size = 1 << size_pow2
        self.mask = self.size - 1
        self.keys: List[int] = [0] * self.size
        self.vals: List[int] = [0] * self.size

    def reset(self) -> None:
        self.keys = [0] * self.size
        self.vals = [0] * self.size

    def put(self, key: int, val: int) -> None:
        idx = key & self.mask
        self.keys[idx] = key
        self.vals[idx] = val

    def get(self, key: int) -> int:
        idx = key & self.mask
        if self.keys[idx] == key:
            return self.vals[idx]
        return 0


class ExactSolver:
    """Exact Connect Four solver using Negamax with alpha-beta, null-window search,
    non-losing move filtering, threat-count move ordering, and a transposition table.
    """

    def __init__(
        self,
        table_pow2: int = 21,
        opening_book_path: Optional[Path | str] = None,
    ) -> None:
        self.tt = _TranspositionTable(table_pow2)
        self.nodes = 0
        self.opening_book: Dict[int, Tuple[int, Dict[int, int]]] = {}
        if opening_book_path is not None:
            self.load_opening_book(opening_book_path)

    def load_opening_book(self, path: Path | str) -> None:
        p = Path(path)
        if not p.exists():
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        for k_str, entry in data.items():
            key = int(k_str)
            col_scores = {int(c): int(s) for c, s in entry["column_scores"].items()}
            self.opening_book[key] = (int(entry["score"]), col_scores)

    def save_opening_book(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            str(k): {
                "score": score,
                "column_scores": {str(c): s for c, s in cols.items()},
            }
            for k, (score, cols) in self.opening_book.items()
        }
        p.write_text(json.dumps(serializable), encoding="utf-8")

    @staticmethod
    def _possible_non_losing_moves(pos: int, mask: int) -> int:
        """Bitmask of legal next-cell bits that do NOT allow an immediate opponent win."""
        possible = (mask + BOTTOM_MASK) & BOARD_MASK
        opponent_win = winning_cells_mask(pos ^ mask, mask)
        forced_moves = possible & opponent_win
        if forced_moves:
            # If opponent has > 1 immediate winning cell simultaneously, we cannot block both
            if forced_moves & (forced_moves - 1):
                return 0
            possible = forced_moves
        # Avoid playing directly beneath an opponent's winning cell
        return possible & ~(opponent_win >> 1)

    @staticmethod
    def _move_score(pos: int, mask: int, move_bit: int) -> int:
        return winning_cells_mask(pos | move_bit, mask | move_bit).bit_count()

    def _negamax(self, pos: int, mask: int, moves: int, alpha: int, beta: int) -> int:
        self.nodes += 1

        # Draw check (caller already checked immediate win at current position)
        next_moves = self._possible_non_losing_moves(pos, mask)
        if next_moves == 0:
            # Opponent wins on their next move (moves_before_win = moves + 1)
            return -((MAX_MOVES - moves) // 2)

        if moves >= MAX_MOVES - 2:
            return 0

        # Lower bound: opponent cannot win on moves+1, earliest is moves+3 (moves_before_win = moves + 2)
        min_val = -((MAX_MOVES - 2 - moves) // 2)
        if alpha < min_val:
            alpha = min_val
            if alpha >= beta:
                return alpha

        # Upper bound: current player cannot win immediately, earliest is moves+3 (moves_before_win = moves + 2)
        max_val = (MAX_MOVES - 1 - moves) // 2
        key = pos + mask + BOTTOM_MASK
        tt_val = self.tt.get(key)
        if tt_val != 0:
            if tt_val > 0:
                ub = tt_val - 100
                if max_val > ub:
                    max_val = ub
            else:
                lb = (-tt_val) - 100
                if alpha < lb:
                    alpha = lb
                    if alpha >= beta:
                        return alpha

        if beta > max_val:
            beta = max_val
            if alpha >= beta:
                return beta

        # Generate and sort non-losing moves by center-order then threat count
        candidates: List[Tuple[int, int]] = []
        for col in CENTER_ORDER:
            move_bit = next_moves & COL_MASKS[col]
            if move_bit:
                score_hint = self._move_score(pos, mask, move_bit)
                candidates.append((score_hint, move_bit))
        if len(candidates) > 1:
            candidates.sort(key=lambda item: item[0], reverse=True)

        best_alpha = alpha
        for _, move_bit in candidates:
            child_pos = pos ^ mask
            child_mask = mask | move_bit
            score = -self._negamax(child_pos, child_mask, moves + 1, -beta, -best_alpha)
            if score >= beta:
                # Lower bound fail-high
                self.tt.put(key, -(score + 100))
                return score
            if score > best_alpha:
                best_alpha = score

        # Upper bound fail-low
        self.tt.put(key, best_alpha + 100)
        return best_alpha

    @staticmethod
    def _trunc_div2(x: int) -> int:
        """Divide integer by 2 truncating toward zero (C++ semantics)."""
        return -(abs(x) // 2) if x < 0 else (x // 2)

    def solve_score(self, state: Connect4State) -> int:
        """Return exact score from `state.current_player`'s perspective."""
        if state.has_winner:
            return -((MAX_MOVES + 2 - state.moves) // 2)
        if state.moves >= MAX_MOVES:
            return 0

        # Check opening book
        book_entry = self.opening_book.get(state.key)
        if book_entry is not None:
            return book_entry[0]

        # Check immediate win (moves_before_win = state.moves)
        if state.can_win_next():
            return (MAX_MOVES + 1 - state.moves) // 2

        min_bound = -((MAX_MOVES - state.moves) // 2)
        max_bound = (MAX_MOVES - 1 - state.moves) // 2

        while min_bound < max_bound:
            med = min_bound + (max_bound - min_bound) // 2
            half_min = self._trunc_div2(min_bound)
            half_max = self._trunc_div2(max_bound)
            if med <= 0 and half_min < med:
                med = half_min
            elif med >= 0 and half_max > med:
                med = half_max
            r = self._negamax(state.position, state.mask, state.moves, med, med + 1)
            if r <= med:
                max_bound = r
            else:
                min_bound = r
        return min_bound

    def analyze(self, state: Connect4State, evaluate_all_columns: bool = True) -> SolverResult:
        """Compute exact game score and (optionally) exact score for every legal column."""
        t0 = time.perf_counter()
        self.nodes = 0

        if state.has_winner:
            score = -((MAX_MOVES + 2 - state.moves) // 2)
            return SolverResult(
                score=score,
                wdl=-1,
                best_move=None,
                column_scores={},
                nodes_searched=0,
                elapsed_ms=0.0,
                exact=True,
            )
        if state.moves >= MAX_MOVES:
            return SolverResult(
                score=0,
                wdl=0,
                best_move=None,
                column_scores={},
                nodes_searched=0,
                elapsed_ms=0.0,
                exact=True,
            )

        book_entry = self.opening_book.get(state.key)
        if book_entry is not None and (not evaluate_all_columns or len(book_entry[1]) == len(state.legal_moves())):
            score, col_scores = book_entry
            best_move = max(
                col_scores.keys(),
                key=lambda c: (col_scores[c], -abs(c - 3)),
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            wdl = 1 if score > 0 else (-1 if score < 0 else 0)
            return SolverResult(
                score=score,
                wdl=wdl,
                best_move=best_move,
                column_scores=dict(col_scores),
                nodes_searched=0,
                elapsed_ms=elapsed,
                exact=True,
            )

        col_scores: Dict[int, int] = {}
        legal = [c for c in CENTER_ORDER if state.can_play(c)]

        if evaluate_all_columns:
            win_score_now = (MAX_MOVES + 1 - state.moves) // 2
            for col in legal:
                if state.is_winning_move(col):
                    col_scores[col] = win_score_now
                else:
                    child = state.play(col)
                    col_scores[col] = -self.solve_score(child)
            best_move = max(legal, key=lambda c: (col_scores[c], -abs(c - 3)))
            overall_score = col_scores[best_move]
        else:
            overall_score = self.solve_score(state)
            best_move = None
            win_score_now = (MAX_MOVES + 1 - state.moves) // 2
            for col in legal:
                if state.is_winning_move(col):
                    best_move = col
                    col_scores[col] = win_score_now
                    break
                child = state.play(col)
                s = -self.solve_score(child)
                col_scores[col] = s
                if s == overall_score:
                    best_move = col
                    break

        elapsed = (time.perf_counter() - t0) * 1000.0
        wdl = 1 if overall_score > 0 else (-1 if overall_score < 0 else 0)
        return SolverResult(
            score=overall_score,
            wdl=wdl,
            best_move=best_move,
            column_scores=col_scores,
            nodes_searched=self.nodes,
            elapsed_ms=elapsed,
            exact=True,
        )

    def analyze_moves_fast(self, moves: List[int]) -> SolverResult:
        """Analyze a move sequence using fast Node.js V8 solver for midgame plies 10..17,
        and pure Python ExactSolver for 18+ or if Node.js is unavailable.
        """
        state = Connect4State.from_moves(moves)
        if state.is_terminal or (state.key in self.opening_book) or len(moves) >= 18:
            return self.analyze(state, evaluate_all_columns=True)

        node_bin = shutil.which("node")
        fast_script = Path(__file__).with_name("fast_solver.mjs")
        if node_bin and fast_script.exists() and len(moves) >= 10:
            seq_str = "".join(str(m) for m in moves)
            t0 = time.perf_counter()
            proc = subprocess.run(
                [node_bin, str(fast_script), "--cols", seq_str],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip().splitlines()[-1])
                col_scores = {int(c): int(s) for c, s in data["columnScores"].items()}
                score = int(data["score"])
                wdl = 1 if score > 0 else (-1 if score < 0 else 0)
                return SolverResult(
                    score=score,
                    wdl=wdl,
                    best_move=int(data["bestMove"]) if data["bestMove"] is not None else None,
                    column_scores=col_scores,
                    nodes_searched=int(data.get("nodes", 0)),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    exact=True,
                )
        return self.analyze(state, evaluate_all_columns=True)


def solve_moves_batch_fast(move_sequences: List[List[int]]) -> List[Dict]:
    """Batch-solve a list of move sequences via Node.js V8 solver (or Python fallback)."""
    node_bin = shutil.which("node")
    fast_script = Path(__file__).with_name("fast_solver.mjs")
    if node_bin and fast_script.exists():
        stdin_data = "\n".join(json.dumps(seq) for seq in move_sequences)
        proc = subprocess.run(
            [node_bin, str(fast_script), "--batch"],
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])

    solver = ExactSolver(table_pow2=20)
    out = []
    for seq in move_sequences:
        res = solver.analyze(Connect4State.from_moves(seq), evaluate_all_columns=True)
        out.append(
            {
                "score": res.score,
                "bestMove": res.best_move,
                "columnScores": {str(c): s for c, s in res.column_scores.items()},
                "elapsed_ms": res.elapsed_ms,
            }
        )
    return out

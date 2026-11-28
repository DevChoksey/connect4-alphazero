"""Monte Carlo Tree Search (PUCT) for Connect Four AlphaZero.

Implements:
- PUCT selection: a* = argmax_a [ Q(s, a) + c * P(s, a) * sqrt(N(s)) / (1 + N(s, a)) ]
- Temperature policy: pi(a | s) = N(s, a)^(1/tau) / sum_b N(s, b)^(1/tau)
- Single-state rich MCTS with batched virtual-loss evaluation + LRU NN cache
- Multi-game lockstep BatchedSelfPlayMCTS for high-throughput GPU self-play
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import math
import numpy as np
import torch

from .game import CENTER_ORDER, COLS, Connect4State
from .model import Connect4ResNet


EvaluatorFn = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]


class _Node:
    """Compact MCTS tree node storing statistics from this node's current player perspective."""

    __slots__ = (
        "state",
        "is_expanded",
        "terminal_value",
        "priors",
        "legal_actions",
        "visit_counts",
        "value_sums",
        "total_visits",
        "children",
        "raw_value",
    )

    def __init__(self, state: Connect4State) -> None:
        self.state: Connect4State = state
        self.is_expanded: bool = False
        self.terminal_value: Optional[float] = state.terminal_value_for_current()
        self.priors: List[float] = [0.0] * COLS
        self.legal_actions: List[int] = (
            [c for c in CENTER_ORDER if state.can_play(c)] if self.terminal_value is None else []
        )
        self.visit_counts: List[int] = [0] * COLS
        self.value_sums: List[float] = [0.0] * COLS
        self.total_visits: int = 0
        self.children: Dict[int, "_Node"] = {}
        self.raw_value: float = 0.0

    def expand(self, priors: np.ndarray, value: float) -> None:
        s = 0.0
        vals = [0.0] * COLS
        for col in self.legal_actions:
            p = float(priors[col])
            if p > 0.0:
                vals[col] = p
                s += p
        if s > 0.0:
            inv_s = 1.0 / s
            for col in self.legal_actions:
                vals[col] *= inv_s
        else:
            u = 1.0 / max(1, len(self.legal_actions))
            for col in self.legal_actions:
                vals[col] = u
        self.priors = vals
        self.raw_value = float(value)
        self.total_visits = 1
        self.is_expanded = True

    def select_action(self, c_puct: float) -> int:
        sqrt_n = math.sqrt(max(1, self.total_visits))
        best_score = -1e18
        best_action = self.legal_actions[0]
        vc = self.visit_counts
        vs = self.value_sums
        pr = self.priors
        c_sqrt = c_puct * sqrt_n
        for col in self.legal_actions:
            n_sa = vc[col]
            q_sa = (vs[col] / n_sa) if n_sa > 0 else 0.0
            score = q_sa + c_sqrt * pr[col] / (1.0 + n_sa)
            if score > best_score:
                best_score = score
                best_action = col
        return best_action


class EvalLRUCache:
    """Bounded LRU cache mapping state.key -> (priors, value) to speed up repeated transpositions."""

    def __init__(self, max_size: int = 65536) -> None:
        self.max_size = max_size
        self._store: OrderedDict[int, Tuple[np.ndarray, float]] = OrderedDict()

    def get(self, key: int) -> Optional[Tuple[np.ndarray, float]]:
        item = self._store.get(key)
        if item is not None:
            self._store.move_to_end(key)
        return item

    def put(self, key: int, priors: np.ndarray, value: float) -> None:
        if self.max_size <= 0:
            return
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = (priors, value)
            return
        if len(self._store) >= self.max_size:
            self._store.popitem(last=False)
        self._store[key] = (priors, value)


@dataclass
class MCTSResult:
    action: int
    pi: np.ndarray
    visit_counts: np.ndarray
    visit_probs: np.ndarray
    q_values: np.ndarray
    prior_probs: np.ndarray
    puct_scores: np.ndarray
    root_value: float
    expected_value: float
    win_chance: float
    simulations: int
    principal_variation: List[int]
    cache_hits: int


def make_torch_evaluator(model: Connect4ResNet, device: Optional[torch.device] = None) -> EvaluatorFn:
    """Create a batched evaluator function backed by a PyTorch Connect4ResNet."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    def _eval(states_np: np.ndarray, legal_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return model.predict_batch(states_np, legal_np, device=device)

    return _eval


def policy_from_visits(visit_counts: np.ndarray, legal_mask: np.ndarray, temperature: float) -> np.ndarray:
    """Compute pi(a | s) = N(s, a)^(1/tau) / sum_b N(s, b)^(1/tau)."""
    counts = visit_counts.astype(np.float64) * legal_mask.astype(np.float64)
    total = counts.sum()
    if total <= 0.0:
        lm = legal_mask.astype(np.float64)
        return (lm / max(1.0, lm.sum())).astype(np.float32)

    if temperature <= 1e-3:
        # Argmax with center-out tie breaking
        best_val = counts.max()
        out = np.zeros(COLS, dtype=np.float32)
        for col in CENTER_ORDER:
            if legal_mask[col] > 0 and counts[col] == best_val:
                out[col] = 1.0
                return out
        return out

    inv_t = 1.0 / float(temperature)
    # Stabilize exponentiation with max-scaling
    nonzero = counts > 0
    scaled = np.zeros(COLS, dtype=np.float64)
    max_c = counts[nonzero].max()
    scaled[nonzero] = np.power(counts[nonzero] / max_c, inv_t)
    s = scaled.sum()
    if s <= 0.0:
        return (counts / total).astype(np.float32)
    return (scaled / s).astype(np.float32)


class MCTS:
    """PUCT Monte Carlo Tree Search with batched virtual-loss evaluation and telemetry."""

    def __init__(
        self,
        evaluator: EvaluatorFn,
        c_puct: float = 1.75,
        batch_size: int = 16,
        dirichlet_alpha: float = 0.7,
        dirichlet_eps: float = 0.25,
        cache_size: int = 65536,
    ) -> None:
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.batch_size = max(1, batch_size)
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.cache = EvalLRUCache(cache_size)

    def _eval_single(self, state: Connect4State) -> Tuple[np.ndarray, float, bool]:
        cached = self.cache.get(state.key)
        if cached is not None:
            return cached[0], cached[1], True
        enc = state.encode()[None, ...]
        lm = state.legal_mask()[None, ...]
        probs, vals = self.evaluator(enc, lm)
        p0 = probs[0]
        v0 = float(vals[0])
        self.cache.put(state.key, p0, v0)
        return p0, v0, False

    def search(
        self,
        state: Connect4State,
        num_simulations: int = 800,
        temperature: float = 0.0,
        add_dirichlet_noise: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> MCTSResult:
        if state.is_terminal:
            raise ValueError("Cannot run MCTS on a terminal state")

        root = _Node(state)
        priors, root_v, hit = self._eval_single(state)
        root.expand(priors, root_v)
        cache_hits = 1 if hit else 0

        if add_dirichlet_noise and len(root.legal_actions) > 1:
            gen = rng if rng is not None else np.random.default_rng()
            noise = gen.dirichlet([self.dirichlet_alpha] * len(root.legal_actions))
            noisy = list(root.priors)
            for idx, col in enumerate(root.legal_actions):
                noisy[col] = (1.0 - self.dirichlet_eps) * root.priors[col] + self.dirichlet_eps * float(noise[idx])
            s_noisy = max(1e-8, sum(noisy))
            root.priors = [v / s_noisy for v in noisy]

        sims_done = 0
        virtual_loss = 1.0

        while sims_done < num_simulations:
            batch_target = min(self.batch_size, num_simulations - sims_done)
            pending_paths: List[Tuple[List[Tuple[_Node, int]], _Node]] = []
            eval_nodes: List[_Node] = []
            seen_leaf_keys: Dict[int, Tuple[np.ndarray, float]] = {}

            for _ in range(batch_target):
                node = root
                path: List[Tuple[_Node, int]] = []

                while node.is_expanded and node.terminal_value is None:
                    action = node.select_action(self.c_puct)
                    # Apply virtual loss so concurrent trajectories in batch diversify
                    node.visit_counts[action] += 1
                    node.value_sums[action] -= virtual_loss
                    node.total_visits += 1
                    path.append((node, action))

                    child = node.children.get(action)
                    if child is None:
                        child = _Node(node.state.play(action))
                        node.children[action] = child
                    node = child

                if node.terminal_value is not None:
                    # Revert virtual loss and immediately backprop terminal outcome
                    self._revert_virtual_loss(path, virtual_loss)
                    self._backup(path, float(node.terminal_value))
                else:
                    cached = self.cache.get(node.state.key)
                    if cached is not None:
                        cache_hits += 1
                        if not node.is_expanded:
                            node.expand(cached[0], cached[1])
                        self._revert_virtual_loss(path, virtual_loss)
                        self._backup(path, cached[1])
                    else:
                        pending_paths.append((path, node))
                        if node.state.key not in seen_leaf_keys:
                            seen_leaf_keys[node.state.key] = (np.empty(0), 0.0)
                            eval_nodes.append(node)

            if eval_nodes:
                enc_batch = np.stack([n.state.encode() for n in eval_nodes], axis=0)
                lm_batch = np.stack([n.state.legal_mask() for n in eval_nodes], axis=0)
                probs_batch, vals_batch = self.evaluator(enc_batch, lm_batch)
                for idx, n in enumerate(eval_nodes):
                    p = probs_batch[idx]
                    v = float(vals_batch[idx])
                    self.cache.put(n.state.key, p, v)
                    seen_leaf_keys[n.state.key] = (p, v)

            for path, leaf in pending_paths:
                p, v = seen_leaf_keys[leaf.state.key]
                if not leaf.is_expanded:
                    leaf.expand(p, v)
                self._revert_virtual_loss(path, virtual_loss)
                self._backup(path, v)

            sims_done += batch_target

        legal_mask = state.legal_mask()
        visit_counts = np.array(root.visit_counts, dtype=np.int32)
        total_child_visits = int(visit_counts.sum())
        visit_probs = (
            (visit_counts.astype(np.float64) / total_child_visits).astype(np.float32)
            if total_child_visits > 0
            else (legal_mask / max(1.0, legal_mask.sum())).astype(np.float32)
        )
        pi = policy_from_visits(visit_counts, legal_mask, temperature=temperature)

        if temperature <= 1e-3:
            action = int(np.argmax(pi))
        else:
            gen = rng if rng is not None else np.random.default_rng()
            action = int(gen.choice(COLS, p=pi / pi.sum()))

        q_values = np.zeros(COLS, dtype=np.float32)
        puct_scores = np.zeros(COLS, dtype=np.float32)
        sqrt_n = math.sqrt(max(1, root.total_visits))
        for col in range(COLS):
            if visit_counts[col] > 0:
                q_values[col] = float(root.value_sums[col] / visit_counts[col])
            if legal_mask[col] > 0:
                puct_scores[col] = float(
                    q_values[col] + self.c_puct * float(root.priors[col]) * sqrt_n / (1.0 + visit_counts[col])
                )

        if visit_counts[action] > 0:
            expected_value = float(q_values[action])
        elif total_child_visits > 0:
            expected_value = float((visit_probs * q_values).sum())
        else:
            expected_value = root_v

        win_chance = float(np.clip((expected_value + 1.0) * 50.0, 0.0, 100.0))

        # Extract principal variation following most-visited children
        pv: List[int] = []
        cur: Optional[_Node] = root
        while cur is not None and cur.is_expanded and cur.terminal_value is None and len(pv) < 12:
            if sum(cur.visit_counts) <= 0:
                break
            best_c = max(range(COLS), key=lambda c: cur.visit_counts[c])
            pv.append(best_c)
            cur = cur.children.get(best_c)

        return MCTSResult(
            action=action,
            pi=pi,
            visit_counts=visit_counts,
            visit_probs=visit_probs,
            q_values=q_values,
            prior_probs=np.array(root.priors, dtype=np.float32),
            puct_scores=puct_scores,
            root_value=root_v,
            expected_value=expected_value,
            win_chance=win_chance,
            simulations=num_simulations,
            principal_variation=pv,
            cache_hits=cache_hits,
        )

    @staticmethod
    def _revert_virtual_loss(path: List[Tuple[_Node, int]], virtual_loss: float) -> None:
        for node, action in path:
            node.visit_counts[action] -= 1
            node.value_sums[action] += virtual_loss
            node.total_visits -= 1

    @staticmethod
    def _backup(path: List[Tuple[_Node, int]], leaf_value: float) -> None:
        # leaf_value is from the leaf's current player's perspective.
        # Negate at each edge walking back to the root.
        v = leaf_value
        for node, action in reversed(path):
            v = -v
            node.visit_counts[action] += 1
            node.value_sums[action] += v
            node.total_visits += 1


class BatchedSelfPlayMCTS:
    """Runs MCTS for a batch of root states using virtual-loss leaf batching and LRU caching."""

    def __init__(
        self,
        evaluator: EvaluatorFn,
        c_puct: float = 1.75,
        dirichlet_alpha: float = 0.7,
        dirichlet_eps: float = 0.25,
        leaves_per_step: int = 8,
        cache_size: int = 65536,
    ) -> None:
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.leaves_per_step = max(1, leaves_per_step)
        self.cache = EvalLRUCache(cache_size)

    def search_batch(
        self,
        states: List[Connect4State],
        num_simulations: int,
        temperatures: List[float],
        add_dirichlet_noise: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Tuple[int, np.ndarray, float]]:
        """Run MCTS across all `states` simultaneously.

        Returns list of (selected_action, pi, root_q_value) for each state.
        """
        if not states:
            return []
        gen = rng if rng is not None else np.random.default_rng()
        roots = [_Node(s) for s in states]

        # Batch expand all uncached roots at once
        uncached_roots: List[_Node] = []
        seen_root_keys: Dict[int, int] = {}
        for root in roots:
            cached = self.cache.get(root.state.key)
            if cached is not None:
                root.expand(cached[0], cached[1])
            elif root.state.key not in seen_root_keys:
                seen_root_keys[root.state.key] = len(uncached_roots)
                uncached_roots.append(root)

        if uncached_roots:
            enc = np.stack([r.state.encode() for r in uncached_roots], axis=0)
            lm = np.stack([r.state.legal_mask() for r in uncached_roots], axis=0)
            priors_batch, vals_batch = self.evaluator(enc, lm)
            for idx, r in enumerate(uncached_roots):
                self.cache.put(r.state.key, priors_batch[idx], float(vals_batch[idx]))
            for root in roots:
                if not root.is_expanded:
                    c_item = self.cache.get(root.state.key)
                    assert c_item is not None
                    root.expand(c_item[0], c_item[1])

        if add_dirichlet_noise:
            for root in roots:
                if len(root.legal_actions) > 1:
                    noise = gen.dirichlet([self.dirichlet_alpha] * len(root.legal_actions))
                    noisy = list(root.priors)
                    for idx, col in enumerate(root.legal_actions):
                        noisy[col] = (1.0 - self.dirichlet_eps) * root.priors[col] + self.dirichlet_eps * float(noise[idx])
                    s_n = max(1e-8, sum(noisy))
                    root.priors = [v / s_n for v in noisy]

        # Virtual-loss batched simulations across all games -> large GPU batches (256..1024)
        virtual_loss = 1.0
        sims_done = 0
        while sims_done < num_simulations:
            step_sims = min(self.leaves_per_step, num_simulations - sims_done)
            pending_paths: List[Tuple[List[Tuple[_Node, int]], _Node]] = []
            unique_nodes: List[_Node] = []
            key_to_idx: Dict[int, int] = {}

            for root in roots:
                for _ in range(step_sims):
                    node = root
                    path: List[Tuple[_Node, int]] = []
                    while node.is_expanded and node.terminal_value is None:
                        action = node.select_action(self.c_puct)
                        node.visit_counts[action] += 1
                        node.value_sums[action] -= virtual_loss
                        node.total_visits += 1
                        path.append((node, action))

                        child = node.children.get(action)
                        if child is None:
                            child = _Node(node.state.play(action))
                            node.children[action] = child
                        node = child

                    if node.terminal_value is not None:
                        MCTS._revert_virtual_loss(path, virtual_loss)
                        MCTS._backup(path, float(node.terminal_value))
                    else:
                        cached = self.cache.get(node.state.key)
                        if cached is not None:
                            if not node.is_expanded:
                                node.expand(cached[0], cached[1])
                            MCTS._revert_virtual_loss(path, virtual_loss)
                            MCTS._backup(path, cached[1])
                        else:
                            pending_paths.append((path, node))
                            k = node.state.key
                            if k not in key_to_idx:
                                key_to_idx[k] = len(unique_nodes)
                                unique_nodes.append(node)

            if unique_nodes:
                enc_b = np.stack([n.state.encode() for n in unique_nodes], axis=0)
                lm_b = np.stack([n.state.legal_mask() for n in unique_nodes], axis=0)
                p_b, v_b = self.evaluator(enc_b, lm_b)
                for idx, n in enumerate(unique_nodes):
                    self.cache.put(n.state.key, p_b[idx], float(v_b[idx]))

            for path, leaf in pending_paths:
                c_item = self.cache.get(leaf.state.key)
                assert c_item is not None
                p, v = c_item
                if not leaf.is_expanded:
                    leaf.expand(p, v)
                MCTS._revert_virtual_loss(path, virtual_loss)
                MCTS._backup(path, v)

            sims_done += step_sims

        results: List[Tuple[int, np.ndarray, float]] = []
        for i, root in enumerate(roots):
            lm_i = root.state.legal_mask()
            vc_arr = np.array(root.visit_counts, dtype=np.int32)
            pi = policy_from_visits(vc_arr, lm_i, temperature=temperatures[i])
            if temperatures[i] <= 1e-3:
                action = int(np.argmax(pi))
            else:
                action = int(gen.choice(COLS, p=pi / pi.sum()))
            n_a = root.visit_counts[action]
            q_val = float(root.value_sums[action] / n_a) if n_a > 0 else root.raw_value
            results.append((action, pi, q_val))
        return results

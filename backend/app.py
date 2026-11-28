"""FastAPI backend serving the Connect Four AlphaZero engine, MCTS X-ray, solver oracle, and web UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

from connect4_ai.game import COLS, Connect4State
from connect4_ai.mcts import MCTS, make_torch_evaluator
from connect4_ai.model import Connect4ResNet
from connect4_ai.solver import ExactSolver
from connect4_ai.trainer import load_checkpoint, record_showcase_game

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = Path(os.environ.get("CONNECT4_CKPT_DIR", ROOT_DIR / "checkpoints"))
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


class ModelManager:
    """Lazy-loads and caches checkpoints and their MCTS instances."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: Dict[str, Tuple[Connect4ResNet, Dict]] = {}
        self._mcts: Dict[str, MCTS] = {}
        book_path = self.checkpoint_dir / "opening_book.json"
        self.solver = ExactSolver(
            table_pow2=20,
            opening_book_path=book_path if book_path.exists() else None,
        )

    def list_checkpoints(self) -> List[Dict]:
        if not self.checkpoint_dir.exists():
            return []
        files = sorted(self.checkpoint_dir.glob("*.pt"))
        items = []
        for f in files:
            items.append(
                {
                    "name": f.stem,
                    "filename": f.name,
                    "size_kb": round(f.stat().st_size / 1024.0, 1),
                }
            )
        return items

    def get_mcts(self, checkpoint_name: Optional[str] = None) -> tuple[MCTS, Connect4ResNet, str]:
        name = checkpoint_name or "best"
        if name in self._mcts:
            model, _ = self._models[name]
            return self._mcts[name], model, name

        ckpt_path = self.checkpoint_dir / (name if name.endswith(".pt") else f"{name}.pt")
        if not ckpt_path.exists():
            # Fallback to untrained baseline if no checkpoint trained yet
            if name == "best":
                fallback_model = Connect4ResNet(num_res_blocks=4, channels=64).to(self.device)
                fallback_model.eval()
                mcts = MCTS(make_torch_evaluator(fallback_model, self.device), c_puct=1.75, batch_size=32)
                self._models["untrained"] = (fallback_model, {"iteration": 0})
                self._mcts["untrained"] = mcts
                return mcts, fallback_model, "untrained"
            raise HTTPException(status_code=404, detail=f"Checkpoint '{name}' not found")

        model, payload = load_checkpoint(ckpt_path, device=self.device)
        c_puct = float(payload.get("train_config", {}).get("c_puct", 1.75))
        mcts = MCTS(make_torch_evaluator(model, self.device), c_puct=c_puct, batch_size=32)
        self._models[name] = (model, payload)
        self._mcts[name] = mcts
        return mcts, model, name

    def reload_cache(self) -> None:
        self._models.clear()
        self._mcts.clear()


manager = ModelManager(CHECKPOINT_DIR)

app = FastAPI(title="Unbeatable Connect Four AI — AlphaZero")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    moves: List[int] = Field(default_factory=list)
    simulations: int = Field(default=800, ge=16, le=25000)
    checkpoint: Optional[str] = None
    include_solver: bool = True


class PlayStepRequest(BaseModel):
    moves: List[int] = Field(default_factory=list)
    simulations: int = Field(default=800, ge=16, le=25000)
    checkpoint: Optional[str] = None
    include_solver: bool = False


class LiveMatchRequest(BaseModel):
    ai_checkpoint: str = "best"
    opponent_checkpoint: str = "best"
    ai_simulations: int = Field(default=800, ge=50, le=5000)
    opponent_simulations: int = Field(default=2000, ge=50, le=5000)
    ai_plays_p1: bool = True
    opening_moves: List[int] = Field(default_factory=lambda: [2, 3])


def _state_from_moves(moves: List[int]) -> Connect4State:
    try:
        return Connect4State.from_moves(moves)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _serialize_state(state: Connect4State, moves: List[int]) -> Dict:
    return {
        "moves": moves,
        "ply": state.moves,
        "current_player": state.current_player,
        "grid": state.to_grid(),
        "legal_moves": state.legal_moves(),
        "is_terminal": state.is_terminal,
        "winner": state.winner,
        "winning_line": state.winning_line(),
    }


def _solver_payload(state: Connect4State, moves: List[int]) -> Dict:
    if state.is_terminal:
        return {"available": False, "exact": True, "reason": "Game is over"}
    can_exact = (state.key in manager.solver.opening_book) or (state.moves >= 10)
    if not can_exact:
        return {
            "available": False,
            "exact": False,
            "reason": f"Exact search activates at ply 10+ (currently ply {state.moves})",
        }
    res = manager.solver.analyze_moves_fast(moves)
    return {
        "available": True,
        "exact": res.exact,
        "score": res.score,
        "wdl": res.wdl,
        "best_move": res.best_move,
        "column_scores": {str(c): s for c, s in res.column_scores.items()},
        "nodes_searched": res.nodes_searched,
        "elapsed_ms": round(res.elapsed_ms, 2),
    }


def _mcts_payload(state: Connect4State, res) -> Dict:
    best_col = res.action
    landing_row = state.landing_row(best_col)
    visit_pcts = [round(float(x) * 100.0, 2) for x in res.visit_probs]
    return {
        "action": best_col,
        "landing_row": landing_row,
        "simulations": res.simulations,
        "visit_counts": [int(x) for x in res.visit_counts],
        "visit_probs": [round(float(x), 5) for x in res.visit_probs],
        "visit_pcts": visit_pcts,
        "chosen_visit_pct": round(float(res.visit_probs[best_col]) * 100.0, 1),
        "prior_probs": [round(float(x), 5) for x in res.prior_probs],
        "q_values": [round(float(x), 4) for x in res.q_values],
        "puct_scores": [round(float(x), 4) for x in res.puct_scores],
        "root_value": round(float(res.root_value), 4),
        "expected_value": round(float(res.expected_value), 4),
        "win_chance": round(float(res.win_chance), 1),
        "principal_variation": [int(c) for c in res.principal_variation],
        "cache_hits": int(res.cache_hits),
    }


@app.get("/api/health")
def health() -> Dict:
    cuda = torch.cuda.is_available()
    return {
        "status": "ok",
        "device": str(manager.device),
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "checkpoints": manager.list_checkpoints(),
        "opening_book_size": len(manager.solver.opening_book),
    }


@app.post("/api/analyze")
def analyze_position(req: AnalyzeRequest) -> Dict:
    state = _state_from_moves(req.moves)
    payload: Dict = {
        "state": _serialize_state(state, req.moves),
        "mcts": None,
        "solver": _solver_payload(state, req.moves) if req.include_solver else None,
    }
    if not state.is_terminal:
        t0 = time.perf_counter()
        mcts, _, ckpt_used = manager.get_mcts(req.checkpoint)
        res = mcts.search(state, num_simulations=req.simulations, temperature=0.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        m_dict = _mcts_payload(state, res)
        m_dict["elapsed_ms"] = round(elapsed_ms, 1)
        m_dict["checkpoint"] = ckpt_used
        payload["mcts"] = m_dict
    return payload


@app.post("/api/ai-move")
def ai_move(req: PlayStepRequest) -> Dict:
    state = _state_from_moves(req.moves)
    if state.is_terminal:
        raise HTTPException(status_code=400, detail="Game is already over")

    t0 = time.perf_counter()
    mcts, _, ckpt_used = manager.get_mcts(req.checkpoint)
    res = mcts.search(state, num_simulations=req.simulations, temperature=0.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    next_state = state.play(res.action)
    next_moves = [*req.moves, res.action]
    m_dict = _mcts_payload(state, res)
    m_dict["elapsed_ms"] = round(elapsed_ms, 1)
    m_dict["checkpoint"] = ckpt_used

    return {
        "played_col": res.action,
        "state_before": _serialize_state(state, req.moves),
        "state": _serialize_state(next_state, next_moves),
        "mcts": m_dict,
        "solver_before": _solver_payload(state, req.moves) if req.include_solver else None,
    }


@app.post("/api/solver-move")
def solver_move(req: PlayStepRequest) -> Dict:
    state = _state_from_moves(req.moves)
    if state.is_terminal:
        raise HTTPException(status_code=400, detail="Game is already over")
    can_exact = (state.key in manager.solver.opening_book) or (state.moves >= 10)
    if not can_exact:
        raise HTTPException(
            status_code=409,
            detail=f"Exact solver activates at ply 10+ unless position is in opening book (ply {state.moves})",
        )
    res = manager.solver.analyze_moves_fast(req.moves)
    assert res.best_move is not None
    next_state = state.play(res.best_move)
    return {
        "played_col": res.best_move,
        "state": _serialize_state(next_state, [*req.moves, res.best_move]),
        "solver": {
            "available": True,
            "exact": True,
            "score": res.score,
            "wdl": res.wdl,
            "best_move": res.best_move,
            "column_scores": {str(c): s for c, s in res.column_scores.items()},
            "nodes_searched": res.nodes_searched,
            "elapsed_ms": round(res.elapsed_ms, 2),
        },
    }


@app.get("/api/training-history")
def training_history() -> Dict:
    hist_path = CHECKPOINT_DIR / "training_history.json"
    if not hist_path.exists():
        return {"available": False, "history": []}
    data = json.loads(hist_path.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.get("/api/showcase-games")
def showcase_games() -> Dict:
    games_path = CHECKPOINT_DIR / "showcase_games.json"
    if not games_path.exists():
        return {"available": False, "games": []}
    games = json.loads(games_path.read_text(encoding="utf-8"))
    return {"available": True, "games": games}


@app.post("/api/benchmark/match")
def run_live_match(req: LiveMatchRequest) -> Dict:
    _, ai_model, _ = manager.get_mcts(req.ai_checkpoint)
    _, opp_model, _ = manager.get_mcts(req.opponent_checkpoint)
    game = record_showcase_game(
        strong_model=ai_model,
        opponent_model=opp_model,
        strong_sims=req.ai_simulations,
        opponent_sims=req.opponent_simulations,
        strong_plays_p1=req.ai_plays_p1,
        c_puct=1.75,
        device=manager.device,
        title=f"{req.ai_checkpoint} ({req.ai_simulations} sims) vs {req.opponent_checkpoint} ({req.opponent_simulations} sims)",
        subtitle="Live generated benchmark match",
        opening_moves=req.opening_moves,
    )
    return {"game": game}


# Serve built React frontend if present
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = FRONTEND_DIST / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")

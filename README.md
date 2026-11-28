# Unbeatable Connect Four AI (AlphaZero + Exact Solver)

An end-to-end AI/ML implementation of **AlphaZero self-play reinforcement learning** shrunk down to **Connect Four**, paired with an **exact bitboard Negamax solver** and an interactive dark-mode web dashboard that runs **both on GPU/FastAPI and 100% client-side in any phone or desktop browser**.

## Live Deployment Modes

1. **Static Web App (GitHub Pages / Vercel / Netlify — Works on Android, iOS, Desktop with Zero Backend)**
   - The trained PyTorch `Connect4ResNet` (`checkpoints/best.pt`) is exported with folded BatchNorm weights (`1.52 MB` binary) to `frontend/public/model/`.
   - When no FastAPI backend is reachable, the React app automatically switches to an **on-device Web Worker** executing the pure `Float32Array` ResNet, PUCT MCTS, and exact bitboard solver directly inside the visitor's browser.
   - Pushing to `main` automatically triggers [deploy-pages.yml](.github/workflows/deploy-pages.yml) to build and deploy `frontend/dist` to GitHub Pages (enable **Settings → Pages → Source: GitHub Actions**).
2. **Full Python Backend (Local GPU or Hugging Face Spaces / Render Docker)**
   - Runs `backend/app.py` with full PyTorch checkpoint switching (`iter_000` through `best`), live GPU match generation, and high-simulation rollouts (`20,000` simulated futures).
   - Deploy directly with the included [Dockerfile](Dockerfile) (`PORT=7860` ready for Hugging Face Spaces).

## Architecture

- **`connect4_ai/game.py`**: 64-bit bitboard Connect Four engine (`7x6` with sentinel guard bits, $O(1)$ bitwise win checks, collision-free 49-bit state keys, horizontal symmetry augmentation, and `(3, 6, 7)` canonical neural encodings).
- **`connect4_ai/model.py`**: Dual-headed Residual CNN (`Connect4ResNet`) trained with the AlphaZero objective:
  $$l = (z - v)^2 - \pi^\top \log \mathbf{p} + c \|\theta\|^2$$
- **`connect4_ai/mcts.py`**: PUCT Monte Carlo Tree Search (`MCTS` + lockstep `BatchedSelfPlayMCTS` with virtual-loss leaf batching for high-throughput GPU self-play):
  $$a^* = \arg\max_a \left[ Q(s, a) + c P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]$$
  $$\pi(a \mid s) = \frac{N(s, a)^{1/\tau}}{\sum_b N(s, b)^{1/\tau}}$$
- **`connect4_ai/solver.py` & `connect4_ai/fast_solver.mjs`**: Exact Pascal-Pons bitboard Negamax Alpha-Beta solver with null-window binary search, non-losing move filtering, and transposition table to benchmark AlphaZero against optimal play.
- **`connect4_ai/trainer.py` & `connect4_ai/export_browser.py`**: Self-play RL loop, solver evaluation suite, match recorder, and BatchNorm-folded browser weight exporter.
- **`backend/app.py` & `frontend/`**: FastAPI server + React/Vite dark-mode UI featuring live MCTS rollout bars (*"the move it found"*), win-confidence game replay (*"AI's win confidence, one real game"*), training/solver telemetry, and live KaTeX equation inspector.

## Local Quick Start

```powershell
# 1. Run unit & API tests
.\.venv\Scripts\python.exe -m pytest -v

# 2. (Optional) Train further on GPU & refresh browser export
.\.venv\Scripts\python.exe -m connect4_ai.train_cli --iterations 24 --games-per-iter 128 --parallel-games 128 --mcts-sims 160
.\.venv\Scripts\python.exe -m connect4_ai.export_browser

# 3. Build frontend & launch web dashboard
Set-Location frontend; npm run build; Set-Location ..
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

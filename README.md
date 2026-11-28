# Unbeatable Connect Four AI — AlphaZero & Exact Solver

[![Live Demo](https://img.shields.io/badge/Live_Demo-Play_Now-2dd4bf?style=for-the-badge&logo=githubpages&logoColor=white)](https://devchoksey.github.io/connect4-alphazero/)
[![Deploy to GitHub Pages](https://github.com/DevChoksey/connect4-alphazero/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/DevChoksey/connect4-alphazero/actions/workflows/deploy-pages.yml)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15_CUDA-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React_19-Vite-61dafb?style=flat-square&logo=react&logoColor=black)

An end-to-end **AlphaZero self-play reinforcement learning** system trained from scratch on Connect Four (`NVIDIA GeForce RTX 4050 Laptop GPU`), quantitatively benchmarked against an **exact 64-bit bitboard Negamax solver**, and deployed as an interactive web app that runs **both on a FastAPI/PyTorch server and 100% client-side in any mobile or desktop browser**.

👉 **Live Interactive App (Android / iOS / Desktop):** **[devchoksey.github.io/connect4-alphazero](https://devchoksey.github.io/connect4-alphazero/)**

---

## Key Features

- **Play & Live MCTS X-Ray (*"the move it found"*)**: Interactive `7×6` Connect Four board with column visit-distribution bars directly above the slots, principal variation preview, and an optional **Exact Solver Ground Truth** overlay (`W+score` / `D0` / `L-score`) starting from ply `10+`.
- **Win Confidence Replay (*"AI's win confidence, one real game"*)**: Scrub through recorded self-play and checkpoint matches (or simulate new matches live) with inflection callouts (`losing`, `finds a forced win`) and clickable move-snapshot mini-boards.
- **Training & Exact Solver Telemetry**: Visualizes self-play training loss alongside WDL (Win/Draw/Loss) and exact-move agreement against an exact game-tree oracle across iterations `0..14`.
- **AlphaZero Equations Lab**: Live KaTeX breakdown of PUCT action selection, temperature-scaled policy $\pi(a \mid s)$ with an interactive $\tau$ slider, and the dual-head loss function plugged into the current board's root search statistics.
- **Zero-Backend Browser Inference**: Folds BatchNorm2d parameters into Conv2d layers (`1.58 MB` raw `Float32Array` binary) and runs MCTS + exact bitboard search inside a dedicated Web Worker when hosted statically on GitHub Pages.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Training["Self-Play RL Pipeline (RTX 4050 CUDA)"]
        SP["BatchedSelfPlayMCTS\n(96 parallel games, virtual-loss leaf batching)"] --> RB["Replay Buffer + Horizontal Flip\n(61,264 augmented positions)"]
        RB --> NN["Connect4ResNet\n(4 ResBlocks x 64ch, 397,907 params)"]
        NN --> AR["Arena Gating + Exact Solver Eval"]
    end

    subgraph Export["Cross-Platform Serving"]
        NN -->|BatchNorm Folding| BIN["best_weights.bin (1.58 MB)\nbest_manifest.json"]
        NN -->|PyTorch Checkpoint| API["FastAPI + PyTorch Server\n(backend/app.py)"]
    end

    subgraph Client["React + Vite Web App (Desktop & Mobile)"]
        API -->|Local GPU / Docker| UI["Interactive MCTS & Replay UI"]
        BIN -->|Static Fallback (GitHub Pages)| WW["Web Worker\n(Float32Array ResNet + MCTS + Exact Solver)"]
        WW --> UI
    end
```

---

## Verified Training & Exact Solver Results

Trained from random initialization (`Iter 0`) across **14 self-play iterations** (`1,344` self-play games, `61,264` symmetry-augmented samples, `140` MCTS simulations/move) in **`183.6s`** on an **NVIDIA GeForce RTX 4050 Laptop GPU** (`PyTorch 2.15.0+cu132`):

| Iteration | Total Loss $l$ | Value MSE | Policy CE | Win Rate vs Random | Raw Policy Net WDL | MCTS + NN Optimal WDL | MCTS Exact Best Move |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0 (Untrained)** | — | — | — | `90.0%` | `35.0%` | `77.5%` | `72.5%` |
| **2** | `2.1397` | `0.3775` | `1.6712` | `100.0%` | `50.0%` | `87.5%` | `82.5%` |
| **6** | `1.4754` | `0.2772` | `1.0891` | `100.0%` | `42.5%` | `90.0%` | `80.0%` |
| **10** | `1.3017` | `0.2815` | `0.8970` | `100.0%` | `60.0%` | `85.0%` | `75.0%` |
| **14 (Final)** | **`1.2044`** | **`0.2789`** | **`0.8021`** | **`100.0%`** | **`65.0%`** | **`87.5%`** | **`80.0%`** |

> **Solver Benchmark Protocol**: Evaluated on 40 non-trivial midgame positions (`11–16` plies) filtered so not every legal column preserves optimal WDL, labeled to exact distance-to-mate perfection using the Pascal-Pons bitboard Negamax solver.

### Engineering Optimizations Measured
- **GPU Batching & WDDM Transfer Reduction**: Packing logits + values into a single host-device roundtrip and collecting `8` virtual-loss leaves per game across parallel games boosted RTX 4050 inference throughput from `533 states/sec` (`bs=16`) to **`10,942 states/sec`** (`bs=512`, **20.5× speedup**).
- **Exact Solver Acceleration**: Combines a Python 64-bit bitboard solver (`ply 18+`) with a split-32-bit Node.js V8 exact solver (`connect4_ai/fast_solver.mjs`) for sub-second midgame column scoring (`ply 10–17`).
- **Numerical Parity**: Automated tests (`pytest`, **14/14 passing**) verify the folded JS `Float32Array` `BrowserResNet` matches PyTorch `best.pt` within `max_prior_diff < 1e-6` and `max_value_diff < 4e-6`.

---

## Core Mathematics Implemented

1. **AlphaZero Loss** (`connect4_ai/model.py`):
   $$l = (z - v)^2 - \pi^\top \log \mathbf{p} + c \|\theta\|^2$$
2. **PUCT Tree Selection** (`connect4_ai/mcts.py`):
   $$a^* = \arg\max_a \left[ Q(s, a) + c P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]$$
3. **Temperature-Scaled Policy** (`connect4_ai/mcts.py`):
   $$\pi(a \mid s) = \frac{N(s, a)^{1/\tau}}{\sum_b N(s, b)^{1/\tau}}$$

---

## Project Structure

```text
├── connect4_ai/
│   ├── game.py            # 64-bit Pascal-Pons bitboard engine & (3, 6, 7) lookup encoding
│   ├── model.py           # Connect4ResNet (policy + value heads) & AlphaZero loss
│   ├── mcts.py            # PUCT MCTS + lockstep BatchedSelfPlayMCTS + LRU cache
│   ├── solver.py          # Exact bitboard Negamax Alpha-Beta solver + transposition table
│   ├── fast_solver.mjs    # Split 28/21-bit Node.js V8 exact solver accelerator
│   ├── trainer.py         # Self-play RL loop, arena gating, solver eval, match recorder
│   ├── export_browser.py  # BatchNorm-folding Float32 exporter for standalone browser play
│   └── train_cli.py       # Training CLI entrypoint
├── backend/
│   └── app.py             # FastAPI API server + SPA static host
├── frontend/
│   └── src/
│       ├── engine/        # Pure JS Float32Array ResNet, Bitboard MCTS, Exact Solver, Web Worker
│       └── components/    # MCTS Board, Confidence Replay, Training Charts, KaTeX Math Lab
├── checkpoints/           # Trained weights (iter_000..iter_014, best.pt) & telemetry JSONs
├── tests/                 # 14 unit, solver-parity, JS-export, and FastAPI integration tests
├── Dockerfile             # Container ready for Hugging Face Spaces / Render
└── .github/workflows/     # Automated GitHub Pages CI/CD pipeline
```

---

## Local Setup & Commands

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run the full verification suite (14 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 3. Launch the FastAPI + GPU/CPU dashboard locally
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8001

# 4. (Optional) Train further on GPU & update browser export
.\.venv\Scripts\python.exe -m connect4_ai.train_cli --iterations 30 --games-per-iter 128 --parallel-games 128 --mcts-sims 200
.\.venv\Scripts\python.exe -m connect4_ai.export_browser
Set-Location frontend; npm ci && npm run build
```

---

## Author & Contact

**Dev Choksey**
- **Email**: [chokseydev@gmail.com](mailto:chokseydev@gmail.com)
- **WhatsApp**: [+91 8989535387](https://wa.me/918989535387)
- **LinkedIn**: [linkedin.com/in/dev-choksey-337982322](https://www.linkedin.com/in/dev-choksey-337982322)
- **Instagram**: [@im.____dev](https://www.instagram.com/im.____dev/)
- **GitHub**: [github.com/DevChoksey](https://github.com/DevChoksey)

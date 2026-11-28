import { BrowserResNet } from './resnet.js';
import { BrowserExactSolver, BrowserMCTS, Connect4Board } from './connect4.js';

let mcts = null;
let solver = null;
let initPromise = null;

async function ensureReady(baseUrl) {
  if (mcts) return;
  if (!initPromise) {
    initPromise = (async () => {
      const manifestUrl = new URL('model/best_manifest.json', baseUrl).toString();
      const weightsUrl = new URL('model/best_weights.bin', baseUrl).toString();
      const [manifest, weightsBuf] = await Promise.all([
        fetch(manifestUrl).then((r) => {
          if (!r.ok) throw new Error(`Failed to fetch ${manifestUrl}`);
          return r.json();
        }),
        fetch(weightsUrl).then((r) => {
          if (!r.ok) throw new Error(`Failed to fetch ${weightsUrl}`);
          return r.arrayBuffer();
        }),
      ]);
      const net = new BrowserResNet(manifest, weightsBuf);
      mcts = new BrowserMCTS(net);
      solver = new BrowserExactSolver(21);
    })();
  }
  await initPromise;
}

self.onmessage = async (event) => {
  const { id, action, payload } = event.data;
  try {
    await ensureReady(payload.baseUrl);
    const board = Connect4Board.fromMoves(payload.moves || []);

    if (action === 'analyze') {
      const state = board.serialize(payload.moves || []);
      const mctsRes = board.isTerminal ? null : mcts.search(board, payload.simulations || 400);
      const solverRes = payload.include_solver ? solver.analyze(board) : null;
      self.postMessage({ id, ok: true, data: { state, mcts: mctsRes, solver: solverRes } });
    } else if (action === 'ai-move') {
      if (board.isTerminal) throw new Error('Game is already over');
      const mctsRes = mcts.search(board, payload.simulations || 400);
      const nextBoard = board.play(mctsRes.action);
      const nextMoves = [...(payload.moves || []), mctsRes.action];
      const solverBefore = payload.include_solver ? solver.analyze(board) : null;
      self.postMessage({
        id,
        ok: true,
        data: {
          played_col: mctsRes.action,
          state_before: board.serialize(payload.moves || []),
          state: nextBoard.serialize(nextMoves),
          mcts: mctsRes,
          solver_before: solverBefore,
        },
      });
    } else if (action === 'solver-move') {
      const sRes = solver.analyze(board);
      if (!sRes.available) throw new Error(sRes.reason || 'Exact solver unavailable');
      const nextBoard = board.play(sRes.best_move);
      const nextMoves = [...(payload.moves || []), sRes.best_move];
      self.postMessage({
        id,
        ok: true,
        data: {
          played_col: sRes.best_move,
          state: nextBoard.serialize(nextMoves),
          solver: sRes,
        },
      });
    } else if (action === 'benchmark-match') {
      const strongSims = payload.ai_simulations || 400;
      const oppSims = payload.opponent_simulations || 800;
      const opening = payload.opening_moves || [2, 3];
      let b = Connect4Board.fromMoves(opening);
      const movesLog = [];
      const series = [];
      let aiMoveNum = 0;

      while (!b.isTerminal) {
        const isAi = (b.moves & 1) === 0;
        const sims = isAi ? strongSims : oppSims;
        const res = mcts.search(b, sims);
        const col = res.action;
        const landingRow = b.landingRow(col);
        const nextB = b.play(col);
        if (isAi) {
          aiMoveNum++;
          series.push({
            ai_move: aiMoveNum,
            ply: b.moves + 1,
            win_chance: res.win_chance,
            expected_value: res.expected_value,
            chosen_col: col,
            visit_probs: res.visit_probs,
            grid: nextB.toGrid(),
          });
        }
        movesLog.push({
          ply: b.moves + 1,
          player: b.currentPlayer,
          is_ai: isAi,
          col,
          landing_row: landingRow,
          win_chance: res.win_chance,
          visit_probs: res.visit_probs,
          visit_counts: res.visit_counts,
          prior_probs: res.prior_probs,
          simulations: sims,
          grid_before: b.toGrid(),
          grid_after: nextB.toGrid(),
        });
        b = nextB;
      }

      self.postMessage({
        id,
        ok: true,
        data: {
          game: {
            title: `AlphaZero On-Device (${strongSims} sims) vs ${oppSims}-sim Opponent`,
            subtitle: 'Live generated match inside your browser',
            ai_player: 1,
            winner: b.winner,
            winning_line: b.winningLine(),
            total_plies: b.moves,
            final_grid: b.toGrid(),
            ai_confidence_series: series,
            moves: movesLog,
          },
        },
      });
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};

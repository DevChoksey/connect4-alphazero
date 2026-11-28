import React, { useCallback, useEffect, useState } from 'react';
import { Activity, Cpu, Play, RotateCcw, Sigma, Sparkles, Trophy, Undo2 } from 'lucide-react';
import { BoardWithMCTS } from './components/BoardWithMCTS.jsx';
import { ConfidenceChart } from './components/ConfidenceChart.jsx';
import { TrainingCharts } from './components/TrainingCharts.jsx';
import { MathLab } from './components/MathLab.jsx';
import { DeveloperFooter } from './components/DeveloperFooter.jsx';
import { apiClient } from './engine/apiClient.js';

const EMPTY_GRID = Array.from({ length: 6 }, () => Array(7).fill(0));

export default function App() {
  const [activeTab, setActiveTab] = useState('arena');
  const [health, setHealth] = useState(null);
  const [historyData, setHistoryData] = useState(null);
  const [showcaseGames, setShowcaseGames] = useState([]);
  const [selectedShowcaseIdx, setSelectedShowcaseIdx] = useState(0);
  const [replayStepIdx, setReplayStepIdx] = useState(null);

  // Arena game state
  const [moves, setMoves] = useState([]);
  const [boardState, setBoardState] = useState({
    grid: EMPTY_GRID,
    ply: 0,
    current_player: 1,
    legal_moves: [0, 1, 2, 3, 4, 5, 6],
    is_terminal: false,
    winner: null,
    winning_line: null,
  });
  const [mctsInfo, setMctsInfo] = useState(null);
  const [solverInfo, setSolverInfo] = useState(null);
  const [liveConfidenceSeries, setLiveConfidenceSeries] = useState([]);

  // Settings
  const [simulations, setSimulations] = useState(800);
  const [checkpoint, setCheckpoint] = useState('best');
  const [humanSide, setHumanSide] = useState(1); // 1 = P1, 2 = P2, 0 = Watch AI vs AI
  const [showSolverOverlay, setShowSolverOverlay] = useState(true);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const fetchMeta = useCallback(async () => {
    try {
      const [hRes, tRes, sRes] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getTrainingHistory(),
        apiClient.getShowcaseGames(),
      ]);
      setHealth(hRes);
      setHistoryData(tRes);
      if (sRes.available && sRes.games) {
        setShowcaseGames(sRes.games);
        if (sRes.games.length > 0 && sRes.games[0].moves.length > 0) {
          setReplayStepIdx(sRes.games[0].moves.length - 1);
        }
      }
      return hRes;
    } catch (err) {
      setErrorMsg('Failed to initialize AI engine.');
      return null;
    }
  }, []);

  const analyzeBoard = useCallback(
    async (moveList, sims = simulations, ckpt = checkpoint) => {
      setBusy(true);
      setErrorMsg('');
      try {
        const data = await apiClient.analyze({
          moves: moveList,
          simulations: sims,
          checkpoint: ckpt,
          include_solver: true,
        });
        setBoardState(data.state);
        setMctsInfo(data.mcts);
        setSolverInfo(data.solver);
        return data;
      } catch (err) {
        setErrorMsg(String(err));
        return null;
      } finally {
        setBusy(false);
      }
    },
    [simulations, checkpoint]
  );

  useEffect(() => {
    (async () => {
      const h = await fetchMeta();
      const initialSims = h?.mode === 'browser' ? 250 : 800;
      setSimulations(initialSims);
      await analyzeBoard([], initialSims, 'best');
    })();
  }, []);

  const triggerAiMove = useCallback(
    async (currentMoves, sims = simulations, ckpt = checkpoint, curSeries = liveConfidenceSeries) => {
      setBusy(true);
      setErrorMsg('');
      try {
        const data = await apiClient.aiMove({
          moves: currentMoves,
          simulations: sims,
          checkpoint: ckpt,
          include_solver: true,
        });
        const nextMoves = data.state.moves;
        setMoves(nextMoves);
        setBoardState(data.state);
        setMctsInfo(data.mcts);
        setSolverInfo(data.solver_before);

        const nextSeries = [
          ...curSeries,
          {
            ai_move: curSeries.length + 1,
            ply: nextMoves.length,
            win_chance: data.mcts.win_chance,
            grid: data.state.grid,
          },
        ];
        setLiveConfidenceSeries(nextSeries);

        if (!data.state.is_terminal) {
          const anal = await apiClient.analyze({
            moves: nextMoves,
            simulations: Math.min(sims, 250),
            checkpoint: ckpt,
            include_solver: true,
          });
          setSolverInfo(anal.solver);
        }
        return data;
      } catch (err) {
        setErrorMsg(String(err));
        return null;
      } finally {
        setBusy(false);
      }
    },
    [simulations, checkpoint, liveConfidenceSeries]
  );

  const handleHumanDrop = async (col) => {
    if (busy || boardState.is_terminal) return;
    const nextMoves = [...moves, col];
    setMoves(nextMoves);
    const anal = await analyzeBoard(nextMoves);
    if (anal && !anal.state.is_terminal && humanSide !== 0) {
      await triggerAiMove(nextMoves, simulations, checkpoint, liveConfidenceSeries);
    }
  };

  const resetGame = async (newHumanSide = humanSide) => {
    setHumanSide(newHumanSide);
    setMoves([]);
    setLiveConfidenceSeries([]);
    const anal = await analyzeBoard([], simulations, checkpoint);
    if (newHumanSide === 2 && anal && !anal.state.is_terminal) {
      await triggerAiMove([], simulations, checkpoint, []);
    }
  };

  const handleUndo = async () => {
    if (busy || moves.length === 0) return;
    const stepBack = humanSide === 0 ? 1 : Math.min(2, moves.length);
    const trimmed = moves.slice(0, moves.length - stepBack);
    setMoves(trimmed);
    setLiveConfidenceSeries((prev) => prev.slice(0, Math.max(0, prev.length - 1)));
    await analyzeBoard(trimmed);
  };

  const handleSolverMove = async () => {
    if (busy || boardState.is_terminal || !solverInfo?.available) return;
    setBusy(true);
    setErrorMsg('');
    try {
      const data = await apiClient.solverMove({ moves, simulations, checkpoint });
      const nextMoves = data.state.moves;
      setMoves(nextMoves);
      setBoardState(data.state);
      if (!data.state.is_terminal) {
        await analyzeBoard(nextMoves, simulations, checkpoint);
      }
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSimulateLiveMatch = async () => {
    setBusy(true);
    setErrorMsg('');
    try {
      const isBrowser = health?.mode === 'browser';
      const data = await apiClient.benchmarkMatch({
        ai_checkpoint: checkpoint,
        opponent_checkpoint: checkpoint,
        ai_simulations: isBrowser ? 250 : 600,
        opponent_simulations: isBrowser ? 600 : 1500,
        ai_plays_p1: true,
        opening_moves: [Math.floor(Math.random() * 3) + 2, 3],
      });
      setShowcaseGames((prev) => [data.game, ...prev]);
      setSelectedShowcaseIdx(0);
      setReplayStepIdx(data.game.moves.length - 1);
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusy(false);
    }
  };

  const currentShowcase = showcaseGames[selectedShowcaseIdx] || null;
  const activeReplayMove =
    currentShowcase && replayStepIdx !== null
      ? currentShowcase.moves[Math.min(replayStepIdx, currentShowcase.moves.length - 1)]
      : null;

  const statusText = boardState.is_terminal
    ? boardState.winner === 0
      ? 'Draw Game'
      : boardState.winner === 1
      ? 'Player 1 (Coral) Wins!'
      : 'Player 2 (Gold) Wins!'
    : boardState.current_player === 1
    ? 'Player 1 (Coral) to Move'
    : 'Player 2 (Gold) to Move';

  const ckpts = health?.checkpoints || [{ name: 'best' }];

  return (
    <div className="app-shell">
      <header className="hero-header">
        <div>
          <h1 className="hero-title">Unbeatable Connect Four AI</h1>
          <p className="hero-subtitle">
            AlphaZero self-play reinforcement learning on a consumer GPU — verified against an exact game-tree solver.
          </p>
        </div>
        <div className="status-pills">
          <span className="pill mint">
            <Cpu size={14} />
            {health?.gpu_name || health?.device || 'Connecting...'}
          </span>
          <span className="pill">
            Checkpoint: <strong className="mono">{checkpoint}</strong>
          </span>
        </div>
      </header>

      <nav className="nav-tabs">
        <button
          type="button"
          className={`tab-btn ${activeTab === 'arena' ? 'active' : ''}`}
          onClick={() => setActiveTab('arena')}
        >
          <Play size={15} />
          Play & Live MCTS X-Ray
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === 'replay' ? 'active' : ''}`}
          onClick={() => setActiveTab('replay')}
        >
          <Activity size={15} />
          Win Confidence Replay
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === 'training' ? 'active' : ''}`}
          onClick={() => setActiveTab('training')}
        >
          <Trophy size={15} />
          Training & Solver Benchmark
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === 'math' ? 'active' : ''}`}
          onClick={() => setActiveTab('math')}
        >
          <Sigma size={15} />
          AlphaZero Equations Lab
        </button>
      </nav>

      {errorMsg && (
        <div className="card" style={{ borderColor: 'var(--coral)', marginBottom: 16, padding: 12 }}>
          <span style={{ color: 'var(--coral)', fontSize: '0.86rem' }}>{errorMsg}</span>
        </div>
      )}

      {activeTab === 'arena' && (
        <div className="arena-grid">
          <BoardWithMCTS
            grid={boardState.grid}
            currentPlayer={boardState.current_player}
            legalMoves={boardState.legal_moves}
            mcts={mctsInfo}
            solver={solverInfo}
            showSolverOverlay={showSolverOverlay}
            winningLine={boardState.winning_line}
            isInteractive={!busy && !boardState.is_terminal}
            onColumnClick={handleHumanDrop}
            title="the move it found"
          />

          <div className="stack">
            <div className="card stack">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <h3 className="card-title">{statusText}</h3>
                  <p className="card-subtitle">
                    Ply {boardState.ply} • {humanSide === 1 ? 'You play Coral (1st)' : humanSide === 2 ? 'You play Gold (2nd)' : 'Sandbox Analysis Mode'}
                  </p>
                </div>
                {busy && <span className="pill mint">Searching futures...</span>}
              </div>

              <div className="controls-row">
                <div className="field-group">
                  <span className="field-label">Simulated Futures</span>
                  <select
                    className="select-input mono"
                    value={simulations}
                    onChange={(e) => setSimulations(Number(e.target.value))}
                  >
                    <option value={100}>100 sims (instant)</option>
                    <option value={250}>250 sims (mobile / fast)</option>
                    <option value={400}>400 sims</option>
                    <option value={800}>800 sims (AlphaZero default)</option>
                    <option value={2000}>2,000 sims (deep)</option>
                    {health?.mode !== 'browser' && (
                      <>
                        <option value={5000}>5,000 sims (master)</option>
                        <option value={20000}>20,000 sims (poster match)</option>
                      </>
                    )}
                  </select>
                </div>

                <div className="field-group">
                  <span className="field-label">Model Checkpoint</span>
                  <select
                    className="select-input mono"
                    value={checkpoint}
                    onChange={(e) => {
                      const nextCkpt = e.target.value;
                      setCheckpoint(nextCkpt);
                      analyzeBoard(moves, simulations, nextCkpt);
                    }}
                  >
                    {ckpts.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field-group">
                  <span className="field-label">Role</span>
                  <select
                    className="select-input"
                    value={humanSide}
                    onChange={(e) => resetGame(Number(e.target.value))}
                  >
                    <option value={1}>Human 1st vs AI</option>
                    <option value={2}>Human 2nd vs AI</option>
                    <option value={0}>Free Analysis Board</option>
                  </select>
                </div>
              </div>

              <div className="controls-row">
                <button
                  type="button"
                  className="btn primary"
                  disabled={busy || boardState.is_terminal}
                  onClick={() => triggerAiMove(moves)}
                >
                  <Sparkles size={15} />
                  Let AI Move
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={busy || boardState.is_terminal || !solverInfo?.available}
                  onClick={handleSolverMove}
                  title="Have the Exact Connect Four Solver play the mathematically optimal move (ply 10+)"
                >
                  Let Solver Move
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={busy || boardState.is_terminal}
                  onClick={() => analyzeBoard(moves)}
                >
                  Run MCTS X-Ray
                </button>
                <button type="button" className="btn" disabled={busy || moves.length === 0} onClick={handleUndo}>
                  <Undo2 size={15} />
                  Undo
                </button>
                <button type="button" className="btn" disabled={busy} onClick={() => resetGame(humanSide)}>
                  <RotateCcw size={15} />
                  Reset
                </button>
              </div>

              <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.84rem', color: 'var(--text-secondary)', cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={showSolverOverlay}
                  onChange={(e) => setShowSolverOverlay(e.target.checked)}
                />
                Show Exact Solver Ground Truth per column ({solverInfo?.available ? `exact in ${solverInfo.elapsed_ms} ms` : solverInfo?.reason || 'activates ply 10+'})
              </label>

              {mctsInfo?.principal_variation?.length > 0 && (
                <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                  Principal Variation (1-indexed cols):{' '}
                  <span className="mono" style={{ color: 'var(--mint)' }}>
                    {mctsInfo.principal_variation.map((c) => c + 1).join(' → ')}
                  </span>
                </div>
              )}
            </div>

            <ConfidenceChart
              series={liveConfidenceSeries}
              finalGrid={boardState.is_terminal ? boardState.grid : null}
              winningLine={boardState.winning_line}
              winner={boardState.winner}
              title="AI's win confidence, live game"
              subtitle={`AlphaZero (${simulations.toLocaleString()} simulated futures)`}
            />
          </div>
        </div>
      )}

      {activeTab === 'replay' && (
        <div className="stack">
          <div className="card controls-row" style={{ justifyContent: 'space-between' }}>
            <div className="controls-row">
              {showcaseGames.map((g, idx) => (
                <button
                  key={idx}
                  type="button"
                  className={`tab-btn ${selectedShowcaseIdx === idx ? 'active' : ''}`}
                  onClick={() => {
                    setSelectedShowcaseIdx(idx);
                    setReplayStepIdx(g.moves.length - 1);
                  }}
                >
                  {g.title}
                </button>
              ))}
            </div>
            <button type="button" className="btn primary" disabled={busy} onClick={handleSimulateLiveMatch}>
              <Sparkles size={15} />
              {busy ? 'Simulating Match...' : 'Simulate Fresh Match on GPU'}
            </button>
          </div>

          {currentShowcase && (
            <div className="arena-grid">
              <BoardWithMCTS
                grid={activeReplayMove ? activeReplayMove.grid_after : currentShowcase.final_grid}
                highlightCell={
                  activeReplayMove && replayStepIdx !== currentShowcase.moves.length - 1
                    ? { row: activeReplayMove.landing_row, col: activeReplayMove.col }
                    : null
                }
                winningLine={
                  replayStepIdx === currentShowcase.moves.length - 1
                    ? currentShowcase.winning_line
                    : null
                }
                isInteractive={false}
                title={activeReplayMove ? `Move ${activeReplayMove.ply} (Player ${activeReplayMove.player})` : 'Final Position'}
                customSubtitle={
                  activeReplayMove
                    ? `${activeReplayMove.simulations.toLocaleString()} simulated futures • AI win confidence: ${Math.round(activeReplayMove.win_chance)}%`
                    : currentShowcase.subtitle
                }
                mcts={
                  activeReplayMove
                    ? {
                        action: activeReplayMove.col,
                        landing_row: activeReplayMove.landing_row,
                        simulations: activeReplayMove.simulations,
                        visit_pcts: activeReplayMove.visit_probs.map((v) => v * 100),
                        chosen_visit_pct: activeReplayMove.visit_probs[activeReplayMove.col] * 100,
                        win_chance: activeReplayMove.win_chance,
                      }
                    : null
                }
              />

              <ConfidenceChart
                series={currentShowcase.ai_confidence_series}
                finalGrid={currentShowcase.final_grid}
                winningLine={currentShowcase.winning_line}
                winner={currentShowcase.winner}
                title="AI's win confidence, one real game"
                subtitle={currentShowcase.title}
                activeAiMove={
                  activeReplayMove
                    ? currentShowcase.ai_confidence_series.find((s) => s.ply === activeReplayMove.ply)?.ai_move ?? null
                    : null
                }
                onSelectAiMove={(aiMoveNum) => {
                  const found = currentShowcase.ai_confidence_series.find((s) => s.ai_move === aiMoveNum);
                  if (found) {
                    const mIdx = currentShowcase.moves.findIndex((m) => m.ply === found.ply);
                    if (mIdx >= 0) setReplayStepIdx(mIdx);
                  }
                }}
              />
            </div>
          )}
        </div>
      )}

      {activeTab === 'training' && (
        <TrainingCharts
          historyData={historyData}
          onSelectCheckpoint={(ckptName) => {
            const target = health?.mode === 'browser' ? 'best' : ckptName;
            setCheckpoint(target);
            setActiveTab('arena');
            analyzeBoard(moves, simulations, target);
          }}
        />
      )}

      {activeTab === 'math' && <MathLab mcts={mctsInfo} />}

      <DeveloperFooter />
    </div>
  );
}

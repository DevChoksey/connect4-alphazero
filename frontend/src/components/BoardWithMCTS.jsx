import React from 'react';

export function BoardWithMCTS({
  grid,
  currentPlayer = 1,
  legalMoves = [0, 1, 2, 3, 4, 5, 6],
  mcts = null,
  solver = null,
  showSolverOverlay = false,
  winningLine = null,
  highlightCell = null,
  isInteractive = true,
  onColumnClick = null,
  title = 'the move it found',
  customSubtitle = null,
}) {
  const winSet = new Set(
    (winningLine || []).map(([r, c]) => `${r}-${c}`)
  );

  // Compute landing row per column for interactive hover preview & dashed target ring
  const landingRowByCol = (col) => {
    for (let r = 5; r >= 0; r -= 1) {
      if (grid[r][col] === 0) return r;
    }
    return -1;
  };

  const bestCol = mcts?.action ?? null;
  const targetRow = bestCol !== null ? (mcts?.landing_row ?? landingRowByCol(bestCol)) : -1;
  const visitPcts = mcts?.visit_pcts || [0, 0, 0, 0, 0, 0, 0];
  const maxPct = Math.max(1, ...visitPcts);

  const subtitleText =
    customSubtitle ||
    (mcts
      ? `${mcts.simulations.toLocaleString()} simulated futures, ${Math.round(mcts.chosen_visit_pct)}% end up here. win chance: ${Math.round(mcts.win_chance)}%`
      : 'Click a column to play or inspect MCTS rollouts');

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 12 }}>
        <div>
          <h3 className="card-title">{title}</h3>
          <p className="card-subtitle">{subtitleText}</p>
        </div>
        {mcts?.elapsed_ms !== undefined && (
          <span className="pill mono">{mcts.elapsed_ms} ms</span>
        )}
      </div>

      {/* 7-column MCTS visit distribution bar chart aligned over columns */}
      <div className="mcts-bars-row" aria-label="MCTS column visit distribution">
        {Array.from({ length: 7 }, (_, col) => {
          const pct = visitPcts[col] || 0;
          const isBest = bestCol === col && mcts !== null;
          const heightPct = mcts ? Math.max(4, Math.round((pct / maxPct) * 100)) : 4;
          const label = mcts ? (pct > 0 && pct < 1 ? '<1%' : `${Math.round(pct)}%`) : '—';
          return (
            <div key={col} className="mcts-bar-col">
              <span className={`mcts-bar-pct ${isBest ? 'best' : ''}`}>{label}</span>
              <div className="mcts-bar-track">
                <div
                  className={`mcts-bar-fill ${isBest ? 'best' : ''}`}
                  style={{ height: `${heightPct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* 7x6 Royal Navy Connect Four Board */}
      <div className="c4-board-frame">
        <div className="c4-grid">
          {Array.from({ length: 7 }, (_, col) => {
            const canDrop = isInteractive && legalMoves.includes(col) && !winningLine;
            const hoverRow = landingRowByCol(col);
            return (
              <button
                key={col}
                type="button"
                className="c4-col-btn"
                disabled={!canDrop}
                onClick={() => canDrop && onColumnClick && onColumnClick(col)}
                aria-label={`Column ${col + 1}`}
              >
                {Array.from({ length: 6 }, (_, row) => {
                  const cellVal = grid[row][col];
                  const isWin = winSet.has(`${row}-${col}`);
                  const isHighlighted = highlightCell && highlightCell.row === row && highlightCell.col === col;
                  const isTarget = bestCol === col && targetRow === row && cellVal === 0;
                  const isHoverSlot = canDrop && hoverRow === row && !isTarget;
                  return (
                    <div key={row} className="c4-cell">
                      {cellVal === 1 && (
                        <div className={`c4-disc p1 ${isWin || isHighlighted ? 'win-cell' : ''}`} />
                      )}
                      {cellVal === 2 && (
                        <div className={`c4-disc p2 ${isWin || isHighlighted ? 'win-cell' : ''}`} />
                      )}
                      {isTarget && (
                        <div
                          className={`c4-target-dashed ${currentPlayer === 2 ? 'p2-turn' : ''}`}
                          title={`MCTS top move: column ${col + 1}`}
                        />
                      )}
                      {isHoverSlot && <div className="c4-preview-ring" />}
                    </div>
                  );
                })}
              </button>
            );
          })}
        </div>
      </div>

      {/* Optional Exact Solver Ground Truth Row */}
      {showSolverOverlay && (
        <div className="solver-row">
          {Array.from({ length: 7 }, (_, col) => {
            if (!solver || !solver.available) {
              return (
                <div key={col} className="solver-chip">
                  {col + 1}
                </div>
              );
            }
            const sc = solver.column_scores?.[String(col)];
            if (sc === undefined) {
              return (
                <div key={col} className="solver-chip">
                  full
                </div>
              );
            }
            const cls = sc > 0 ? 'win' : sc < 0 ? 'loss' : 'draw';
            const txt = sc > 0 ? `W+${sc}` : sc < 0 ? `L${sc}` : 'D0';
            return (
              <div
                key={col}
                className={`solver-chip ${cls}`}
                title={`Exact solver score for col ${col + 1}: ${sc}`}
              >
                {txt}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

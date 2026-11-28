import React from 'react';

export function MiniBoard({ grid, winningLine = null }) {
  const winSet = new Set((winningLine || []).map(([r, c]) => `${r}-${c}`));
  return (
    <div className="mini-board">
      {grid.map((row, r) =>
        row.map((cell, c) => {
          const isWin = winSet.has(`${r}-${c}`);
          return (
            <div
              key={`${r}-${c}`}
              className={`mini-cell ${cell === 1 ? 'p1' : cell === 2 ? 'p2' : ''}`}
              style={isWin ? { outline: '2px solid #fff', outlineOffset: '-1px' } : undefined}
            />
          );
        })
      )}
    </div>
  );
}

export function ConfidenceChart({
  series = [],
  finalGrid = null,
  winningLine = null,
  winner = null,
  title = "AI's win confidence, one real game",
  subtitle = 'vs a 2,000-simulation opponent',
  activeAiMove = null,
  onSelectAiMove = null,
}) {
  const width = 560;
  const height = 230;
  const padL = 44;
  const padR = 22;
  const padT = 28;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (!series || series.length === 0) {
    return (
      <div className="card">
        <h3 className="card-title">{title}</h3>
        <p className="card-subtitle">{subtitle}</p>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', marginTop: 24 }}>
          Play a move or load a recorded match to see AI win confidence across the game.
        </p>
      </div>
    );
  }

  const maxMove = Math.max(2, series[series.length - 1].ai_move);
  const xFor = (m) => padL + ((m - 1) / Math.max(1, maxMove - 1)) * plotW;
  const yFor = (pct) => padT + ((100 - pct) / 100) * plotH;

  const pts = series.map((d) => ({ ...d, x: xFor(d.ai_move), y: yFor(d.win_chance) }));
  const lineD = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
  const areaD = `${lineD} L ${pts[pts.length - 1].x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${pts[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;

  // Detect lowest dip ("losing") and decisive surge ("finds a forced win")
  let minIdx = 0;
  pts.forEach((p, idx) => {
    if (p.win_chance < pts[minIdx].win_chance) minIdx = idx;
  });
  const hasDip = pts[minIdx].win_chance < 48;

  let surgeIdx = -1;
  for (let i = 1; i < pts.length; i += 1) {
    if (pts[i].win_chance >= 88 && pts[i - 1].win_chance < 88) {
      surgeIdx = i;
      break;
    }
  }
  if (surgeIdx === -1 && pts[pts.length - 1].win_chance >= 90 && pts.length > 2) {
    surgeIdx = Math.max(1, pts.length - 2);
  }

  // Pick up to 3 thumbnail snapshots matching poster ("early", "behind/turning point", "final")
  const snapshots = [];
  const earlyIdx = Math.min(Math.max(0, Math.floor(pts.length * 0.25)), pts.length - 1);
  snapshots.push({
    key: 'early',
    label: `move ${pts[earlyIdx].ai_move}`,
    ai_move: pts[earlyIdx].ai_move,
    grid: pts[earlyIdx].grid,
    winLine: null,
  });

  if (hasDip && minIdx !== earlyIdx && minIdx < pts.length - 1) {
    snapshots.push({
      key: 'dip',
      label: `move ${pts[minIdx].ai_move}, behind`,
      ai_move: pts[minIdx].ai_move,
      grid: pts[minIdx].grid,
      winLine: null,
    });
  } else if (surgeIdx > 0 && surgeIdx !== earlyIdx && surgeIdx < pts.length - 1) {
    snapshots.push({
      key: 'surge',
      label: `move ${pts[surgeIdx].ai_move}, tactical turn`,
      ai_move: pts[surgeIdx].ai_move,
      grid: pts[surgeIdx].grid,
      winLine: null,
    });
  }

  if (finalGrid) {
    snapshots.push({
      key: 'final',
      label: winner ? 'final, 4 in a row' : 'final board',
      ai_move: pts[pts.length - 1].ai_move,
      grid: finalGrid,
      winLine: winningLine,
    });
  }

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 12 }}>
        <div>
          <h3 className="card-title">{title}</h3>
          <p className="card-subtitle">{subtitle}</p>
        </div>
        <span className="pill mint mono">
          Now: {Math.round(pts[pts.length - 1].win_chance)}%
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: 'auto', marginTop: 12, overflow: 'visible' }}
      >
        <defs>
          <linearGradient id="confGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#5eead4" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#5eead4" stopOpacity="0.02" />
          </linearGradient>
        </defs>

        {/* Horizontal grid lines 0%, 50%, 100% */}
        {[0, 50, 100].map((pct) => {
          const y = yFor(pct);
          return (
            <g key={pct}>
              <line
                x1={padL}
                y1={y}
                x2={padL + plotW}
                y2={y}
                stroke={pct === 50 ? 'rgba(148,163,184,0.3)' : 'rgba(148,163,184,0.12)'}
                strokeDasharray={pct === 50 ? '4 4' : undefined}
              />
              <text
                x={padL - 8}
                y={y + 4}
                textAnchor="end"
                fill="#94a3b8"
                fontSize="11"
                fontFamily="ui-monospace, monospace"
              >
                {pct}%
              </text>
            </g>
          );
        })}

        {/* Area + Line */}
        {pts.length > 1 && <path d={areaD} fill="url(#confGrad)" />}
        {pts.length > 1 && (
          <path d={lineD} fill="none" stroke="#5eead4" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        )}

        {/* Interactive points */}
        {pts.map((p) => {
          const isActive = activeAiMove === p.ai_move;
          return (
            <circle
              key={p.ai_move}
              cx={p.x}
              cy={p.y}
              r={isActive ? 5.5 : 3.2}
              fill={isActive ? '#ffffff' : '#5eead4'}
              stroke={isActive ? '#5eead4' : 'none'}
              strokeWidth={isActive ? 2 : 0}
              style={{ cursor: onSelectAiMove ? 'pointer' : 'default' }}
              onClick={() => onSelectAiMove && onSelectAiMove(p.ai_move)}
            />
          );
        })}

        {/* Annotations: losing dip & forced win */}
        {hasDip && (
          <g>
            <circle cx={pts[minIdx].x} cy={pts[minIdx].y} r="5" fill="#fb7185" />
            <text
              x={pts[minIdx].x}
              y={Math.min(padT + plotH - 4, pts[minIdx].y + 18)}
              textAnchor="middle"
              fill="#fb7185"
              fontSize="11.5"
              fontWeight="600"
            >
              losing ({Math.round(pts[minIdx].win_chance)}%)
            </text>
          </g>
        )}

        {surgeIdx > 0 && (
          <g>
            <circle cx={pts[surgeIdx].x} cy={pts[surgeIdx].y} r="5" fill="#f8fafc" stroke="#5eead4" strokeWidth="2.5" />
            <text
              x={Math.max(padL + 65, pts[surgeIdx].x - 10)}
              y={Math.max(14, pts[surgeIdx].y - 12)}
              textAnchor="end"
              fill="#e2e8f0"
              fontSize="11.5"
              fontWeight="600"
            >
              finds a forced win
            </text>
          </g>
        )}

        {/* X axis ticks */}
        {pts
          .filter((_, i) => i === 0 || i === pts.length - 1 || i % Math.max(1, Math.floor(pts.length / 4)) === 0)
          .map((p) => (
            <text
              key={`x-${p.ai_move}`}
              x={p.x}
              y={height - 10}
              textAnchor="middle"
              fill="#64748b"
              fontSize="11"
              fontFamily="ui-monospace, monospace"
            >
              {p.ai_move}
            </text>
          ))}
        <text
          x={padL + plotW / 2}
          y={height - 0}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="11"
        >
          AI&apos;s move number
        </text>
      </svg>

      {/* Thumbnail Mini-Boards */}
      {snapshots.length > 0 && (
        <div className="mini-boards-strip">
          {snapshots.map((snap) => (
            <div
              key={snap.key}
              className={`mini-snapshot-card ${activeAiMove === snap.ai_move ? 'active' : ''}`}
              onClick={() => onSelectAiMove && onSelectAiMove(snap.ai_move)}
            >
              <span className="mini-snapshot-label">{snap.label}</span>
              <MiniBoard grid={snap.grid} winningLine={snap.winLine} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

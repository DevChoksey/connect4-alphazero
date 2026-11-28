import React from 'react';

function MultiLineSvg({ data, lines, yDomain = [0, 1], yFormat = (v) => `${Math.round(v * 100)}%`, title, subtitle }) {
  const width = 540;
  const height = 220;
  const padL = 48;
  const padR = 20;
  const padT = 22;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxIter = Math.max(1, ...data.map((d) => d.iteration));
  const [yMin, yMax] = yDomain;
  const spanY = Math.max(1e-6, yMax - yMin);

  const xFor = (it) => padL + (it / maxIter) * plotW;
  const yFor = (val) => padT + ((yMax - val) / spanY) * plotH;

  const yTicks = [yMin, yMin + spanY * 0.5, yMax];

  return (
    <div className="card">
      <h3 className="card-title">{title}</h3>
      <p className="card-subtitle">{subtitle}</p>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 10 }}>
        {lines.map((ln) => (
          <span key={ln.key} style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            <span style={{ width: 10, height: 10, borderRadius: 3, background: ln.color }} />
            {ln.label}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', marginTop: 8 }}>
        {yTicks.map((yt, idx) => {
          const y = yFor(yt);
          return (
            <g key={idx}>
              <line x1={padL} y1={y} x2={padL + plotW} y2={y} stroke="rgba(148,163,184,0.14)" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="10.5" fontFamily="ui-monospace, monospace">
                {yFormat(yt)}
              </text>
            </g>
          );
        })}
        {lines.map((ln) => {
          const pts = data
            .filter((d) => d[ln.key] !== null && d[ln.key] !== undefined)
            .map((d) => ({ it: d.iteration, x: xFor(d.iteration), y: yFor(d[ln.key]) }));
          if (pts.length === 0) return null;
          const dStr = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
          return (
            <g key={ln.key}>
              <path d={dStr} fill="none" stroke={ln.color} strokeWidth="2.3" />
              {pts.map((p) => (
                <circle key={p.it} cx={p.x} cy={p.y} r="2.8" fill={ln.color} />
              ))}
            </g>
          );
        })}
        {data
          .filter((_, idx) => idx === 0 || idx === data.length - 1 || idx % Math.max(1, Math.floor(data.length / 5)) === 0)
          .map((d) => (
            <text
              key={d.iteration}
              x={xFor(d.iteration)}
              y={height - 10}
              textAnchor="middle"
              fill="#64748b"
              fontSize="10.5"
              fontFamily="ui-monospace, monospace"
            >
              It {d.iteration}
            </text>
          ))}
      </svg>
    </div>
  );
}

export function TrainingCharts({ historyData, onSelectCheckpoint }) {
  const history = historyData?.history || [];
  if (!historyData?.available || history.length === 0) {
    return (
      <div className="card">
        <h3 className="card-title">Training Telemetry Not Yet Generated</h3>
        <p className="card-subtitle">
          Run <code>python -m connect4_ai.train_cli</code> to train on your GPU and generate benchmark curves.
        </p>
      </div>
    );
  }

  const lossPoints = history.filter((h) => h.total_loss !== null);
  const maxLoss = Math.max(1.5, ...lossPoints.map((h) => h.total_loss || 0));
  const latest = history[history.length - 1];
  const bestSolverRow = [...history]
    .filter((h) => h.solver_wdl_acc !== null)
    .sort((a, b) => (b.solver_wdl_acc || 0) - (a.solver_wdl_acc || 0))[0];

  return (
    <div className="stack">
      <div className="status-pills">
        <span className="pill mint">GPU: {historyData.gpu_name || historyData.device}</span>
        <span className="pill">Total Self-Play Games: {latest.total_games.toLocaleString()}</span>
        <span className="pill">Iterations: {latest.iteration}</span>
        {bestSolverRow && (
          <span className="pill mint">
            Peak Solver WDL Agreement: {Math.round(bestSolverRow.solver_wdl_acc * 100)}%
          </span>
        )}
      </div>

      <div className="two-col">
        <MultiLineSvg
          title="How Close to Unbeatable (vs Exact Solver & Random)"
          subtitle="Percentage of positions where AlphaZero chooses a game-theoretically optimal move"
          data={history}
          yDomain={[0, 1]}
          yFormat={(v) => `${Math.round(v * 100)}%`}
          lines={[
            { key: 'vs_random_score', label: 'Win Rate vs Random', color: '#38bdf8' },
            { key: 'solver_wdl_acc', label: 'MCTS Optimal WDL vs Solver', color: '#5eead4' },
            { key: 'solver_exact_acc', label: 'MCTS Exact Best Move', color: '#a78bfa' },
            { key: 'raw_nn_wdl_acc', label: 'Raw Policy Net (no search)', color: '#fbbf24' },
          ]}
        />

        <MultiLineSvg
          title="AlphaZero Self-Play Training Loss"
          subtitle="l = (z - v)^2 - pi^T log(p) + c ||theta||^2"
          data={lossPoints}
          yDomain={[0, Number((maxLoss * 1.1).toFixed(2))]}
          yFormat={(v) => v.toFixed(2)}
          lines={[
            { key: 'total_loss', label: 'Total Loss l', color: '#fb7185' },
            { key: 'policy_loss', label: 'Policy CE (-pi log p)', color: '#60a5fa' },
            { key: 'value_loss', label: 'Value MSE (z - v)^2', color: '#34d399' },
          ]}
        />
      </div>

      <div className="card">
        <h3 className="card-title">Iteration Checkpoints & Solver Evaluation Log</h3>
        <p className="card-subtitle">Click &quot;Load&quot; on any saved checkpoint to test how the AI played at that stage of self-play.</p>
        <div style={{ overflowX: 'auto', marginTop: 12 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Iter</th>
                <th>Games</th>
                <th>Total Loss</th>
                <th>Value MSE</th>
                <th>Policy CE</th>
                <th>Arena</th>
                <th>vs Random</th>
                <th>Solver WDL</th>
                <th>Solver Exact</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {history.map((row) => (
                <tr key={row.iteration}>
                  <td className="mono">{row.iteration}</td>
                  <td className="mono">{row.total_games}</td>
                  <td className="mono">{row.total_loss ?? '—'}</td>
                  <td className="mono">{row.value_loss ?? '—'}</td>
                  <td className="mono">{row.policy_loss ?? '—'}</td>
                  <td className="mono">
                    {row.arena_score !== null ? `${Math.round(row.arena_score * 100)}%` : '—'}
                    {row.promoted ? ' ★' : ''}
                  </td>
                  <td className="mono">{row.vs_random_score !== null ? `${Math.round(row.vs_random_score * 100)}%` : '—'}</td>
                  <td className="mono" style={{ color: 'var(--mint)' }}>
                    {row.solver_wdl_acc !== null ? `${Math.round(row.solver_wdl_acc * 100)}%` : '—'}
                  </td>
                  <td className="mono">{row.solver_exact_acc !== null ? `${Math.round(row.solver_exact_acc * 100)}%` : '—'}</td>
                  <td>
                    {(row.iteration === 0 || row.solver_wdl_acc !== null) && (
                      <button
                        type="button"
                        className="btn"
                        style={{ padding: '4px 10px', fontSize: '0.76rem' }}
                        onClick={() => onSelectCheckpoint(`iter_${String(row.iteration).padStart(3, '0')}`)}
                      >
                        Load in Arena
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

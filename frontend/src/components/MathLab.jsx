import React, { useMemo, useState } from 'react';
import { MathTex } from './MathTex.jsx';

export function MathLab({ mcts }) {
  const [tau, setTau] = useState(1.0);

  const tauPolicy = useMemo(() => {
    if (!mcts?.visit_counts) return [0, 0, 0, 0, 0, 0, 0];
    const counts = mcts.visit_counts;
    const maxC = Math.max(...counts);
    if (maxC <= 0) return [0, 0, 0, 0, 0, 0, 0];
    const invT = 1.0 / Math.max(0.05, tau);
    const scaled = counts.map((c) => (c > 0 ? Math.pow(c / maxC, invT) : 0));
    const sum = scaled.reduce((a, b) => a + b, 0) || 1;
    return scaled.map((v) => v / sum);
  }, [mcts, tau]);

  return (
    <div className="stack">
      <div className="two-col">
        <div className="card stack">
          <div>
            <h3 className="card-title">1. AlphaZero Self-Play Loss</h3>
            <p className="card-subtitle">
              Trains the dual-head ResNet to predict game outcome z and MCTS search distribution pi.
            </p>
          </div>
          <div className="formula-box">
            <MathTex
              display
              tex={String.raw`l = (z - v)^2 - \pi^\top \log \mathbf{p} + c \|\theta\|^2`}
            />
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.86rem', margin: 0, lineHeight: 1.55 }}>
            The value head <MathTex tex="v \in [-1, 1]" /> minimizes mean squared error against the final self-play
            result <MathTex tex="z \in \{-1, 0, +1\}" />, while the policy head <MathTex tex="\mathbf{p}" /> minimizes
            cross-entropy against the improved MCTS visit policy <MathTex tex="\pi" />.
          </p>
        </div>

        <div className="card stack">
          <div>
            <h3 className="card-title">2. Temperature-Scaled Policy</h3>
            <p className="card-subtitle">
              Adjust <MathTex tex="\tau" /> below to see how raw MCTS visits turn into training targets or greedy moves.
            </p>
          </div>
          <div className="formula-box">
            <MathTex
              display
              tex={String.raw`\pi(a \mid s) = \frac{N(s, a)^{1/\tau}}{\sum_b N(s, b)^{1/\tau}}`}
            />
          </div>
          <div className="controls-row">
            <label className="field-label" htmlFor="tau-slider">
              Temperature <MathTex tex="\tau" /> = <span className="mono">{tau.toFixed(2)}</span>
            </label>
            <input
              id="tau-slider"
              type="range"
              min="0.1"
              max="2.0"
              step="0.05"
              value={tau}
              onChange={(e) => setTau(parseFloat(e.target.value))}
              style={{ flex: 1 }}
            />
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(7, 1fr)', gap: 6 }}>
            {tauPolicy.map((p, c) => (
              <div key={c} className="solver-chip" style={{ padding: '6px 4px' }}>
                <div>C{c + 1}</div>
                <div style={{ color: 'var(--mint)', fontWeight: 700 }}>{Math.round(p * 100)}%</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="card stack">
        <div>
          <h3 className="card-title">3. PUCT Tree Search Selection (Live Root Board Breakdown)</h3>
          <p className="card-subtitle">
            Balances exploitation <MathTex tex="Q(s, a)" /> with neural-guided exploration <MathTex tex="U(s, a)" /> at every tree step.
          </p>
        </div>
        <div className="formula-box">
          <MathTex
            display
            tex={String.raw`a^* = \arg\max_a \left[ Q(s, a) + c P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]`}
          />
        </div>

        {mcts ? (
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Col</th>
                  <th>Visits N(s,a)</th>
                  <th>Visit Share</th>
                  <th>NN Prior P(s,a)</th>
                  <th>Action Value Q(s,a)</th>
                  <th>PUCT Score</th>
                </tr>
              </thead>
              <tbody>
                {Array.from({ length: 7 }, (_, c) => {
                  const isBest = mcts.action === c;
                  return (
                    <tr key={c} style={isBest ? { background: 'rgba(94, 234, 212, 0.08)' } : undefined}>
                      <td className="mono">
                        Col {c + 1} {isBest ? '★' : ''}
                      </td>
                      <td className="mono">{mcts.visit_counts[c]}</td>
                      <td className="mono" style={{ color: isBest ? 'var(--mint)' : undefined }}>
                        {mcts.visit_pcts[c].toFixed(1)}%
                      </td>
                      <td className="mono">{(mcts.prior_probs[c] * 100).toFixed(1)}%</td>
                      <td className="mono">{mcts.q_values[c].toFixed(4)}</td>
                      <td className="mono">{mcts.puct_scores[c].toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem' }}>
            Run an analysis or make a move in the Arena tab to inspect live PUCT values.
          </p>
        )}
      </div>
    </div>
  );
}

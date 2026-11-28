"""Tests verifying exported browser weights & JS ResNet/Solver match PyTorch and Python."""

import json
from pathlib import Path
import shutil
import subprocess

import torch

from connect4_ai.game import Connect4State
from connect4_ai.solver import ExactSolver
from connect4_ai.trainer import load_checkpoint


def test_browser_resnet_and_solver_match_python():
    node_bin = shutil.which("node")
    assert node_bin is not None
    manifest_p = Path("frontend/public/model/best_manifest.json")
    weights_p = Path("frontend/public/model/best_weights.bin")
    assert manifest_p.exists() and weights_p.exists()

    model, _ = load_checkpoint("checkpoints/best.pt", torch.device("cpu"))
    solver = ExactSolver(table_pow2=18)

    test_seqs = [
        [],
        [3],
        [3, 3, 2, 4, 2],
        [1, 4, 6, 6, 6, 0, 2, 0, 3, 6, 3, 3, 5, 3, 6, 1, 0, 3, 0, 4, 3, 5, 0, 6],
    ]
    payload = []
    for seq in test_seqs:
        st = Connect4State.from_moves(seq)
        p, v = model.predict_batch(st.encode()[None], st.legal_mask()[None], torch.device("cpu"))
        item = {"moves": seq, "py_priors": p[0].tolist(), "py_val": float(v[0])}
        if len(seq) >= 18:
            s_res = solver.analyze(st, evaluate_all_columns=True)
            item["py_solver_score"] = s_res.score
            item["py_solver_best"] = s_res.best_move
        payload.append(item)

    js_script = """
import fs from 'node:fs';
import { BrowserResNet } from './frontend/src/engine/resnet.js';
import { Connect4Board, BrowserExactSolver } from './frontend/src/engine/connect4.js';

const manifest = JSON.parse(fs.readFileSync('frontend/public/model/best_manifest.json', 'utf8'));
const buf = fs.readFileSync('frontend/public/model/best_weights.bin');
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const net = new BrowserResNet(manifest, ab);
const solver = new BrowserExactSolver(18);
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));

for (const c of cases) {
  const b = Connect4Board.fromMoves(c.moves);
  const { priors, value } = net.predict(b.encode(), b.legalMask());
  for (let i = 0; i < 7; i++) {
    if (Math.abs(priors[i] - c.py_priors[i]) > 1e-4) {
      throw new Error(`Prior mismatch at col ${i}: ${priors[i]} vs ${c.py_priors[i]}`);
    }
  }
  if (Math.abs(value - c.py_val) > 1e-4) {
    throw new Error(`Value mismatch: ${value} vs ${c.py_val}`);
  }
  if (c.py_solver_score !== undefined) {
    const sRes = solver.analyze(b);
    if (sRes.score !== c.py_solver_score || sRes.best_move !== c.py_solver_best) {
      throw new Error(`Solver mismatch: ${JSON.stringify(sRes)} vs ${c.py_solver_score}`);
    }
  }
}
console.log('ALL_MATCH');
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ALL_MATCH" in proc.stdout

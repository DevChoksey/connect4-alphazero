/**
 * Pure browser Connect Four bitboard engine, PUCT MCTS, and Exact Solver.
 */

export const ROWS = 6;
export const COLS = 7;
export const MAX_MOVES = 42;
export const CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6];

const LO_MASK = 0x0FFFFFFF; // cols 0..3 (28 bits)
const HI_MASK = 0x001FFFFF; // cols 4..6 (21 bits)

const COL_BOTTOM_LO = [1 << 0, 1 << 7, 1 << 14, 1 << 21, 0, 0, 0];
const COL_BOTTOM_HI = [0, 0, 0, 0, 1 << 0, 1 << 7, 1 << 14];

const COL_TOP_LO = [1 << 5, 1 << 12, 1 << 19, 1 << 26, 0, 0, 0];
const COL_TOP_HI = [0, 0, 0, 0, 1 << 5, 1 << 12, 1 << 19];

const COL_MASK_LO = [0x3F << 0, 0x3F << 7, 0x3F << 14, 0x3F << 21, 0, 0, 0];
const COL_MASK_HI = [0, 0, 0, 0, 0x3F << 0, 0x3F << 7, 0x3F << 14];

const BOTTOM_LO = COL_BOTTOM_LO.reduce((a, b) => a | b, 0);
const BOTTOM_HI = COL_BOTTOM_HI.reduce((a, b) => a | b, 0);
const BOARD_LO = COL_MASK_LO.reduce((a, b) => a | b, 0);
const BOARD_HI = COL_MASK_HI.reduce((a, b) => a | b, 0);

function popcount32(x) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24;
}

export function hasWon(lo, hi) {
  let mLo = lo & (lo >>> 1);
  let mHi = hi & (hi >>> 1);
  if ((mLo & (mLo >>> 2)) | (mHi & (mHi >>> 2))) return true;

  mLo = lo & ((lo >>> 7) | ((hi & 0x7F) << 21));
  mHi = hi & (hi >>> 7);
  let tLo = mLo & ((mLo >>> 14) | ((mHi & 0x3FFF) << 14));
  let tHi = mHi & (mHi >>> 14);
  if (tLo | tHi) return true;

  mLo = lo & ((lo >>> 6) | ((hi & 0x3F) << 22));
  mHi = hi & (hi >>> 6);
  tLo = mLo & ((mLo >>> 12) | ((mHi & 0xFFF) << 16));
  tHi = mHi & (mHi >>> 12);
  if (tLo | tHi) return true;

  mLo = lo & ((lo >>> 8) | ((hi & 0xFF) << 20));
  mHi = hi & (hi >>> 8);
  tLo = mLo & ((mLo >>> 16) | ((mHi & 0xFFFF) << 12));
  tHi = mHi & (mHi >>> 16);
  if (tLo | tHi) return true;

  return false;
}

function winningCells(posLo, posHi, maskLo, maskHi) {
  let rLo = (posLo << 1) & (posLo << 2) & (posLo << 3);
  let rHi = (posHi << 1) & (posHi << 2) & (posHi << 3);

  for (const d of [7, 6, 8]) {
    const invD = 28 - d;
    const d2 = 2 * d;
    const invD2 = 28 - d2;
    const d3 = 3 * d;
    const invD3 = 28 - d3;
    const maskD = (1 << d) - 1;
    const maskD2 = (1 << d2) - 1;
    const maskD3 = (1 << d3) - 1;

    const l1Lo = (posLo << d) & LO_MASK;
    const l1Hi = ((posHi << d) | (posLo >>> invD)) & HI_MASK;
    const l2Lo = (posLo << d2) & LO_MASK;
    const l2Hi = ((posHi << d2) | (posLo >>> invD2)) & HI_MASK;
    const l3Lo = (posLo << d3) & LO_MASK;
    const l3Hi = ((posHi << d3) | (posLo >>> invD3)) & HI_MASK;

    const r1Lo = (posLo >>> d) | ((posHi & maskD) << invD);
    const r1Hi = posHi >>> d;
    const r2Lo = (posLo >>> d2) | ((posHi & maskD2) << invD2);
    const r2Hi = posHi >>> d2;
    const r3Lo = (posLo >>> d3) | ((posHi & maskD3) << invD3);
    const r3Hi = posHi >>> d3;

    const pLo = l1Lo & l2Lo;
    const pHi = l1Hi & l2Hi;
    rLo |= (pLo & l3Lo) | (pLo & r1Lo);
    rHi |= (pHi & l3Hi) | (pHi & r1Hi);

    const p2Lo = r1Lo & r2Lo;
    const p2Hi = r1Hi & r2Hi;
    rLo |= (p2Lo & l1Lo) | (p2Lo & r3Lo);
    rHi |= (p2Hi & l1Hi) | (p2Hi & r3Hi);
  }
  return [rLo & (BOARD_LO ^ maskLo), rHi & (BOARD_HI ^ maskHi)];
}

export class Connect4Board {
  constructor(posLo = 0, posHi = 0, maskLo = 0, maskHi = 0, moves = 0) {
    this.posLo = posLo;
    this.posHi = posHi;
    this.maskLo = maskLo;
    this.maskHi = maskHi;
    this.moves = moves;
  }

  static fromMoves(movesArr) {
    let b = new Connect4Board();
    for (const col of movesArr) b = b.play(col);
    return b;
  }

  get keyStr() {
    const kLo = (this.posLo + this.maskLo + BOTTOM_LO) >>> 0;
    const kHi = (this.posHi + this.maskHi + BOTTOM_HI) >>> 0;
    return `${kHi}:${kLo}`;
  }

  get currentPlayer() {
    return (this.moves & 1) === 0 ? 1 : 2;
  }

  get hasWinner() {
    return hasWon(this.posLo ^ this.maskLo, this.posHi ^ this.maskHi);
  }

  get isTerminal() {
    return this.hasWinner || this.moves >= MAX_MOVES;
  }

  get winner() {
    if (this.hasWinner) return (this.moves & 1) === 0 ? 2 : 1;
    if (this.moves >= MAX_MOVES) return 0;
    return null;
  }

  terminalValueForCurrent() {
    if (this.hasWinner) return -1.0;
    if (this.moves >= MAX_MOVES) return 0.0;
    return null;
  }

  canPlay(col) {
    return col >= 0 && col < COLS && ((this.maskLo & COL_TOP_LO[col]) | (this.maskHi & COL_TOP_HI[col])) === 0;
  }

  legalMoves() {
    const out = [];
    for (let c = 0; c < COLS; c++) if (this.canPlay(c)) out.push(c);
    return out;
  }

  legalMask() {
    const m = new Float32Array(COLS);
    for (let c = 0; c < COLS; c++) m[c] = this.canPlay(c) ? 1.0 : 0.0;
    return m;
  }

  landingRow(col) {
    if (!this.canPlay(col)) return null;
    const colBits = col < 4
      ? (this.maskLo >>> (col * 7)) & 0x3F
      : (this.maskHi >>> ((col - 4) * 7)) & 0x3F;
    const height = popcount32(colBits);
    return ROWS - 1 - height;
  }

  play(col) {
    if (!this.canPlay(col)) throw new Error(`Illegal move: ${col}`);
    const bLo = (this.maskLo + COL_BOTTOM_LO[col]) & COL_MASK_LO[col];
    const bHi = (this.maskHi + COL_BOTTOM_HI[col]) & COL_MASK_HI[col];
    return new Connect4Board(
      this.posLo ^ this.maskLo,
      this.posHi ^ this.maskHi,
      this.maskLo | bLo,
      this.maskHi | bHi,
      this.moves + 1
    );
  }

  encode() {
    const out = new Float32Array(3 * ROWS * COLS);
    const curLo = this.posLo;
    const curHi = this.posHi;
    const oppLo = curLo ^ this.maskLo;
    const oppHi = curHi ^ this.maskHi;

    for (let c = 0; c < COLS; c++) {
      const curCol = c < 4 ? (curLo >>> (c * 7)) & 0x3F : (curHi >>> ((c - 4) * 7)) & 0x3F;
      const oppCol = c < 4 ? (oppLo >>> (c * 7)) & 0x3F : (oppHi >>> ((c - 4) * 7)) & 0x3F;
      for (let rb = 0; rb < ROWS; rb++) {
        const bit = 1 << rb;
        const rDisp = ROWS - 1 - rb;
        const idx = rDisp * COLS + c;
        if (curCol & bit) out[idx] = 1.0;
        else if (oppCol & bit) out[42 + idx] = 1.0;
      }
    }
    if ((this.moves & 1) === 0) {
      out.fill(1.0, 84, 126);
    }
    return out;
  }

  toGrid() {
    const isP1 = (this.moves & 1) === 0;
    const p1Lo = isP1 ? this.posLo : (this.posLo ^ this.maskLo);
    const p1Hi = isP1 ? this.posHi : (this.posHi ^ this.maskHi);
    const p2Lo = this.maskLo ^ p1Lo;
    const p2Hi = this.maskHi ^ p1Hi;

    const grid = Array.from({ length: ROWS }, () => Array(COLS).fill(0));
    for (let c = 0; c < COLS; c++) {
      const c1 = c < 4 ? (p1Lo >>> (c * 7)) & 0x3F : (p1Hi >>> ((c - 4) * 7)) & 0x3F;
      const c2 = c < 4 ? (p2Lo >>> (c * 7)) & 0x3F : (p2Hi >>> ((c - 4) * 7)) & 0x3F;
      for (let rb = 0; rb < ROWS; rb++) {
        const bit = 1 << rb;
        const rDisp = ROWS - 1 - rb;
        if (c1 & bit) grid[rDisp][c] = 1;
        else if (c2 & bit) grid[rDisp][c] = 2;
      }
    }
    return grid;
  }

  winningLine() {
    if (!this.hasWinner) return null;
    const w = this.winner;
    const grid = this.toGrid();
    const dirs = [[0, 1], [1, 0], [1, 1], [-1, 1]];
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (grid[r][c] !== w) continue;
        for (const [dr, dc] of dirs) {
          const r3 = r + 3 * dr, c3 = c + 3 * dc;
          if (r3 < 0 || r3 >= ROWS || c3 < 0 || c3 >= COLS) continue;
          if (
            grid[r + dr][c + dc] === w &&
            grid[r + 2 * dr][c + 2 * dc] === w &&
            grid[r3][c3] === w
          ) {
            return [[r, c], [r + dr, c + dc], [r + 2 * dr, c + 2 * dc], [r3, c3]];
          }
        }
      }
    }
    return null;
  }

  serialize(movesArr) {
    return {
      moves: movesArr,
      ply: this.moves,
      current_player: this.currentPlayer,
      grid: this.toGrid(),
      legal_moves: this.legalMoves(),
      is_terminal: this.isTerminal,
      winner: this.winner,
      winning_line: this.winningLine(),
    };
  }
}

class MCTSNode {
  constructor(board) {
    this.board = board;
    this.isExpanded = false;
    this.terminalValue = board.terminalValueForCurrent();
    this.legalActions = this.terminalValue === null ? CENTER_ORDER.filter((c) => board.canPlay(c)) : [];
    this.priors = new Float32Array(COLS);
    this.visitCounts = new Int32Array(COLS);
    this.valueSums = new Float64Array(COLS);
    this.totalVisits = 0;
    this.children = new Map();
    this.rawValue = 0;
  }

  expand(priors, value) {
    let s = 0;
    for (const col of this.legalActions) {
      const p = priors[col];
      if (p > 0) {
        this.priors[col] = p;
        s += p;
      }
    }
    if (s > 0) {
      const inv = 1 / s;
      for (const col of this.legalActions) this.priors[col] *= inv;
    } else {
      const u = 1 / Math.max(1, this.legalActions.length);
      for (const col of this.legalActions) this.priors[col] = u;
    }
    this.rawValue = value;
    this.totalVisits = 1;
    this.isExpanded = true;
  }

  selectAction(cPuct) {
    const cSqrt = cPuct * Math.sqrt(Math.max(1, this.totalVisits));
    let bestScore = -1e18;
    let bestAction = this.legalActions[0];
    for (const col of this.legalActions) {
      const nSa = this.visitCounts[col];
      const qSa = nSa > 0 ? this.valueSums[col] / nSa : 0;
      const score = qSa + (cSqrt * this.priors[col]) / (1 + nSa);
      if (score > bestScore) {
        bestScore = score;
        bestAction = col;
      }
    }
    return bestAction;
  }
}

export class BrowserMCTS {
  constructor(net, maxCache = 32768) {
    this.net = net;
    this.cPuct = net.cPuct || 1.75;
    this.cache = new Map();
    this.maxCache = maxCache;
  }

  _eval(board) {
    const key = board.keyStr;
    const hit = this.cache.get(key);
    if (hit) return { ...hit, cacheHit: true };
    const { priors, value } = this.net.predict(board.encode(), board.legalMask());
    if (this.cache.size >= this.maxCache) {
      const firstKey = this.cache.keys().next().value;
      this.cache.delete(firstKey);
    }
    const entry = { priors, value };
    this.cache.set(key, entry);
    return { ...entry, cacheHit: false };
  }

  search(board, numSimulations = 400) {
    const t0 = performance.now();
    const root = new MCTSNode(board);
    const rootEval = this._eval(board);
    root.expand(rootEval.priors, rootEval.value);
    let cacheHits = rootEval.cacheHit ? 1 : 0;

    for (let s = 0; s < numSimulations; s++) {
      let node = root;
      const path = [];
      while (node.isExpanded && node.terminalValue === null) {
        const action = node.selectAction(this.cPuct);
        path.push([node, action]);
        let child = node.children.get(action);
        if (!child) {
          child = new MCTSNode(node.board.play(action));
          node.children.set(action, child);
        }
        node = child;
      }

      let v;
      if (node.terminalValue !== null) {
        v = node.terminalValue;
      } else {
        const res = this._eval(node.board);
        if (res.cacheHit) cacheHits++;
        node.expand(res.priors, res.value);
        v = res.value;
      }

      for (let i = path.length - 1; i >= 0; i--) {
        v = -v;
        const [pNode, act] = path[i];
        pNode.visitCounts[act] += 1;
        pNode.valueSums[act] += v;
        pNode.totalVisits += 1;
      }
    }

    const totalChildVisits = root.visitCounts.reduce((a, b) => a + b, 0);
    const legal = board.legalMask();
    const visitProbs = Array.from(root.visitCounts, (vc) =>
      totalChildVisits > 0 ? vc / totalChildVisits : 0
    );
    const visitPcts = visitProbs.map((p) => Number((p * 100).toFixed(2)));

    let bestCol = root.legalActions[0];
    let bestVisits = -1;
    for (const col of root.legalActions) {
      if (root.visitCounts[col] > bestVisits) {
        bestVisits = root.visitCounts[col];
        bestCol = col;
      }
    }

    const qValues = Array(COLS).fill(0);
    const puctScores = Array(COLS).fill(0);
    const sqrtN = Math.sqrt(Math.max(1, root.totalVisits));
    for (let c = 0; c < COLS; c++) {
      if (root.visitCounts[c] > 0) {
        qValues[c] = Number((root.valueSums[c] / root.visitCounts[c]).toFixed(4));
      }
      if (legal[c] > 0) {
        puctScores[c] = Number(
          (qValues[c] + (this.cPuct * root.priors[c] * sqrtN) / (1 + root.visitCounts[c])).toFixed(4)
        );
      }
    }

    const expectedValue = root.visitCounts[bestCol] > 0 ? qValues[bestCol] : rootEval.value;
    const winChance = Number(Math.min(100, Math.max(0, (expectedValue + 1) * 50)).toFixed(1));

    const pv = [];
    let cur = root;
    while (cur && cur.isExpanded && cur.terminalValue === null && pv.length < 12) {
      let topC = -1, topV = 0;
      for (let c = 0; c < COLS; c++) {
        if (cur.visitCounts[c] > topV) {
          topV = cur.visitCounts[c];
          topC = c;
        }
      }
      if (topC < 0) break;
      pv.push(topC);
      cur = cur.children.get(topC);
    }

    return {
      action: bestCol,
      landing_row: board.landingRow(bestCol),
      simulations: numSimulations,
      visit_counts: Array.from(root.visitCounts),
      visit_probs: visitProbs.map((x) => Number(x.toFixed(5))),
      visit_pcts: visitPcts,
      chosen_visit_pct: Number((visitProbs[bestCol] * 100).toFixed(1)),
      prior_probs: Array.from(root.priors, (x) => Number(x.toFixed(5))),
      q_values: qValues,
      puct_scores: puctScores,
      root_value: Number(rootEval.value.toFixed(4)),
      expected_value: Number(expectedValue.toFixed(4)),
      win_chance: winChance,
      principal_variation: pv,
      cache_hits: cacheHits,
      elapsed_ms: Number((performance.now() - t0).toFixed(1)),
      checkpoint: 'best (on-device)',
    };
  }
}

export class BrowserExactSolver {
  constructor(ttPow2 = 21) {
    this.ttSize = 1 << ttPow2;
    this.ttMask = this.ttSize - 1;
    this.ttKeyLo = new Uint32Array(this.ttSize);
    this.ttKeyHi = new Uint32Array(this.ttSize);
    this.ttVal = new Int8Array(this.ttSize);
    this.nodes = 0;
  }

  ttGet(kLo, kHi) {
    const idx = ((kLo ^ (kHi * 0x9e3779b1)) >>> 0) & this.ttMask;
    if (this.ttKeyLo[idx] === kLo && this.ttKeyHi[idx] === kHi) return this.ttVal[idx];
    return 0;
  }

  ttPut(kLo, kHi, val) {
    const idx = ((kLo ^ (kHi * 0x9e3779b1)) >>> 0) & this.ttMask;
    this.ttKeyLo[idx] = kLo;
    this.ttKeyHi[idx] = kHi;
    this.ttVal[idx] = val;
  }

  negamax(posLo, posHi, maskLo, maskHi, moves, alpha, beta) {
    this.nodes += 1;
    const possibleLo = (maskLo + BOTTOM_LO) & BOARD_LO;
    const possibleHi = (maskHi + BOTTOM_HI) & BOARD_HI;
    const oppLo = posLo ^ maskLo;
    const oppHi = posHi ^ maskHi;
    const [oppWinLo, oppWinHi] = winningCells(oppLo, oppHi, maskLo, maskHi);

    let nextLo = possibleLo;
    let nextHi = possibleHi;
    const forcedLo = possibleLo & oppWinLo;
    const forcedHi = possibleHi & oppWinHi;

    if ((forcedLo | forcedHi) !== 0) {
      if (popcount32(forcedLo) + popcount32(forcedHi) > 1) return -((MAX_MOVES - moves) >> 1);
      nextLo = forcedLo;
      nextHi = forcedHi;
    }

    nextLo &= ~(oppWinLo >>> 1);
    nextHi &= ~(oppWinHi >>> 1);
    if ((nextLo | nextHi) === 0) return -((MAX_MOVES - moves) >> 1);
    if (moves >= MAX_MOVES - 2) return 0;

    const minVal = -((MAX_MOVES - 2 - moves) >> 1);
    if (alpha < minVal) {
      alpha = minVal;
      if (alpha >= beta) return alpha;
    }

    let maxVal = (MAX_MOVES - 1 - moves) >> 1;
    const kLo = (posLo + maskLo + BOTTOM_LO) >>> 0;
    const kHi = (posHi + maskHi + BOTTOM_HI) >>> 0;
    const tt = this.ttGet(kLo, kHi);
    if (tt !== 0) {
      if (tt > 0) {
        const ub = tt - 50;
        if (maxVal > ub) maxVal = ub;
      } else {
        const lb = (-tt) - 50;
        if (alpha < lb) {
          alpha = lb;
          if (alpha >= beta) return alpha;
        }
      }
    }
    if (beta > maxVal) {
      beta = maxVal;
      if (alpha >= beta) return beta;
    }

    const mCols = [];
    const mScores = [];
    for (let i = 0; i < 7; i++) {
      const col = CENTER_ORDER[i];
      const bLo = nextLo & COL_MASK_LO[col];
      const bHi = nextHi & COL_MASK_HI[col];
      if ((bLo | bHi) !== 0) {
        const [wLo, wHi] = winningCells(posLo | bLo, posHi | bHi, maskLo | bLo, maskHi | bHi);
        mCols.push(col);
        mScores.push(popcount32(wLo) + popcount32(wHi));
      }
    }
    for (let i = 1; i < mCols.length; i++) {
      const c = mCols[i], s = mScores[i];
      let j = i - 1;
      while (j >= 0 && mScores[j] < s) {
        mCols[j + 1] = mCols[j];
        mScores[j + 1] = mScores[j];
        j--;
      }
      mCols[j + 1] = c;
      mScores[j + 1] = s;
    }

    let bestAlpha = alpha;
    for (let i = 0; i < mCols.length; i++) {
      const col = mCols[i];
      const bLo = nextLo & COL_MASK_LO[col];
      const bHi = nextHi & COL_MASK_HI[col];
      const score = -this.negamax(
        posLo ^ maskLo, posHi ^ maskHi,
        maskLo | bLo, maskHi | bHi,
        moves + 1, -beta, -bestAlpha
      );
      if (score >= beta) {
        this.ttPut(kLo, kHi, -(score + 50));
        return score;
      }
      if (score > bestAlpha) bestAlpha = score;
    }
    this.ttPut(kLo, kHi, bestAlpha + 50);
    return bestAlpha;
  }

  solveBoard(b) {
    const possibleLo = (b.maskLo + BOTTOM_LO) & BOARD_LO;
    const possibleHi = (b.maskHi + BOTTOM_HI) & BOARD_HI;
    const [wLo, wHi] = winningCells(b.posLo, b.posHi, b.maskLo, b.maskHi);
    if ((wLo & possibleLo) | (wHi & possibleHi)) return (MAX_MOVES + 1 - b.moves) >> 1;

    let minB = -((MAX_MOVES - b.moves) >> 1);
    let maxB = (MAX_MOVES - 1 - b.moves) >> 1;
    while (minB < maxB) {
      let med = minB + ((maxB - minB) >> 1);
      const halfMin = Math.trunc(minB / 2);
      const halfMax = Math.trunc(maxB / 2);
      if (med <= 0 && halfMin < med) med = halfMin;
      else if (med >= 0 && halfMax > med) med = halfMax;

      const r = this.negamax(b.posLo, b.posHi, b.maskLo, b.maskHi, b.moves, med, med + 1);
      if (r <= med) maxB = r;
      else minB = r;
    }
    return minB;
  }

  analyze(board) {
    if (board.isTerminal) return { available: false, exact: true, reason: 'Game is over' };
    if (board.moves < 10) {
      return { available: false, exact: false, reason: `Exact search activates at ply 10+ (currently ply ${board.moves})` };
    }
    const t0 = performance.now();
    this.nodes = 0;
    const legal = CENTER_ORDER.filter((c) => board.canPlay(c));
    const winNow = (MAX_MOVES + 1 - board.moves) >> 1;
    const columnScores = {};
    for (const col of legal) {
      const bLo = (board.maskLo + COL_BOTTOM_LO[col]) & COL_MASK_LO[col];
      const bHi = (board.maskHi + COL_BOTTOM_HI[col]) & COL_MASK_HI[col];
      if (hasWon(board.posLo | bLo, board.posHi | bHi)) {
        columnScores[String(col)] = winNow;
      } else {
        columnScores[String(col)] = -this.solveBoard(board.play(col));
      }
    }
    let bestMove = legal[0];
    for (const col of legal) {
      if (columnScores[String(col)] > columnScores[String(bestMove)]) bestMove = col;
    }
    const score = columnScores[String(bestMove)];
    return {
      available: true,
      exact: true,
      score,
      wdl: score > 0 ? 1 : score < 0 ? -1 : 0,
      best_move: bestMove,
      column_scores: columnScores,
      nodes_searched: this.nodes,
      elapsed_ms: Number((performance.now() - t0).toFixed(2)),
    };
  }
}

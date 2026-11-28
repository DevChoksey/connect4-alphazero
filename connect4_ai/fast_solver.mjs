/**
 * High-speed exact Connect Four bitboard Negamax solver in Node.js V8.
 * Uses split 28-bit lo (cols 0..3) + 21-bit hi (cols 4..6) 32-bit integers
 * with zero heap allocations in the search loop.
 */

import fs from 'node:fs';
import path from 'node:path';

const COLS = 7;
const ROWS = 6;
const STRIDE = 7;
const MAX_MOVES = 42;
const LO_MASK = 0x0FFFFFFF; // 28 bits (cols 0..3)
const HI_MASK = 0x001FFFFF; // 21 bits (cols 4..6)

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

const CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6];

function popcount32(x) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24;
}

function hasWon(lo, hi) {
  // Vertical (shift 1)
  let mLo = lo & (lo >>> 1);
  let mHi = hi & (hi >>> 1);
  if ((mLo & (mLo >>> 2)) | (mHi & (mHi >>> 2))) return true;

  // Horizontal (shift 7)
  mLo = lo & ((lo >>> 7) | ((hi & 0x7F) << 21));
  mHi = hi & (hi >>> 7);
  let tLo = mLo & ((mLo >>> 14) | ((mHi & 0x3FFF) << 14));
  let tHi = mHi & (mHi >>> 14);
  if (tLo | tHi) return true;

  // Diagonal \ (shift 6)
  mLo = lo & ((lo >>> 6) | ((hi & 0x3F) << 22));
  mHi = hi & (hi >>> 6);
  tLo = mLo & ((mLo >>> 12) | ((mHi & 0xFFF) << 16));
  tHi = mHi & (mHi >>> 12);
  if (tLo | tHi) return true;

  // Diagonal / (shift 8)
  mLo = lo & ((lo >>> 8) | ((hi & 0xFF) << 20));
  mHi = hi & (hi >>> 8);
  tLo = mLo & ((mLo >>> 16) | ((mHi & 0xFFFF) << 12));
  tHi = mHi & (mHi >>> 16);
  if (tLo | tHi) return true;

  return false;
}

function winningCells(posLo, posHi, maskLo, maskHi) {
  // Vertical (shift 1)
  let rLo = (posLo << 1) & (posLo << 2) & (posLo << 3);
  let rHi = (posHi << 1) & (posHi << 2) & (posHi << 3);

  // Horizontal (7), Diag \ (6), Diag / (8)
  for (const d of [7, 6, 8]) {
    const invD = 28 - d;
    const d2 = 2 * d;
    const invD2 = 28 - d2;
    const d3 = 3 * d;
    const invD3 = 28 - d3;
    const maskD = (1 << d) - 1;
    const maskD2 = (1 << d2) - 1;
    const maskD3 = (1 << d3) - 1;

    // << d, << 2d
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

export class FastConnect4Solver {
  constructor(ttPow2 = 23) {
    this.ttSize = 1 << ttPow2; // default 8M entries (~72MB)
    this.ttMask = this.ttSize - 1;
    this.ttKeyLo = new Uint32Array(this.ttSize);
    this.ttKeyHi = new Uint32Array(this.ttSize);
    this.ttVal = new Int8Array(this.ttSize);
    this.nodes = 0;
  }

  ttGet(kLo, kHi) {
    const idx = ((kLo ^ (kHi * 0x9e3779b1)) >>> 0) & this.ttMask;
    if (this.ttKeyLo[idx] === kLo && this.ttKeyHi[idx] === kHi) {
      return this.ttVal[idx];
    }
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
      // Check if >= 2 forced blocks exist simultaneously
      const totalForced = popcount32(forcedLo) + popcount32(forcedHi);
      if (totalForced > 1) {
        return -((MAX_MOVES - moves) >> 1);
      }
      nextLo = forcedLo;
      nextHi = forcedHi;
    }

    nextLo &= ~(oppWinLo >>> 1);
    nextHi &= ~(oppWinHi >>> 1);

    if ((nextLo | nextHi) === 0) {
      return -((MAX_MOVES - moves) >> 1);
    }

    if (moves >= MAX_MOVES - 2) {
      return 0;
    }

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

    // Move ordering: center-first + threat count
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

    // Simple insertion sort (at most 7 items)
    for (let i = 1; i < mCols.length; i++) {
      const c = mCols[i];
      const s = mScores[i];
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
        posLo ^ maskLo,
        posHi ^ maskHi,
        maskLo | bLo,
        maskHi | bHi,
        moves + 1,
        -beta,
        -bestAlpha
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

  solvePosition(movesArr) {
    let posLo = 0, posHi = 0, maskLo = 0, maskHi = 0, moves = 0;
    for (const col of movesArr) {
      const bLo = (maskLo + COL_BOTTOM_LO[col]) & COL_MASK_LO[col];
      const bHi = (maskHi + COL_BOTTOM_HI[col]) & COL_MASK_HI[col];
      posLo ^= maskLo;
      posHi ^= maskHi;
      maskLo |= bLo;
      maskHi |= bHi;
      moves++;
    }

    // Immediate win check
    const possibleLo = (maskLo + BOTTOM_LO) & BOARD_LO;
    const possibleHi = (maskHi + BOTTOM_HI) & BOARD_HI;
    const [wLo, wHi] = winningCells(posLo, posHi, maskLo, maskHi);
    if ((wLo & possibleLo) | (wHi & possibleHi)) {
      return (MAX_MOVES + 1 - moves) >> 1;
    }

    let minB = -((MAX_MOVES - moves) >> 1);
    let maxB = (MAX_MOVES - 1 - moves) >> 1;
    while (minB < maxB) {
      let med = minB + ((maxB - minB) >> 1);
      const halfMin = Math.trunc(minB / 2);
      const halfMax = Math.trunc(maxB / 2);
      if (med <= 0 && halfMin < med) med = halfMin;
      else if (med >= 0 && halfMax > med) med = halfMax;

      const r = this.negamax(posLo, posHi, maskLo, maskHi, moves, med, med + 1);
      if (r <= med) maxB = r;
      else minB = r;
    }
    return minB;
  }

  analyzeColumns(movesArr) {
    let posLo = 0, posHi = 0, maskLo = 0, maskHi = 0, moves = 0;
    const legal = [];
    for (const col of movesArr) {
      const bLo = (maskLo + COL_BOTTOM_LO[col]) & COL_MASK_LO[col];
      const bHi = (maskHi + COL_BOTTOM_HI[col]) & COL_MASK_HI[col];
      posLo ^= maskLo;
      posHi ^= maskHi;
      maskLo |= bLo;
      maskHi |= bHi;
      moves++;
    }
    for (const col of CENTER_ORDER) {
      if (((maskLo & COL_TOP_LO[col]) | (maskHi & COL_TOP_HI[col])) === 0) {
        legal.push(col);
      }
    }
    const winNow = (MAX_MOVES + 1 - moves) >> 1;
    const columnScores = {};
    for (const col of legal) {
      const bLo = (maskLo + COL_BOTTOM_LO[col]) & COL_MASK_LO[col];
      const bHi = (maskHi + COL_BOTTOM_HI[col]) & COL_MASK_HI[col];
      if (hasWon(posLo | bLo, posHi | bHi)) {
        columnScores[col] = winNow;
      } else {
        const childMoves = [...movesArr, col];
        columnScores[col] = -this.solvePosition(childMoves);
      }
    }
    let bestMove = legal[0] ?? null;
    for (const col of legal) {
      if (columnScores[col] > columnScores[bestMove]) {
        bestMove = col;
      }
    }
    const score = bestMove !== null ? columnScores[bestMove] : 0;
    return { score, bestMove, columnScores };
  }

  stateKeyBigInt(movesArr) {
    let posLo = 0n, posHi = 0n, maskLo = 0n, maskHi = 0n;
    for (const col of movesArr) {
      const bLo = BigInt((Number(maskLo) + COL_BOTTOM_LO[col]) & COL_MASK_LO[col]);
      const bHi = BigInt((Number(maskHi) + COL_BOTTOM_HI[col]) & COL_MASK_HI[col]);
      posLo ^= maskLo;
      posHi ^= maskHi;
      maskLo |= bLo;
      maskHi |= bHi;
    }
    const kLo = posLo + maskLo + BigInt(BOTTOM_LO);
    const kHi = posHi + maskHi + BigInt(BOTTOM_HI);
    return kLo | (kHi << 28n);
  }
}

// CLI mode for quick benchmark, single query, or batch stdin JSONL
if (process.argv[1] && import.meta.url === `file:///${process.argv[1].replace(/\\/g, '/')}`) {
  const args = process.argv.slice(2);
  const solver = new FastConnect4Solver(22);
  if (args[0] === '--batch') {
    const raw = fs.readFileSync(0, 'utf8').trim();
    const lines = raw ? raw.split(/\r?\n/) : [];
    const results = [];
    for (const line of lines) {
      if (!line.trim()) continue;
      const movesArr = JSON.parse(line);
      const t0 = performance.now();
      const res = solver.analyzeColumns(movesArr);
      const dt = performance.now() - t0;
      results.push({ ...res, elapsed_ms: Number(dt.toFixed(2)) });
    }
    console.log(JSON.stringify(results));
  } else if (args[0] === '--cols') {
    const seq = args[1] ? args[1].split('').map(Number) : [];
    const t0 = performance.now();
    const res = solver.analyzeColumns(seq);
    const dt = performance.now() - t0;
    console.log(JSON.stringify({ ...res, nodes: solver.nodes, elapsed_ms: Number(dt.toFixed(2)) }));
  } else {
    const seq = args[0] ? args[0].split('').map(Number) : [3, 3, 3, 3, 2, 4, 2, 4, 2, 2];
    const t0 = performance.now();
    const sc = solver.solvePosition(seq);
    const dt = performance.now() - t0;
    console.log(JSON.stringify({ moves: seq, score: sc, nodes: solver.nodes, elapsed_ms: Number(dt.toFixed(2)) }));
  }
}

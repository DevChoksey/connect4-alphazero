/**
 * Pure Float32Array Connect4ResNet inference engine matching PyTorch Connect4ResNet
 * with BatchNorm2d folded into Conv2d weights and biases.
 */

const ROWS = 6;
const COLS = 7;
const SPATIAL = ROWS * COLS; // 42
const PAD_W = COLS + 2;      // 9
const PAD_H = ROWS + 2;      // 8
const PAD_SPATIAL = PAD_H * PAD_W; // 72

export class BrowserResNet {
  constructor(manifest, weightBuffer) {
    this.manifest = manifest;
    this.numBlocks = manifest.num_res_blocks;
    this.channels = manifest.channels;
    this.cPuct = manifest.c_puct || 1.75;

    const allFloats = new Float32Array(weightBuffer);
    this.t = {};
    for (const [name, meta] of Object.entries(manifest.tensors)) {
      this.t[name] = allFloats.subarray(meta.offset, meta.offset + meta.length);
    }

    // Reusable scratch buffers for zero-GC single-state inference
    const C = this.channels;
    this._padBuf = new Float32Array(Math.max(3, C) * PAD_SPATIAL);
    this._bufA = new Float32Array(C * SPATIAL);
    this._bufB = new Float32Array(C * SPATIAL);
    this._bufC = new Float32Array(C * SPATIAL);
    this._pFeat = new Float32Array(32 * SPATIAL);
    this._vFeat = new Float32Array(16 * SPATIAL);
    this._vHidden = new Float32Array(128);
  }

  _padInput(input, inCh) {
    const pad = this._padBuf;
    pad.fill(0, 0, inCh * PAD_SPATIAL);
    for (let c = 0; c < inCh; c++) {
      const srcBase = c * SPATIAL;
      const dstBase = c * PAD_SPATIAL;
      for (let r = 0; r < ROWS; r++) {
        const sRow = srcBase + r * COLS;
        const dRow = dstBase + (r + 1) * PAD_W + 1;
        for (let col = 0; col < COLS; col++) {
          pad[dRow + col] = input[sRow + col];
        }
      }
    }
    return pad;
  }

  _conv3x3(input, inCh, outCh, w, b, out, residual = null, applyRelu = true) {
    const pad = this._padInput(input, inCh);

    for (let oc = 0; oc < outCh; oc++) {
      const bias = b[oc];
      const outBase = oc * SPATIAL;
      out.fill(bias, outBase, outBase + SPATIAL);

      const wOcBase = oc * inCh * 9;
      for (let ic = 0; ic < inCh; ic++) {
        const wBase = wOcBase + ic * 9;
        const w0 = w[wBase], w1 = w[wBase + 1], w2 = w[wBase + 2];
        const w3 = w[wBase + 3], w4 = w[wBase + 4], w5 = w[wBase + 5];
        const w6 = w[wBase + 6], w7 = w[wBase + 7], w8 = w[wBase + 8];
        const pBase = ic * PAD_SPATIAL;

        for (let r = 0; r < ROWS; r++) {
          const row0 = pBase + r * PAD_W;
          const row1 = row0 + PAD_W;
          const row2 = row1 + PAD_W;
          const oRow = outBase + r * COLS;
          for (let col = 0; col < COLS; col++) {
            const sum =
              pad[row0 + col] * w0 + pad[row0 + col + 1] * w1 + pad[row0 + col + 2] * w2 +
              pad[row1 + col] * w3 + pad[row1 + col + 1] * w4 + pad[row1 + col + 2] * w5 +
              pad[row2 + col] * w6 + pad[row2 + col + 1] * w7 + pad[row2 + col + 2] * w8;
            out[oRow + col] += sum;
          }
        }
      }

      if (residual !== null) {
        for (let i = 0; i < SPATIAL; i++) {
          out[outBase + i] += residual[outBase + i];
        }
      }
      if (applyRelu) {
        for (let i = 0; i < SPATIAL; i++) {
          const v = out[outBase + i];
          if (v < 0) out[outBase + i] = 0;
        }
      }
    }
  }

  _conv1x1Relu(input, inCh, outCh, w, b, out) {
    for (let oc = 0; oc < outCh; oc++) {
      const bias = b[oc];
      const outBase = oc * SPATIAL;
      out.fill(bias, outBase, outBase + SPATIAL);
      const wBase = oc * inCh;
      for (let ic = 0; ic < inCh; ic++) {
        const weight = w[wBase + ic];
        const inBase = ic * SPATIAL;
        for (let i = 0; i < SPATIAL; i++) {
          out[outBase + i] += input[inBase + i] * weight;
        }
      }
      for (let i = 0; i < SPATIAL; i++) {
        if (out[outBase + i] < 0) out[outBase + i] = 0;
      }
    }
  }

  _linear(input, inDim, outDim, w, b, out, applyRelu = false) {
    for (let o = 0; o < outDim; o++) {
      let acc = b[o];
      const rowBase = o * inDim;
      for (let i = 0; i < inDim; i++) {
        acc += input[i] * w[rowBase + i];
      }
      out[o] = applyRelu && acc < 0 ? 0 : acc;
    }
  }

  predict(encodedState, legalMask) {
    const C = this.channels;
    const t = this.t;

    // Stem
    this._conv3x3(encodedState, 3, C, t['stem.w'], t['stem.b'], this._bufA, null, true);

    // Residual tower
    for (let bIdx = 0; bIdx < this.numBlocks; bIdx++) {
      this._conv3x3(
        this._bufA, C, C,
        t[`res${bIdx}.c1.w`], t[`res${bIdx}.c1.b`],
        this._bufB, null, true
      );
      this._conv3x3(
        this._bufB, C, C,
        t[`res${bIdx}.c2.w`], t[`res${bIdx}.c2.b`],
        this._bufC, this._bufA, true
      );
      // Swap _bufA and _bufC
      const tmp = this._bufA;
      this._bufA = this._bufC;
      this._bufC = tmp;
    }

    // Policy head
    this._conv1x1Relu(this._bufA, C, 32, t['p_conv.w'], t['p_conv.b'], this._pFeat);
    const logits = new Float32Array(COLS);
    this._linear(this._pFeat, 32 * SPATIAL, COLS, t['p_fc.w'], t['p_fc.b'], logits, false);

    // Masked softmax
    let maxL = -1e9;
    for (let c = 0; c < COLS; c++) {
      if (legalMask[c] > 0 && logits[c] > maxL) maxL = logits[c];
    }
    const priors = new Float32Array(COLS);
    let sumExp = 0;
    for (let c = 0; c < COLS; c++) {
      if (legalMask[c] > 0) {
        const e = Math.exp(logits[c] - maxL);
        priors[c] = e;
        sumExp += e;
      }
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 1;
    for (let c = 0; c < COLS; c++) priors[c] *= invSum;

    // Value head
    this._conv1x1Relu(this._bufA, C, 16, t['v_conv.w'], t['v_conv.b'], this._vFeat);
    this._linear(this._vFeat, 16 * SPATIAL, 128, t['v_fc1.w'], t['v_fc1.b'], this._vHidden, true);
    const valOut = new Float32Array(1);
    this._linear(this._vHidden, 128, 1, t['v_fc2.w'], t['v_fc2.b'], valOut, false);
    const value = Math.tanh(valOut[0]);

    return { priors, value, logits };
  }
}

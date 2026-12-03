// Row-column joint belief propagation for nonograms (round 3).
//
// Factor graph: cells are binary variables; each row and each column is a
// factor ("the line's filled runs equal its clue"). Messages are log-odds.
// A factor's message to a cell is computed exactly by a weighted
// forward-backward DP over that line (no placement enumeration): the DP
// weighs each placement by the product of the incoming messages of its
// cells, and the outgoing log-odds to cell c is the belief log-odds at c
// minus c's own incoming log-odds (so a factor's strong evidence is not
// cancelled by clamping the belief first).
//
// All budgets are work-counted (BP sweeps), never clock-based; the
// iteration is deterministic (fixed order, fixed damping, no randomness).

import { UNKNOWN, FILLED, EMPTY } from './solver.mjs';

export const CLAMP = 30;

const clamp = (v) => (v > CLAMP ? CLAMP : v < -CLAMP ? -CLAMP : v);

function logaddexp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  if (a < b) {
    const t = a;
    a = b;
    b = t;
  }
  const d = a - b;
  if (d > 30) return a;
  return a + Math.log1p(Math.exp(-d));
}

// Weighted forward-backward for one line.
// line: Int8Array(L) of UNKNOWN/FILLED/EMPTY assignments.
// lam: Float64Array(L) of incoming log-odds (FILLED vs EMPTY) for unknown cells.
// clue: block lengths.
// Returns null when the line has no valid placement given the assignments,
// else { logZ, logit } where logit[c] is the (unclamped) belief log-odds
// P(cell c FILLED) / P(cell c EMPTY) under this factor + incoming messages.
// logit is +/-Infinity when the factor forces the cell.
export function lineBeliefs(line, L, clue, lam) {
  const k = clue.length;
  const S = L + 1;
  const lw0 = new Float64Array(L);
  const lw1 = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      lw1[c] = 0;
      lw0[c] = -Infinity;
    } else if (line[c] === EMPTY) {
      lw1[c] = -Infinity;
      lw0[c] = 0;
    } else {
      lw1[c] = lam[c];
      lw0[c] = 0;
    }
  }
  const emptyPref = new Int32Array(S);
  for (let i = 0; i < L; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  // Prefix sums of lw1 with -Infinity replaced by 0: a block that fits
  // (no EMPTY inside, gated by emptyPref) has only finite lw1, so the
  // difference of these sums is the block's true log-weight.
  const w1pref = new Float64Array(S);
  for (let i = 0; i < L; i++) w1pref[i + 1] = w1pref[i] + (lw1[i] === -Infinity ? 0 : lw1[i]);

  // pref[j][i]: log weight of first j blocks in [0, i).
  const pref = new Float64Array((k + 1) * S);
  pref.fill(-Infinity);
  pref[0] = 0;
  for (let i = 1; i <= L; i++) pref[i] = pref[i - 1] + lw0[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S;
    const pb = (j - 1) * S;
    for (let i = 1; i <= L; i++) {
      let v = pref[base + i - 1] + lw0[i - 1]; // cell i-1 empty
      const s = i - len;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
        const bw = w1pref[i] - w1pref[s];
        let b = -Infinity;
        if (s === 0) {
          if (j === 1) b = bw;
        } else {
          b = pref[pb + s - 1] + lw0[s - 1] + bw;
        }
        v = logaddexp(v, b);
      }
      pref[base + i] = v;
    }
  }
  // suf[j][i]: log weight of blocks j..k-1 in [i, L).
  const suf = new Float64Array((k + 1) * S);
  suf.fill(-Infinity);
  suf[k * S + L] = 0;
  for (let i = L - 1; i >= 0; i--) suf[k * S + i] = suf[k * S + i + 1] + lw0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * S;
    const nb = (j + 1) * S;
    for (let i = L - 1; i >= 0; i--) {
      let v = suf[base + i + 1] + lw0[i]; // cell i empty
      const e = i + len;
      if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
        const bw = w1pref[e] - w1pref[i];
        let b = -Infinity;
        if (e === L) {
          if (j === k - 1) b = bw;
        } else {
          b = bw + lw0[e] + suf[nb + e + 1];
        }
        v = logaddexp(v, b);
      }
      suf[base + i] = v;
    }
  }
  const logZ = pref[k * S + L];
  if (logZ === -Infinity) return null;

  // log P(cell c FILLED): sum over blocks (j, s) covering c of the
  // placements with block j at [s, e). Accumulated in the linear domain
  // with a difference array, scaled by the max term to avoid overflow.
  const diff = new Float64Array(L + 1);
  let tMax = -Infinity;
  const terms = [];
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (emptyPref[e] - emptyPref[s] !== 0) continue;
      const bw = w1pref[e] - w1pref[s];
      let pre = -Infinity;
      if (s === 0) {
        if (j === 0) pre = 0;
      } else {
        pre = pref[j * S + s - 1] + lw0[s - 1];
      }
      if (pre === -Infinity) continue;
      let su = -Infinity;
      if (e === L) {
        if (j === k - 1) su = 0;
      } else {
        su = suf[(j + 1) * S + e + 1] + lw0[e];
      }
      if (su === -Infinity) continue;
      const t = pre + bw + su;
      terms.push(s, e, t);
      if (t > tMax) tMax = t;
    }
  }
  // log P(cell c EMPTY): logsumexp over j of pref[j][c] + lw0[c] + suf[j][c+1].
  const logP0 = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let v = -Infinity;
    for (let j = 0; j <= k; j++) {
      v = logaddexp(v, pref[j * S + c] + lw0[c] + suf[j * S + c + 1]);
    }
    logP0[c] = v - logZ;
  }
  const logit = new Float64Array(L);
  if (tMax === -Infinity) {
    // No block can be placed: every cell is certainly EMPTY.
    logit.fill(-Infinity);
  } else {
    for (let n = 0; n < terms.length; n += 3) {
      const w = Math.exp(terms[n + 2] - tMax);
      diff[terms[n]] += w;
      diff[terms[n + 1]] -= w;
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      // The difference array cancels only to floating-point residue
      // (~1e-17) past the last covering block; a run that small is a
      // certainly-empty cell, not a real probability.
      if (run < 1e-12) run = 0;
      // log P1 = log(run) + tMax - logZ
      const logP1 = run > 0 ? Math.log(run) + tMax - logZ : -Infinity;
      logit[c] = logP1 - logP0[c];
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) logit[c] = Infinity;
    else if (line[c] === EMPTY) logit[c] = -Infinity;
  }
  return { logZ, logit };
}

// Run joint row-column BP on `grid` (Int8Array, UNKNOWN/FILLED/EMPTY).
// Returns { rowMsg, colMsg, belief, iters, maxChange, converged, history,
// infeasible }. Messages are Float64Array(W*H) log-odds, clamped to +/-30.
// belief[c] = rowMsg[c] + colMsg[c] (or +/-30 for assigned cells).
export function runBP(puzzle, grid, opts = {}) {
  const { width: W, height: H } = puzzle;
  const maxIter = opts.maxIter ?? 60;
  const damp = opts.damp ?? 0.5;
  const tol = opts.tol ?? 0.01;
  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  const lineBuf = new Int8Array(Math.max(W, H));
  const lamBuf = new Float64Array(Math.max(W, H));
  const history = [];
  let iters = 0;
  let maxChange = Infinity;
  let converged = false;
  let infeasible = false;
  for (let it = 0; it < maxIter && !infeasible; it++) {
    maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        lamBuf[x] = colMsg[y * W + x];
      }
      const r = lineBeliefs(lineBuf, W, puzzle.rows[y], lamBuf);
      if (!r) {
        infeasible = true;
        break;
      }
      for (let x = 0; x < W; x++) {
        const cell = y * W + x;
        if (grid[cell] !== UNKNOWN) continue;
        const nw = clamp(r.logit[x] - colMsg[cell]);
        const old = rowMsg[cell];
        const upd = old + damp * (nw - old);
        rowMsg[cell] = upd;
        const ch = Math.abs(upd - old);
        if (ch > maxChange) maxChange = ch;
      }
    }
    if (infeasible) break;
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        lamBuf[y] = rowMsg[y * W + x];
      }
      const r = lineBeliefs(lineBuf, H, puzzle.cols[x], lamBuf);
      if (!r) {
        infeasible = true;
        break;
      }
      for (let y = 0; y < H; y++) {
        const cell = y * W + x;
        if (grid[cell] !== UNKNOWN) continue;
        const nw = clamp(r.logit[y] - rowMsg[cell]);
        const old = colMsg[cell];
        const upd = old + damp * (nw - old);
        colMsg[cell] = upd;
        const ch = Math.abs(upd - old);
        if (ch > maxChange) maxChange = ch;
      }
    }
    history.push(maxChange);
    iters = it + 1;
    if (maxChange < tol) {
      converged = true;
      break;
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    belief[i] =
      grid[i] === FILLED ? CLAMP : grid[i] === EMPTY ? -CLAMP : rowMsg[i] + colMsg[i];
  }
  return { rowMsg, colMsg, belief, iters, maxChange, converged, history, infeasible };
}

// Polarization summary of beliefs over unknown cells.
// Returns counts of |belief| in bins and the strongest cells.
export function polarize(puzzle, grid, belief) {
  const bins = { '>1': 0, '>3': 0, '>5': 0, '>10': 0, '>20': 0 };
  let unk = 0;
  const top = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    unk++;
    const a = Math.abs(belief[i]);
    if (a > 1) bins['>1']++;
    if (a > 3) bins['>3']++;
    if (a > 5) bins['>5']++;
    if (a > 10) bins['>10']++;
    if (a > 20) bins['>20']++;
    top.push([a, i, belief[i]]);
  }
  top.sort((a, b) => b[0] - a[0]);
  return { unk, bins, top: top.slice(0, 12) };
}

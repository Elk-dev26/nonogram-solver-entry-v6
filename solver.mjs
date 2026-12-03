// Nonogram solver: exact DP line solving to a fixed point, probing, and
// depth-first search over line placements (single cells as fallback).
// Written from scratch for this competition. Deterministic: every budget is
// counted in work units (line solves, search nodes, probe trials), never by
// the clock. No randomness, no network, no wall-clock reads; the program
// only reads /input and writes /output.

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

const COUNT_CAP = 1000000;
const ENUM_CAP = 512;

// ---------- puzzle text ----------

/** Parse puzzle.txt into {width, height, rows, cols} (clues per line). */
export function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** The block lengths of one full line of cells (FILLED runs). */
export function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/** Whether a complete grid satisfies every row and column clue. */
export function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), cols[x])) return false;
  }
  return true;
}

/** solution.txt text for a grid: '#' filled, '.' anything else, one row a line. */
export function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------- solver ----------

export class Solver {
  constructor(puzzle, budgets) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.grid = new Int8Array(this.W * this.H); // all UNKNOWN
    this.work = 0; // line solves spent
    this.nodes = 0; // search nodes visited
    this.trials = 0; // probe trials spent
    this.workLimit = budgets.work;
    this.nodeLimit = budgets.nodes;
    this.trialLimit = budgets.trials;
    // Probe (try every unknown cell both ways) at search nodes of at most
    // this depth: probing is what prunes the tree once a few guesses have
    // constrained the puzzle, but it is dear, so it is capped by depth and
    // by the global trial budget. 0 = probe only at the root (via solve).
    this.probeDepth = budgets.probeDepth === undefined ? 8 : budgets.probeDepth;
    // Probe trial order: false = index (row-major) order, true = most
    // constrained cells first. Index order sweeps the grid top to bottom,
    // so determinations accumulate coherently.
    this.probeSort = budgets.probeSort === undefined ? false : budgets.probeSort;
    // Line-placement branching only when the best line has at most this many
    // placements; otherwise fall back to single-cell branching (0 = always cells).
    this.lineBranchMax = budgets.lineBranchMax === undefined ? ENUM_CAP : budgets.lineBranchMax;
    // BP beliefs (Float64Array, log-odds) for BP-guided branching: when set,
    // pickCell chooses the unknown cell with the largest |belief| and the DFS
    // tries the BP-preferred value first. Null = the original fewest-unknowns
    // order with FILLED first.
    this.beliefs = null;
    this.maxL = Math.max(this.W, this.H);
    this.maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > this.maxK) this.maxK = c.length;
    const S = (this.maxK + 1) * (this.maxL + 1);
    this.pre = new Uint8Array(S);
    this.suf = new Uint8Array(S);
    this.cnt = new Int32Array(S);
    this.emptyPref = new Int32Array(this.maxL + 1);
    this.filledPref = new Int32Array(this.maxL + 1);
    this.fillMark = new Int32Array(this.maxL + 1);
    this.canEmpty = new Uint8Array(this.maxL);
    this.lineBuf = new Int8Array(this.maxL);
    this.lineOut = new Int8Array(this.maxL);
    this.lineVals = new Int8Array(this.maxL);
    this.rowCount = new Int32Array(this.H); // placements per line, refreshed by propagate
    this.colCount = new Int32Array(this.W);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
  }

  // ----- line DP -----
  // Fills pre/suf/cnt for `line` (length L) against `clue`.
  // pre[j*S+i]: first j blocks fit in cells [0,i), prefix fully determined.
  // suf[j*S+i]: blocks j.. fit in cells [i,L), suffix fully determined.
  // cnt[j*S+i]: number of such prefixes (capped at COUNT_CAP).
  // Returns the total placement count, or -1 when no placement fits.
  // Hot path: prefix checks are inlined, no closures.
  lineDP(line, L, clue) {
    const k = clue.length;
    const S = this.maxL + 1;
    const pre = this.pre;
    const suf = this.suf;
    const cnt = this.cnt;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) {
      pre[i] = filledPref[i] === 0 ? 1 : 0;
      cnt[i] = pre[i];
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S;
      const pb = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        let c = 0;
        if (pre[base + i - 1] && line[i - 1] !== FILLED) {
          ok = 1;
          c = cnt[base + i - 1];
        }
        const s = i - len;
        if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          if (s === 0) {
            if (j === 1) {
              ok = 1;
              c += 1;
            }
          } else if (line[s - 1] !== FILLED && pre[pb + s - 1]) {
            ok = 1;
            c += cnt[pb + s - 1];
          }
        }
        pre[base + i] = ok;
        cnt[base + i] = c > COUNT_CAP ? COUNT_CAP : c;
      }
    }
    if (!pre[k * S + L]) return -1;
    for (let i = 0; i <= L; i++) suf[k * S + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
    // Right boundary: no block fits in the empty suffix [L, L). The scratch
    // tables are reused across lines, and a longer line solved earlier may
    // have left a 1 here; it must be 0 for this line.
    for (let j = 0; j < k; j++) suf[j * S + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S;
      const nb = (j + 1) * S;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && suf[base + i + 1]) ok = 1;
        const e = i + len;
        if (!ok && e <= L && emptyPref[e] - emptyPref[i] === 0) {
          if (e === L) ok = j === k - 1 ? 1 : 0;
          else if (line[e] !== FILLED && suf[nb + e + 1]) ok = 1;
        }
        suf[base + i] = ok;
      }
    }
    return cnt[k * S + L];
  }

  // Solve one line exactly. Writes every cell all consistent placements
  // agree on into `out` (UNKNOWN where they disagree). Returns the placement
  // count, or -1 on contradiction.
  solveLine(line, L, clue, out) {
    const n = this.lineDP(line, L, clue);
    if (n < 0) return -1;
    const k = clue.length;
    const S = this.maxL + 1;
    const pre = this.pre;
    const suf = this.suf;
    const emptyPref = this.emptyPref;
    const fillMark = this.fillMark;
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (pre[j * S + c] && suf[j * S + c + 1]) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        const left = s === 0 ? j === 0 : line[s - 1] !== FILLED && pre[j * S + s - 1];
        if (!left) continue;
        const e = s + len;
        const right = e === L ? j === k - 1 : line[e] !== FILLED && suf[(j + 1) * S + e + 1];
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return -1;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return n;
  }

  // All placements of a line (each an array of block starts), or null when
  // there are none / too many to enumerate. Requires count <= ENUM_CAP.
  enumPlacements(line, L, clue) {
    const n = this.lineDP(line, L, clue);
    if (n < 0 || n > ENUM_CAP) return null;
    const k = clue.length;
    const S = this.maxL + 1;
    const pre = this.pre;
    const suf = this.suf;
    const emptyPref = this.emptyPref;
    const out = [];
    const starts = new Int32Array(k);
    const rec = (j, minS) => {
      if (j === k) {
        out.push(Array.from(starts));
        return;
      }
      const len = clue[j];
      for (let s = minS; s + len <= L; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        const left = s === 0 ? j === 0 : line[s - 1] !== FILLED && pre[j * S + s - 1];
        if (!left) continue;
        const e = s + len;
        const right = e === L ? j === k - 1 : line[e] !== FILLED && suf[(j + 1) * S + e + 1];
        if (!right) continue;
        starts[j] = s;
        rec(j + 1, e + 1);
        if (out.length > ENUM_CAP) return;
      }
    };
    rec(0, 0);
    return out;
  }

  /** Whether a fully known line matches its clue. */
  lineMatchesClue(line, L, clue) {
    return sameClue(lineClue(line.subarray(0, L)), clue);
  }

  // ----- dirty-set helpers (shared scratch, refilled before each use) -----
  setAllDirty() {
    this.rowDirty.fill(1);
    this.colDirty.fill(1);
  }
  setDirtyCell(cell) {
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
    this.rowDirty[(cell / this.W) | 0] = 1;
    this.colDirty[cell % this.W] = 1;
  }
  setDirtyLine(isRow, idx, changed) {
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
    if (isRow) {
      this.rowDirty[idx] = 1;
      for (const i of changed) this.colDirty[i] = 1;
    } else {
      this.colDirty[idx] = 1;
      for (const i of changed) this.rowDirty[i] = 1;
    }
  }

  // ----- propagation -----
  // Line solving to a fixed point. rowDirty/colDirty are consumed (zeroed as
  // lines are processed). `record` false keeps trial solves from touching
  // the stored per-line placement counts. Returns 'solved' | 'stuck' |
  // 'contradiction' | 'over' (work limit).
  propagate(grid, rowDirty, colDirty, record = true) {
    const { p, W, H } = this;
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          this.lineBuf[x] = grid[y * W + x];
          if (grid[y * W + x] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!this.lineMatchesClue(this.lineBuf, W, p.rows[y])) return 'contradiction';
          if (record) this.rowCount[y] = 1;
          continue;
        }
        if (++this.work > this.workLimit) return 'over';
        const c = this.solveLine(this.lineBuf, W, p.rows[y], this.lineOut);
        if (c < 0) return 'contradiction';
        if (record) this.rowCount[y] = c;
        for (let x = 0; x < W; x++) {
          if (this.lineOut[x] !== this.lineBuf[x]) {
            grid[y * W + x] = this.lineOut[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          this.lineBuf[y] = grid[y * W + x];
          if (grid[y * W + x] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!this.lineMatchesClue(this.lineBuf, H, p.cols[x])) return 'contradiction';
          if (record) this.colCount[x] = 1;
          continue;
        }
        if (++this.work > this.workLimit) return 'over';
        const c = this.solveLine(this.lineBuf, H, p.cols[x], this.lineOut);
        if (c < 0) return 'contradiction';
        if (record) this.colCount[x] = c;
        for (let y = 0; y < H; y++) {
          if (this.lineOut[y] !== this.lineBuf[y]) {
            grid[y * W + x] = this.lineOut[y];
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  // ----- probing -----
  // Try every unknown cell both ways (most constrained cells first); a value
  // that contradicts is ruled out, and cells both trials agree on are set.
  // Repeats while progress is made and trials remain. `skipInitial` skips
  // the opening propagation (the grid is already at a fixed point).
  probe(grid, skipInitial = false) {
    let st = 'stuck';
    if (!skipInitial) {
      this.setAllDirty();
      st = this.propagate(grid, this.rowDirty, this.colDirty);
      if (st !== 'stuck') return st;
    }
    const { W, H } = this;
    for (let moved = true; moved && this.trials < this.trialLimit; ) {
      moved = false;
      // order unknown cells: index order sweeps top to bottom (default);
      // most-constrained-first jumps to the tightest lines instead
      const cells = [];
      if (this.probeSort) {
        const rowUnk = new Int32Array(H);
        const colUnk = new Int32Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const y = (i / W) | 0;
          const x = i % W;
          rowUnk[y]++;
          colUnk[x]++;
          cells.push(i);
        }
        cells.sort((a, b) => {
          const sa = Math.min(rowUnk[(a / W) | 0], colUnk[a % W]);
          const sb = Math.min(rowUnk[(b / W) | 0], colUnk[b % W]);
          return sa - sb || a - b;
        });
      } else {
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      }
      for (const cell of cells) {
        if (this.trials >= this.trialLimit) break;
        if (grid[cell] !== UNKNOWN) continue;
        const gA = grid.slice();
        gA[cell] = FILLED;
        this.setDirtyCell(cell);
        const sA = this.propagate(gA, this.rowDirty, this.colDirty, false);
        this.trials++;
        if (sA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        if (sA === 'over') return 'over';
        const gB = grid.slice();
        gB[cell] = EMPTY;
        this.setDirtyCell(cell);
        const sB = this.propagate(gB, this.rowDirty, this.colDirty, false);
        this.trials++;
        if (sB === 'solved') {
          grid.set(gB);
          return 'solved';
        }
        if (sB === 'over') return 'over';
        if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
        if (sA === 'contradiction') {
          grid.set(gB);
          moved = true;
          continue;
        }
        if (sB === 'contradiction') {
          grid.set(gA);
          moved = true;
          continue;
        }
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) {
          this.setAllDirty();
          const s = this.propagate(grid, this.rowDirty, this.colDirty);
          if (s !== 'stuck') return s;
          moved = true;
        }
      }
    }
    // refresh per-line counts (trials must not have left them stale) and
    // confirm the fixed point on the real grid
    this.setAllDirty();
    return this.propagate(grid, this.rowDirty, this.colDirty);
  }

  // ----- search -----
  // Pick the line with the fewest placements in [2, lineBranchMax]; enumerate
  // its placements. Returns null when no line qualifies.
  chooseBranch(grid) {
    let best = null;
    let bestCount = this.lineBranchMax + 1;
    for (let y = 0; y < this.H; y++) {
      const c = this.rowCount[y];
      if (c >= 2 && c < bestCount) {
        bestCount = c;
        best = { isRow: true, idx: y };
      }
    }
    for (let x = 0; x < this.W; x++) {
      const c = this.colCount[x];
      if (c >= 2 && c < bestCount) {
        bestCount = c;
        best = { isRow: false, idx: x };
      }
    }
    if (!best) return null;
    const L = best.isRow ? this.W : this.H;
    const clue = best.isRow ? this.p.rows[best.idx] : this.p.cols[best.idx];
    for (let i = 0; i < L; i++) {
      this.lineBuf[i] = best.isRow ? grid[best.idx * this.W + i] : grid[i * this.W + best.idx];
    }
    const placements = this.enumPlacements(this.lineBuf, L, clue);
    if (!placements || placements.length < 2) return null;
    return { ...best, L, clue, placements };
  }

  // First unknown cell of the line (row or column) with the fewest unknowns.
  // When BP beliefs are set, instead pick the unknown cell with the largest
  // |belief| (the most confident guess) — BP-guided branching.
  pickCell(grid) {
    if (this.beliefs) {
      let best = -1;
      let bestA = -1;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const a = Math.abs(this.beliefs[i]);
        if (a > bestA) {
          bestA = a;
          best = i;
        }
      }
      if (best >= 0) return best;
    }
    let best = -1;
    let bestUnk = Infinity;
    for (let y = 0; y < this.H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < this.W; x++) {
        if (grid[y * this.W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * this.W + x;
        }
      }
      if (n > 0 && n < bestUnk) {
        bestUnk = n;
        best = first;
      }
    }
    for (let x = 0; x < this.W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < this.H; y++) {
        if (grid[y * this.W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * this.W + x;
        }
      }
      if (n > 0 && n < bestUnk) {
        bestUnk = n;
        best = first;
      }
    }
    return best;
  }

  // Write one placement into a grid copy. Returns the changed positions
  // along the line, or null when the placement conflicts with known cells.
  applyPlacement(g2, br, starts) {
    const { isRow, idx, L, clue } = br;
    const vals = this.lineVals;
    vals.fill(EMPTY, 0, L);
    for (let j = 0; j < clue.length; j++) {
      for (let c = starts[j]; c < starts[j] + clue[j]; c++) vals[c] = FILLED;
    }
    const changed = [];
    for (let i = 0; i < L; i++) {
      const cell = isRow ? idx * this.W + i : i * this.W + idx;
      if (g2[cell] === UNKNOWN) {
        g2[cell] = vals[i];
        changed.push(i);
      } else if (g2[cell] !== vals[i]) {
        return null;
      }
    }
    return changed;
  }

  // Depth-first search. `grid` is at a fixed point on entry, with unknowns
  // remaining. Settles the node by probing (shallow nodes only, while
  // trials remain), then branches. Returns a solved grid, or null
  // (contradiction / budget out).
  dfs(grid, depth) {
    if (++this.nodes > this.nodeLimit || depth > 5000) return null;
    if (depth <= this.probeDepth && this.trials < this.trialLimit) {
      const st = this.probe(grid, true);
      if (st === 'solved') return grid;
      if (st !== 'stuck') return null;
    }
    const br = this.chooseBranch(grid);
    if (br) {
      for (const starts of br.placements) {
        const g2 = grid.slice();
        const changed = this.applyPlacement(g2, br, starts);
        if (changed === null) continue;
        this.setDirtyLine(br.isRow, br.idx, changed);
        const st = this.propagate(g2, this.rowDirty, this.colDirty);
        if (st === 'solved') return g2;
        if (st !== 'stuck') continue;
        const r = this.dfs(g2, depth + 1);
        if (r) return r;
        if (this.nodes > this.nodeLimit || this.work > this.workLimit) return null;
      }
      return null;
    }
    const cell = this.pickCell(grid);
    if (cell < 0) return null;
    // Value order: BP-preferred value first when beliefs are set, else FILLED.
    const vals = this.beliefs && this.beliefs[cell] < 0 ? [EMPTY, FILLED] : [FILLED, EMPTY];
    for (const v of vals) {
      const g2 = grid.slice();
      g2[cell] = v;
      this.setDirtyCell(cell);
      const st = this.propagate(g2, this.rowDirty, this.colDirty);
      if (st === 'solved') return g2;
      if (st !== 'stuck') continue;
      const r = this.dfs(g2, depth + 1);
      if (r) return r;
      if (this.nodes > this.nodeLimit || this.work > this.workLimit) return null;
    }
    return null;
  }

  // Solve one puzzle: propagate, then search (which probes shallow nodes
  // and branches). Always returns a grid (partial when unsolved: unknowns
  // are written as '.' by gridText).
  solve() {
    const grid = this.grid;
    this.setAllDirty();
    const st = this.propagate(grid, this.rowDirty, this.colDirty);
    if (st === 'solved') return { grid, solved: true };
    if (st === 'stuck') {
      const r = this.dfs(grid, 0);
      if (r) return { grid: r, solved: true };
    }
    return { grid, solved: false };
  }
}

// Nonogram solver entry v6: v4 exact DP propagation + probing + DFS, with
// row-column joint belief propagation (bp.mjs) GUIDING the search instead of
// fixing cells. v4 fixed every cell with |belief|>10 in one batch; when any
// fix was wrong the grid was poisoned and unrecoverable. v6 never commits a
// BP cell irreversibly: BP beliefs order the DFS branching (most confident
// cell first, BP-preferred value first) and the search backtracks on wrong
// guesses. One program answers all 10 instances of a set. Reads
// /input/<id>/puzzle.txt, writes /output/<id>/solution.txt for each.
// Deterministic: every budget is counted in work units (line solves, BP
// sweeps, search nodes, probe trials), never by the clock. No randomness,
// no network.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { readPuzzle, gridText, Solver, UNKNOWN, FILLED, EMPTY } from './solver.mjs';
import { runBP } from './bp.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Per-puzzle DFS budgets (work-counted). Probing is capped shallow
// (probeDepth 2) and trials to 15k: deep probing is the main cost driver
// and BP-guided branching already directs the search, so the DFS must fail
// fast on a bad residual instead of burning the 60s wall.
function budgetsFor(puzzle) {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return { work: 100000, nodes: 10000, trials: 15000, lineBranchMax: 0, probeDepth: 2 };
  if (cells <= 2500) return { work: 300000, nodes: 20000, trials: 15000, lineBranchMax: 0, probeDepth: 2 };
  // Big: practice i008 needs 145k work / 8,035 nodes, so 200k / 12k leaves
  // headroom; a truly hard grid (freshA i010) fails fast at the cap.
  return { work: 200000, nodes: 12000, trials: 15000, lineBranchMax: 0, probeDepth: 2 };
}

const BP_SWEEPS = 60; // max sweeps per BP run (runBP also stops on convergence)
const BP_DAMP = 0.5;
const GLOBAL_WORK_LIMIT = 700000; // line solves across the set
const GLOBAL_SWEEP_LIMIT = 900; // BP sweeps across the set
let globalWork = 0;
let globalSweeps = 0;

// Solve one stuck puzzle: run BP for beliefs, then BP-guided DFS.
// Returns a grid (partial when unsolved: unknowns become '.').
function solveStuck(puzzle, s, budgets) {
  const grid = s.grid;
  if (globalSweeps >= GLOBAL_SWEEP_LIMIT) {
    // No BP budget left: plain DFS (beliefs unset).
    s.nodes = 0;
    s.work = 0;
    s.trials = 0;
    s.workLimit = Math.max(1000, Math.min(budgets.work, GLOBAL_WORK_LIMIT - globalWork));
    s.nodeLimit = budgets.nodes;
    s.trialLimit = budgets.trials;
    s.probeDepth = budgets.probeDepth;
    const r = s.dfs(grid, 0);
    globalWork += s.work;
    return r ?? grid;
  }
  const b = runBP(puzzle, grid, { maxIter: Math.min(BP_SWEEPS, GLOBAL_SWEEP_LIMIT - globalSweeps), damp: BP_DAMP });
  globalSweeps += b.iters;
  if (!b.infeasible) s.beliefs = b.belief;
  s.nodes = 0;
  s.work = 0;
  s.trials = 0;
  // Clamp the DFS work limit to the remaining global budget so a failing
  // residual can never eat the whole run.
  s.workLimit = Math.max(1000, Math.min(budgets.work, GLOBAL_WORK_LIMIT - globalWork));
  s.nodeLimit = budgets.nodes;
  s.trialLimit = budgets.trials;
  s.probeDepth = budgets.probeDepth;
  const r = s.dfs(grid, 0);
  globalWork += s.work;
  return r ?? grid;
}

// Puzzles smallest first, so the solvable ones are never starved by the
// global budget.
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height || (a.id < b.id ? -1 : 1));

for (const { id, puzzle } of puzzles) {
  const budgets = budgetsFor(puzzle);
  const s = new Solver(puzzle, budgets);
  const grid = s.grid;
  let out;
  if (globalWork >= GLOBAL_WORK_LIMIT) {
    // Global budget exhausted: propagation only, no search.
    s.workLimit = 3000;
    s.nodeLimit = 0;
    s.trialLimit = 0;
    out = s.solve().grid;
    globalWork += s.work;
  } else {
    s.setAllDirty();
    const st = s.propagate(grid, s.rowDirty, s.colDirty);
    globalWork += s.work;
    if (st === 'solved') {
      out = grid;
    } else if (st === 'stuck') {
      out = solveStuck(puzzle, s, budgets);
    } else {
      // contradiction / over: propagate-only grid (partial).
      out = grid;
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, out));
}

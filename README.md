# Nonogram solver — make.fun bounty entry

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for make.fun's [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty.

A nonogram solver in Node 22 (TypeScript entry point, plain JavaScript helpers): belief-propagation beliefs guide the exact DFS branching (most-confident cell first, BP-preferred value first) with backtracking, instead of committing BP cells irreversibly. Practice score 1,000,000 (10/10 puzzles solved), deterministic, about 16 s for the whole 10-puzzle set against a 60 s wall. On fresh generated sets it solves 17/20 big grids (v4 solved 11/20), mean fresh-set score ~940,000.

## Run

```
node main.ts
```

Reads each instance from `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`.

## Files

- `main.ts` — entry point: reads instances, drives the solver, writes solutions.
- `solver.mjs` — line solver and BP-guided exact DFS search.
- `bp.mjs` — belief-propagation propagation.
- `LICENSE` — MIT.

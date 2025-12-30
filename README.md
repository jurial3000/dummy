# Ghost in the Cell (local training)

This repo contains a small local simulator + runner for CodinGame “Ghost in the Cell”, a couple baseline bots, and a simple evolutionary trainer that optimizes a weighted heuristic policy.

## Quick start (Windows)

Activate your venv (optional if already activated):

- `./.venv/Scripts/Activate.ps1`

Use the venv python:

- `C:/Users/asueh/projects/ghost_in_the_cell/.venv/Scripts/python.exe`

## Run a match (bot vs bot)

- `python run_match.py --bot1 bot.py --bot2 bot2.py --games 50 --seed 1 --turn-timeout-ms 60`

Run the parameterized bot with a specific weights file:

- `python run_match.py --bot1 param_bot.py --bot1-arg weights_best_pool.json --bot2 bot.py --games 50 --seed 1 --turn-timeout-ms 60`

Notes:
- Multiple actions must be separated by `;` (the bots handle this).
- `--turn-timeout-ms` is enforced by the local runner.

## Train weights (Evolution / CEM)

The trainer (`train_es.py`) uses a Cross-Entropy Method (CEM)-style loop:
- sample many weight vectors around a running mean
- evaluate them in simulated games
- keep the best “elite” samples
- move the mean toward the elites and repeat

### Recommended setup (fast + robust)

Train for ~30 minutes, using parallel workers and a sampled opponent pool:

- `python train_es.py --base weights_best_pool.json --out weights_best_pool_30m.json --max-seconds 1800 --iters 1000000 --pop 60 --elite 15 --sigma 0.9 --seeds 10 --seed0 123 --pool-archive-size 20 --pool-include-base --pool-max-opponents 8 --jobs 0`

Key flags:
- `--jobs 0`: use all CPU cores (processes)
- `--pool-archive-size N`: keep N historical “best” snapshots
- `--pool-max-opponents K`: per iteration, evaluate against at most K opponents (samples from archive). This is the main speed knob.
- `--max-seconds`: time limit (s). Trainer writes `--out` every iteration and on Ctrl+C.

Persistent archive across runs:
- By default, the trainer uses `--archive-dir archive/` (auto-load + auto-save snapshots). This means your opponent pool carries over between runs.
- Disable with `--no-archive`.
- Control disk growth with `--archive-disk-limit`.

### Evaluate trained weights

- `python run_match.py --bot1 param_bot.py --bot1-arg weights_best_pool_30m.json --bot2 bot.py --games 100 --seed 10 --turn-timeout-ms 60`
- `python run_match.py --bot1 param_bot.py --bot1-arg weights_best_pool_30m.json --bot2 bot2.py --games 100 --seed 10 --turn-timeout-ms 60`

## Files

- `bot.py`: baseline bot (handwritten heuristics).
- `bot2.py`: alternate baseline bot.
- `param_bot.py`: CodinGame-pasteable bot that uses an embedded weight vector (or, locally, takes a weights JSON path as argv[1]).
- `local_referee/`: local game simulator/referee.
- `run_match.py`: spawns two bot processes and runs games.
- `train_es.py`: evolutionary trainer (CEM-style) for the weighted heuristic policy.

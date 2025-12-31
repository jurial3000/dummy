from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Idiot-safe training wrapper: resumes from weights_best.json (or weights_default.json), runs train_es.py with sensible defaults, and writes checkpoints."
    )
    ap.add_argument("--minutes", type=float, default=30.0, help="Training budget in minutes")
    ap.add_argument("--seed0", type=int, default=0, help="0 = auto (time-based), else fixed seed")
    ap.add_argument("--out", type=Path, default=Path("weights_best.json"), help="Where to write the current best weights")
    ap.add_argument("--archive-dir", type=Path, default=Path("archive"), help="Persistent opponent snapshot directory")
    ap.add_argument("--jobs", type=int, default=0, help="Parallel worker processes (0=auto)")

    ap.add_argument(
        "--eval",
        action="store_true",
        help="After training, run evaluation vs bot.py, bot2.py, and best_so_far.py",
    )
    ap.add_argument("--eval-games", type=int, default=100, help="Games per evaluation matchup")
    ap.add_argument("--eval-seed", type=int, default=10, help="Base seed for evaluation")
    ap.add_argument("--eval-timeout-ms", type=int, default=60, help="Per-turn timeout for evaluation")

    # You can override these if you want, but defaults are chosen to be stable.
    ap.add_argument("--pop", type=int, default=60)
    ap.add_argument("--elite", type=int, default=15)
    ap.add_argument("--sigma", type=float, default=0.9)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--pool-archive-size", type=int, default=20)
    ap.add_argument("--pool-max-opponents", type=int, default=8)

    # External opponent evaluation (subprocess; can be slow). Defaults are chosen to be cheap:
    # evaluate only the current best each iteration (external_weight=0) on 1 seed.
    ap.add_argument(
        "--external-seeds",
        type=int,
        default=1,
        help="External eval seeds per iteration (2 games/seed). 0 disables.",
    )
    ap.add_argument(
        "--external-weight",
        type=float,
        default=0.0,
        help="Blend external fitness into selection. 0=report best only (cheap), >0 is slower.",
    )
    ap.add_argument(
        "--external-topk",
        type=int,
        default=6,
        help="If external-weight>0, only top-K candidates get external eval (keeps training fast).",
    )
    ap.add_argument(
        "--external-timeout-ms",
        type=int,
        default=60,
        help="Per-turn timeout for external eval.",
    )
    ap.add_argument(
        "--no-best-so-far-opponent",
        action="store_true",
        help="Disable adding best_so_far.py as an external opponent during training.",
    )

    args = ap.parse_args()

    repo = Path(__file__).resolve().parent
    out_path = (repo / args.out).resolve()

    # Base selection: resume from last best if it exists, else start from default.
    default_base = (repo / "weights_default.json").resolve()
    best_base = out_path
    base_path = best_base if best_base.exists() else default_base

    runs_dir = repo / "weights_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    ts = _timestamp()

    # Always snapshot the base we started from (if it exists).
    if base_path.exists():
        shutil.copy2(base_path, runs_dir / f"base_{ts}.json")

    seed0 = int(time.time()) if int(args.seed0) == 0 else int(args.seed0)
    max_seconds = max(1.0, float(args.minutes) * 60.0)

    cmd = [
        sys.executable,
        str(repo / "train_es.py"),
        "--base",
        str(base_path),
        "--out",
        str(out_path),
        "--max-seconds",
        str(max_seconds),
        "--iters",
        "1000000000",
        "--pop",
        str(int(args.pop)),
        "--elite",
        str(int(args.elite)),
        "--sigma",
        str(float(args.sigma)),
        "--seeds",
        str(int(args.seeds)),
        "--seed0",
        str(seed0),
        "--pool-archive-size",
        str(int(args.pool_archive_size)),
        "--pool-include-base",
        "--pool-max-opponents",
        str(int(args.pool_max_opponents)),
        "--jobs",
        str(int(args.jobs)),
        "--archive-dir",
        str((repo / args.archive_dir).resolve()),
    ]

    # Add best_so_far.py as a stable regression opponent. In the default configuration
    # (external_weight=0, external_seeds=1) this is a cheap best-only report per iteration.
    if not bool(args.no_best_so_far_opponent):
        cmd += ["--external-bot", str((repo / "best_so_far.py").resolve())]
        cmd += ["--external-seeds", str(int(args.external_seeds))]
        cmd += ["--external-timeout-ms", str(int(args.external_timeout_ms))]
        cmd += ["--external-weight", str(float(args.external_weight))]
        cmd += ["--external-topk", str(int(args.external_topk))]

    print("Running:")
    print(" ".join(cmd))
    print(f"Base: {base_path.name}")
    print(f"Out:  {out_path.name}")
    print(f"Seed: {seed0}")

    subprocess.run(cmd, cwd=str(repo), check=False)

    # Always checkpoint the result (if it exists).
    if out_path.exists():
        shutil.copy2(out_path, runs_dir / f"best_{ts}.json")
        shutil.copy2(out_path, runs_dir / "best_latest.json")

    if args.eval and out_path.exists():
        run_match = (repo / "run_match.py").resolve()
        weights_arg = str(out_path)

        def _eval_vs(opponent: str) -> None:
            opp_path = (repo / opponent).resolve()
            print("\nEval:")
            print(f"  param_bot.py({out_path.name}) vs {opponent}")
            cmd_eval = [
                sys.executable,
                str(run_match),
                "--bot1",
                str(repo / "param_bot.py"),
                "--bot1-arg",
                weights_arg,
                "--bot2",
                str(opp_path),
                "--games",
                str(int(args.eval_games)),
                "--seed",
                str(int(args.eval_seed)),
                "--turn-timeout-ms",
                str(int(args.eval_timeout_ms)),
            ]
            subprocess.run(cmd_eval, cwd=str(repo), check=False)

        _eval_vs("bot.py")
        _eval_vs("bot2.py")
        _eval_vs("best_so_far.py")


if __name__ == "__main__":
    main()

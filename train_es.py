from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from local_referee.policy_bot import WeightConfig, WeightedHeuristicPolicy
from local_referee.referee import Game, MAX_ROUNDS

# Optional: subprocess evaluation vs external bots (bot.py/bot2.py)
# This is slower than in-process self-play, so it's off by default.
try:
    from run_match import run_one_game as _run_one_game_subprocess

    _HAS_RUN_MATCH = True
except Exception:
    _HAS_RUN_MATCH = False


_WORKER_POOL: Optional[List[Dict[str, float]]] = None
_WORKER_SEEDS: Optional[List[int]] = None


def _init_pool_worker(pool: List[Dict[str, float]], seeds: List[int]) -> None:
    global _WORKER_POOL, _WORKER_SEEDS
    _WORKER_POOL = pool
    _WORKER_SEEDS = seeds


def _pool_fitness_worker(candidate: Dict[str, float]) -> float:
    # Runs in a subprocess.
    if _WORKER_POOL is None or _WORKER_SEEDS is None:
        raise RuntimeError("worker not initialized")
    return eval_vs_pool(candidate, _WORKER_POOL, seeds=_WORKER_SEEDS)


# ---------
# Utilities
# ---------


def keys_for_training() -> List[str]:
    # Only float-valued keys are optimized.
    # You can extend this list as you add features.
    return [
        "move_bias",
        "move_prod",
        "move_enemy_bonus",
        "move_neutral_bonus",
        "neutral_focus_bonus",
        "move_dist",
        "move_need",
        "move_dst_units",
        "move_src_units",
        "reserve_base",
        "reserve_prod",
        "reserve_floor_base",
        "reserve_floor_prod",
        "frontline_reserve_base",
        "frontline_reserve_prod",
        "inc_bias",
        "inc_prod",
        "inc_dist_to_enemy",
        "inc_spare_units",
        "bomb_bias",
        "bomb_prod",
        "bomb_units",
        "bomb_dist",
    ]


def vector_from_weights(w: Dict[str, float], keys: List[str]) -> List[float]:
    return [float(w.get(k, 0.0)) for k in keys]


def weights_from_vector(base: Dict[str, float], keys: List[str], x: List[float]) -> Dict[str, float]:
    out = dict(base)
    for k, v in zip(keys, x):
        out[k] = float(v)
    return out


def _apply_sign_constraints_inplace(keys: List[str], x: List[float]) -> None:
    """Apply simple sign constraints to a sampled vector.

    These guardrails prevent the optimizer from learning degenerate solutions that
    exploit the policy math (e.g., negative reserves causing over-sending).
    """

    for i, k in enumerate(keys):
        if k in (
            "reserve_base",
            "reserve_prod",
            "reserve_floor_base",
            "reserve_floor_prod",
            "frontline_reserve_base",
            "frontline_reserve_prod",
        ):
            x[i] = max(0.0, x[i])
        elif k in ("inc_spare_units", "inc_dist_to_enemy"):
            x[i] = max(0.0, x[i])
        elif k in ("move_need", "move_dst_units"):
            x[i] = min(0.0, x[i])


@dataclass
class MatchResult:
    winner: int  # -1 draw, 0 player0, 1 player1
    score0: int
    score1: int


def play_game(policy0: WeightedHeuristicPolicy, policy1: WeightedHeuristicPolicy, seed: int) -> MatchResult:
    game = Game(seed=seed)

    reason = "maxRounds"
    for _ in range(MAX_ROUNDS):
        t0 = policy0.act_parsed(game, 0)
        t1 = policy1.act_parsed(game, 1)
        over, reason = game.step(t0, t1)
        if over:
            break

    w = game.winner()
    if w is None:
        winner = -1
    else:
        winner = w

    return MatchResult(winner=winner, score0=game.players[0].score, score1=game.players[1].score)


def _dedup_weight_dicts(ws: Iterable[Dict[str, float]]) -> List[Dict[str, float]]:
    seen: set[Tuple[Tuple[str, float], ...]] = set()
    out: List[Dict[str, float]] = []
    for w in ws:
        key = tuple(sorted((str(k), float(v)) for k, v in w.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(w)
    return out


def _load_weights_json(path: Path) -> Optional[Dict[str, float]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        out: Dict[str, float] = {}
        for k, v in data.items():
            if isinstance(v, bool):
                out[str(k)] = 1.0 if v else 0.0
            elif isinstance(v, (int, float)):
                out[str(k)] = float(v)
        return out
    except Exception:
        return None


def load_archive_dir(archive_dir: Path, *, limit: int) -> List[Dict[str, float]]:
    if limit <= 0:
        return []
    if not archive_dir.exists() or not archive_dir.is_dir():
        return []

    files = sorted(archive_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out: List[Dict[str, float]] = []
    for p in files[:limit]:
        w = _load_weights_json(p)
        if w:
            out.append(w)
    return _dedup_weight_dicts(out)


def save_archive_snapshot(
    archive_dir: Path,
    *,
    weights: Dict[str, float],
    best_f: float,
    iteration: int,
) -> Optional[Path]:
    try:
        archive_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        # filename safe on Windows: avoid ':'
        name = f"best_{ts}_it{iteration}_f{best_f:+.3f}.json".replace("+", "p").replace("-", "m")
        path = archive_dir / name
        path.write_text(json.dumps(weights, indent=2, sort_keys=True), encoding="utf-8")
        return path
    except Exception:
        return None


def prune_archive_dir(archive_dir: Path, *, keep: int) -> None:
    if keep <= 0:
        return
    if not archive_dir.exists() or not archive_dir.is_dir():
        return
    files = sorted(archive_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[keep:]:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass


def eval_vs_pool(
    candidate: Dict[str, float],
    opponents: List[Dict[str, float]],
    *,
    seeds: List[int],
) -> float:
    """Fitness from candidate perspective against an opponent pool.

    For each opponent and seed, plays two games to reduce first-mover bias.
    Returns average outcome in [-1, 1].
    """

    opps = _dedup_weight_dicts(opponents)
    if not opps:
        return 0.0

    p_c = WeightedHeuristicPolicy(WeightConfig(candidate))

    total = 0.0
    games = 0

    for opp in opps:
        p_o = WeightedHeuristicPolicy(WeightConfig(opp))
        for s in seeds:
            r1 = play_game(p_c, p_o, seed=s)
            total += 1.0 if r1.winner == 0 else (-1.0 if r1.winner == 1 else 0.0)
            games += 1

            r2 = play_game(p_o, p_c, seed=s + 100000)
            total += 1.0 if r2.winner == 1 else (-1.0 if r2.winner == 0 else 0.0)
            games += 1

    return total / max(1, games)


def eval_external_vs_bots(
    candidate: Dict[str, float],
    *,
    param_bot_path: Path,
    opponent_bots: List[Path],
    seeds: List[int],
    turn_timeout_ms: int,
) -> float:
    """Slow fitness term: run candidate via param_bot.py vs external bots.

    Uses two games per seed (swap positions). Returns avg outcome in [-1, 1].
    """

    if not opponent_bots:
        return 0.0
    if not _HAS_RUN_MATCH:
        raise RuntimeError("run_match.py import failed; cannot do external evaluation")

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    try:
        json.dump(candidate, tmp, indent=2, sort_keys=True)
        tmp.flush()
        tmp_path = Path(tmp.name)
    finally:
        tmp.close()

    total = 0.0
    games = 0

    try:
        for bot in opponent_bots:
            for s in seeds:
                r1 = _run_one_game_subprocess(
                    bot1=param_bot_path,
                    bot2=bot,
                    bot1_args=[str(tmp_path)],
                    bot2_args=[],
                    seed=s,
                    factory_count=None,
                    initial_units=None,
                    turn_timeout_ms=turn_timeout_ms,
                    verbose=False,
                )
                total += float(r1)
                games += 1

                r2 = _run_one_game_subprocess(
                    bot1=bot,
                    bot2=param_bot_path,
                    bot1_args=[],
                    bot2_args=[str(tmp_path)],
                    seed=s + 200000,
                    factory_count=None,
                    initial_units=None,
                    turn_timeout_ms=turn_timeout_ms,
                    verbose=False,
                )
                # r2 is from bot1 (opponent) perspective; negate for candidate perspective
                total += float(-r2)
                games += 1
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    return total / max(1, games)


# -----------------------------
# Cross-Entropy Method (CEM)
# -----------------------------


def cem_optimize(
    base: Dict[str, float],
    *,
    keys: List[str],
    iters: int,
    pop: int,
    elite: int,
    sigma: float,
    seeds_per_eval: int,
    seed0: int,
    out_path: Path,
    pool_archive_size: int,
    pool_include_base: bool,
    pool_include_best: bool,
    pool_max_opponents: int,
    archive_dir: Optional[Path],
    archive_disk_limit: int,
    external_bots: List[Path],
    external_seeds: int,
    external_timeout_ms: int,
    external_weight: float,
    external_topk: int,
    max_seconds: Optional[float],
    jobs: int,
) -> None:
    rng = random.Random(seed0)

    start_t = time.perf_counter()

    mean = vector_from_weights(base, keys)
    best_w = dict(base)
    best_f = -1e9

    # Archive of opponents to prevent overfitting to only the current best.
    # This is optionally loaded/saved to disk across runs.
    archive: List[Dict[str, float]] = []

    if archive_dir is not None:
        # Load recent snapshots (most recent first). Use pool_archive_size as the load limit.
        load_limit = pool_archive_size if pool_archive_size > 0 else 50
        archive = load_archive_dir(archive_dir, limit=load_limit)

    if jobs <= 0:
        jobs = os.cpu_count() or 1

    if external_bots and external_weight != 0.0 and jobs > 1 and int(external_topk) <= 0:
        raise ValueError(
            "external_weight with --jobs>1 is not supported unless --external-topk is set (>0). "
            "External eval is serial; use a small top-k to keep it reasonable."
        )

    try:
        for it in range(1, iters + 1):
            if max_seconds is not None:
                elapsed = time.perf_counter() - start_t
                if elapsed >= max_seconds:
                    print(f"stopping: max_seconds reached (elapsed={elapsed:.1f}s)")
                    break

            seeds = [seed0 + it * 1000 + i for i in range(seeds_per_eval)]

            # Build opponent pool.
            # To keep diversity without exploding compute, optionally sample a subset of archive opponents.
            must: List[Dict[str, float]] = []
            if pool_include_best:
                must.append(best_w)
            if pool_include_base:
                must.append(base)

            archive_ws = list(archive)

            sampled_archive: List[Dict[str, float]]
            if pool_max_opponents and pool_max_opponents > 0:
                # Fill remaining slots with archive samples (stable-ish across runs via rng).
                remaining = max(0, pool_max_opponents - len(must))
                if remaining <= 0:
                    sampled_archive = []
                elif len(archive_ws) <= remaining:
                    sampled_archive = list(archive_ws)
                else:
                    sampled_archive = rng.sample(archive_ws, remaining)
            else:
                sampled_archive = list(archive_ws)

            pool = _dedup_weight_dicts([*must, *sampled_archive])

            # Sample candidates first
            xs: List[List[float]] = []
            ws: List[Dict[str, float]] = []
            for _ in range(pop):
                x = [m + sigma * rng.gauss(0.0, 1.0) for m in mean]
                _apply_sign_constraints_inplace(keys, x)
                xs.append(x)
                ws.append(weights_from_vector(base, keys, x))

            # Evaluate pool fitness (parallelizable)
            if jobs == 1:
                f_pools = [eval_vs_pool(w, pool, seeds=seeds) for w in ws]
            else:
                # Use initializer to avoid copying pool+seeds for every task.
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=jobs,
                    initializer=_init_pool_worker,
                    initargs=(pool, seeds),
                ) as ex:
                    # chunksize helps reduce IPC overhead on Windows
                    chunksize = max(1, pop // (jobs * 4))
                    f_pools = list(ex.map(_pool_fitness_worker, ws, chunksize=chunksize))

            # Optionally blend in external fitness (serial; can be very slow)
            population: List[Tuple[float, List[float]]] = []
            if external_bots and external_weight != 0.0 and external_seeds > 0:
                ext_seeds = [seed0 + it * 3000 + j for j in range(external_seeds)]

                # To keep training practical, you can limit external eval to only the top-K
                # candidates by pool fitness (common two-stage evaluation trick).
                k = int(external_topk)
                if k <= 0:
                    k = len(ws)
                k = max(1, min(len(ws), k))

                top_idx = sorted(range(len(ws)), key=lambda idx: f_pools[idx], reverse=True)[:k]
                f_final = list(f_pools)
                for idx in top_idx:
                    f_ext = eval_external_vs_bots(
                        ws[idx],
                        param_bot_path=Path("param_bot.py").resolve(),
                        opponent_bots=external_bots,
                        seeds=ext_seeds,
                        turn_timeout_ms=external_timeout_ms,
                    )
                    f_final[idx] = (1.0 - external_weight) * f_pools[idx] + external_weight * f_ext

                population = [(f_final[i], xs[i]) for i in range(len(xs))]
            else:
                population = list(zip(f_pools, xs))

            population.sort(key=lambda t: t[0], reverse=True)
            elites = population[: max(1, elite)]

            # Update mean
            for j in range(len(mean)):
                mean[j] = sum(x[j] for _, x in elites) / len(elites)

            # Anneal sigma mildly
            sigma = max(0.05, sigma * 0.97)

            top_f, top_x = population[0]
            if top_f > best_f:
                best_f = top_f
                best_x = list(top_x)
                _apply_sign_constraints_inplace(keys, best_x)
                best_w = weights_from_vector(base, keys, best_x)

                archive.append(dict(best_w))
                archive = _dedup_weight_dicts(archive)
                if pool_archive_size > 0:
                    archive = archive[:pool_archive_size]

                if archive_dir is not None:
                    save_archive_snapshot(archive_dir, weights=best_w, best_f=best_f, iteration=it)
                    if archive_disk_limit > 0:
                        prune_archive_dir(archive_dir, keep=archive_disk_limit)

            msg = f"iter={it} sigma={sigma:.3f} best_f={best_f:.3f} iter_top={top_f:.3f}"
            if external_bots and external_weight == 0.0 and external_seeds > 0:
                ext_seeds = [seed0 + it * 3000 + j for j in range(external_seeds)]
                try:
                    f_ext_best = eval_external_vs_bots(
                        best_w,
                        param_bot_path=Path("param_bot.py").resolve(),
                        opponent_bots=external_bots,
                        seeds=ext_seeds,
                        turn_timeout_ms=external_timeout_ms,
                    )
                    msg += f" best_ext={f_ext_best:.3f}"
                except Exception:
                    msg += " best_ext=nan"
            print(msg)

            out_path.write_text(json.dumps(best_w, indent=2, sort_keys=True), encoding="utf-8")
    except KeyboardInterrupt:
        out_path.write_text(json.dumps(best_w, indent=2, sort_keys=True), encoding="utf-8")
        print("stopping: KeyboardInterrupt (saved current best)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train heuristic weights via CEM self-play")
    ap.add_argument("--base", type=Path, default=Path("weights_default.json"))
    ap.add_argument("--out", type=Path, default=Path("weights_best.json"))
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--elite", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, default=8, help="seeds per evaluation (2 games per seed)")
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=None, help="Stop after this many seconds (time limit)")

    ap.add_argument("--pool-archive-size", type=int, default=8, help="How many historical best snapshots to keep")
    ap.add_argument("--pool-include-base", action="store_true", help="Include base weights as a pool opponent")
    ap.add_argument("--pool-no-include-best", action="store_true", help="Do not include current best in pool")
    ap.add_argument(
        "--pool-max-opponents",
        type=int,
        default=0,
        help="If >0, limit number of pool opponents per iteration (samples from archive)",
    )

    ap.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("archive"),
        help="Directory for persistent opponent snapshots (auto-load + auto-save)",
    )
    ap.add_argument("--no-archive", action="store_true", help="Disable persistent archive loading/saving")
    ap.add_argument("--archive-disk-limit", type=int, default=200, help="Max snapshot json files kept in archive dir")

    ap.add_argument(
        "--external-bot",
        action="append",
        default=[],
        type=Path,
        help="External opponent bot path (repeatable). Slow if used in fitness.",
    )
    ap.add_argument("--external-seeds", type=int, default=0, help="Seeds for external eval per iteration (2 games/seed)")
    ap.add_argument("--external-timeout-ms", type=int, default=60)
    ap.add_argument(
        "--external-weight",
        type=float,
        default=0.0,
        help="Blend external fitness into selection: 0=report only, 1=only external",
    )
    ap.add_argument(
        "--external-topk",
        type=int,
        default=0,
        help="If external_weight>0, evaluate external fitness only for top-K candidates by pool fitness (0=all)",
    )

    ap.add_argument("--jobs", type=int, default=0, help="Parallel worker processes (0=auto)")

    args = ap.parse_args()

    base_w = WeightConfig.load(args.base).w
    keys = keys_for_training()

    external_bots = [p.resolve() for p in args.external_bot]

    archive_dir = None if args.no_archive else args.archive_dir.resolve()

    # Keep discrete flags from base
    cem_optimize(
        base_w,
        keys=keys,
        iters=args.iters,
        pop=args.pop,
        elite=args.elite,
        sigma=args.sigma,
        seeds_per_eval=args.seeds,
        seed0=args.seed0,
        out_path=args.out,
        pool_archive_size=args.pool_archive_size,
        pool_include_base=bool(args.pool_include_base),
        pool_include_best=not bool(args.pool_no_include_best),
        pool_max_opponents=int(args.pool_max_opponents),
        archive_dir=archive_dir,
        archive_disk_limit=int(args.archive_disk_limit),
        external_bots=external_bots,
        external_seeds=args.external_seeds,
        external_timeout_ms=args.external_timeout_ms,
        external_weight=float(args.external_weight),
        external_topk=int(args.external_topk),
        max_seconds=args.max_seconds,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()

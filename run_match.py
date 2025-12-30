from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from local_referee.bot_process import BotProcess
from local_referee.referee import Game, MAX_ROUNDS


def run_one_game(
    *,
    bot1: Path,
    bot2: Path,
    bot1_args: list[str],
    bot2_args: list[str],
    seed: int,
    factory_count: Optional[int],
    initial_units: Optional[int],
    turn_timeout_ms: int,
    verbose: bool,
) -> int:
    game = Game(seed=seed, factory_count=factory_count, initial_unit_count=initial_units)

    cmd1 = [sys.executable, str(bot1), *bot1_args]
    cmd2 = [sys.executable, str(bot2), *bot2_args]
    p1 = BotProcess(cmd1, cwd=bot1.parent)
    p2 = BotProcess(cmd2, cwd=bot2.parent)

    init_lines = game.get_init_input_lines()
    p1.send_lines(init_lines)
    p2.send_lines(init_lines)

    timeout_s = max(0.001, turn_timeout_ms / 1000.0)

    reason = "maxRounds"
    for _round in range(1, MAX_ROUNDS + 1):
        # Feed per-player turn input
        p1.send_lines(game.get_turn_input_lines(0))
        p2.send_lines(game.get_turn_input_lines(1))

        r1 = p1.read_line(timeout_s)
        r2 = p2.read_line(timeout_s)

        if r1.timed_out or r1.exited:
            line1 = ""
        else:
            line1 = r1.line
        if r2.timed_out or r2.exited:
            line2 = ""
        else:
            line2 = r2.line

        t1 = game.parse_player_output(0, line1)
        t2 = game.parse_player_output(1, line2)

        over, reason = game.step(t1, t2)

        if verbose and (_round % 10 == 0 or over):
            s0 = game.players[0].score
            s1 = game.players[1].score
            print(f"round={_round} score0={s0} score1={s1} over={over} {reason}")

        if over:
            break

    winner = game.winner()
    s0 = game.players[0].score
    s1 = game.players[1].score

    p1.terminate()
    p2.terminate()
    p1.wait(0.2)
    p2.wait(0.2)

    if verbose:
        print(f"seed={seed} end={reason} final score0={s0} score1={s1} winner={winner}")

    # Return match result from bot1 perspective
    if winner is None:
        return 0
    return 1 if winner == 0 else -1


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Ghost in the Cell match runner")
    ap.add_argument("--bot1", type=Path, required=True, help="Path to bot1 python script")
    ap.add_argument("--bot2", type=Path, required=True, help="Path to bot2 python script")
    ap.add_argument("--bot1-arg", action="append", default=[], help="Extra arg passed to bot1 (repeatable)")
    ap.add_argument("--bot2-arg", action="append", default=[], help="Extra arg passed to bot2 (repeatable)")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1, help="Base seed; each game uses seed+i")
    ap.add_argument("--factory-count", type=int, default=None)
    ap.add_argument("--initial-units", type=int, default=None)
    ap.add_argument("--turn-timeout-ms", type=int, default=60)
    ap.add_argument("--verbose", action="store_true")

    args = ap.parse_args()

    bot1 = args.bot1.resolve()
    bot2 = args.bot2.resolve()

    w = d = l = 0
    for i in range(args.games):
        res = run_one_game(
            bot1=bot1,
            bot2=bot2,
            bot1_args=args.bot1_arg,
            bot2_args=args.bot2_arg,
            seed=args.seed + i,
            factory_count=args.factory_count,
            initial_units=args.initial_units,
            turn_timeout_ms=args.turn_timeout_ms,
            verbose=args.verbose,
        )
        if res > 0:
            w += 1
        elif res < 0:
            l += 1
        else:
            d += 1

    print(f"bot1 vs bot2: W={w} D={d} L={l} (games={args.games})")


if __name__ == "__main__":
    main()

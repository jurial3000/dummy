from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from local_referee.referee import COST_INCREASE_PRODUCTION, Game, ParsedTurn


def _owner_rel(owner_abs: Optional[int], player_idx: int) -> int:
    if owner_abs is None:
        return 0
    return 1 if owner_abs == player_idx else -1


@dataclass
class WeightConfig:
    w: Dict[str, float]

    @staticmethod
    def load(path: Path) -> "WeightConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        # normalize ints to floats where appropriate
        out: Dict[str, float] = {}
        for k, v in data.items():
            if isinstance(v, bool):
                out[k] = 1.0 if v else 0.0
            elif isinstance(v, (int, float)):
                out[k] = float(v)
        return WeightConfig(out)

    def getf(self, key: str, default: float = 0.0) -> float:
        return float(self.w.get(key, default))

    def geti(self, key: str, default: int = 0) -> int:
        return int(self.w.get(key, default))


class WeightedHeuristicPolicy:
    """A candidate-action generator + linear scorer.

    This is designed to be optimized via evolutionary algorithms: the whole policy is the weight dict.
    """

    def __init__(self, weights: WeightConfig) -> None:
        self.weights = weights

    def act(self, game: Game, player_idx: int) -> str:
        if game.players[player_idx].dead:
            return "WAIT"

        factories = game.factories
        dist = game.dist
        me = player_idx
        enemy = 1 - player_idx

        my_factories = [f for f in factories if f.owner == me]
        if not my_factories:
            return "WAIT"

        enemy_factories = [f for f in factories if f.owner == enemy]
        neutral_factories = [f for f in factories if f.owner is None]

        # Incoming enemy troops soon (eta <= horizon)
        horizon = max(1, self.weights.geti("incoming_horizon", 3))
        incoming_enemy: Dict[int, int] = {f.id: 0 for f in my_factories}
        for t in game.troops:
            if t.owner == enemy and t.destination in incoming_enemy and t.remaining_turns <= horizon:
                incoming_enemy[t.destination] += t.unit_count

        actions: List[str] = []

        # Track local spending so we don't propose impossible sequences of actions.
        # IMPORTANT: do not mutate `game` inside policy evaluation (training relies on purity).
        spent: Dict[int, int] = {}

        # Optional bomb
        if self.weights.geti("bomb_enabled", 1) == 1 and game.players[player_idx].remaining_bombs > 0:
            early_turn = self.weights.geti("bomb_early_turn", 25)
            if game.turn <= early_turn and enemy_factories:
                # Choose best bomb target (linear score)
                best = None
                for ef in enemy_factories:
                    src = min(my_factories, key=lambda mf: dist[mf.id][ef.id])
                    d = dist[src.id][ef.id]
                    score = (
                        self.weights.getf("bomb_bias")
                        + self.weights.getf("bomb_prod") * ef.production_rate
                        + self.weights.getf("bomb_units") * ef.unit_count
                        + self.weights.getf("bomb_dist") * d
                    )
                    cand = (score, src.id, ef.id)
                    if best is None or cand[0] > best[0]:
                        best = cand
                if best is not None and best[0] > 0.0:
                    actions.append(f"BOMB {best[1]} {best[2]}")
                    bomb_route = (best[1], best[2])
                else:
                    bomb_route = None
            else:
                bomb_route = None
        else:
            bomb_route = None

        # Optional INC
        if self.weights.geti("inc_enabled", 1) == 1:
            # Distance to closest enemy for safety
            enemy_ids = [f.id for f in enemy_factories]
            for f in sorted(my_factories, key=lambda x: (x.production_rate, x.unit_count), reverse=True):
                if f.production_rate >= 3:
                    continue
                if f.unit_count < COST_INCREASE_PRODUCTION:
                    continue

                dte = 999
                if enemy_ids:
                    dte = min(dist[f.id][e] for e in enemy_ids)

                # spare units = current - reserve
                reserve = int(
                    self.weights.getf("reserve_base", 8.0)
                    + self.weights.getf("reserve_prod", 3.0) * f.production_rate
                    + incoming_enemy.get(f.id, 0)
                )
                already_spent = spent.get(f.id, 0)
                spare = max(0, (f.unit_count - already_spent) - reserve)

                score = (
                    self.weights.getf("inc_bias")
                    + self.weights.getf("inc_prod") * f.production_rate
                    + self.weights.getf("inc_dist_to_enemy") * dte
                    + self.weights.getf("inc_spare_units") * spare
                )
                if score > 0.0:
                    actions.append(f"INC {f.id}")
                    spent[f.id] = already_spent + COST_INCREASE_PRODUCTION

        # MOVE candidates
        for src in sorted(my_factories, key=lambda f: f.unit_count, reverse=True):
            reserve = int(
                self.weights.getf("reserve_base", 8.0)
                + self.weights.getf("reserve_prod", 3.0) * src.production_rate
                + incoming_enemy.get(src.id, 0)
            )
            already_spent = spent.get(src.id, 0)
            available = max(0, (src.unit_count - already_spent) - reserve)
            if available <= 0:
                continue

            best: Optional[Tuple[float, int, int, int]] = None  # (score, src, dst, need)

            for dst in factories:
                if dst.id == src.id:
                    continue
                if dst.owner == me:
                    continue
                if bomb_route is not None and (src.id, dst.id) == bomb_route:
                    continue

                d = dist[src.id][dst.id]

                # Defenders estimate at arrival (rough)
                defenders = dst.unit_count
                if dst.owner is not None:
                    disabled = dst.disabled
                    effective = max(0, d - disabled)
                    defenders += dst.production_rate * effective
                need = defenders + 1

                rel = _owner_rel(dst.owner, me)
                is_enemy = 1.0 if rel == -1 else 0.0
                is_neutral = 1.0 if rel == 0 else 0.0

                score = (
                    self.weights.getf("move_bias")
                    + self.weights.getf("move_prod") * dst.production_rate
                    + self.weights.getf("move_enemy_bonus") * is_enemy
                    + self.weights.getf("move_neutral_bonus") * is_neutral
                    + self.weights.getf("move_dist") * d
                    + self.weights.getf("move_need") * need
                    + self.weights.getf("move_dst_units") * dst.unit_count
                    + self.weights.getf("move_src_units") * src.unit_count
                )

                cand = (score, src.id, dst.id, need)
                if best is None or cand[0] > best[0]:
                    best = cand

            if best is None:
                continue

            _, s_id, d_id, need = best
            dst = factories[d_id]

            if dst.owner is None:
                if available >= need:
                    send = need
                else:
                    continue
            else:
                send = need if available >= need else max(0, available // 2)

            if send > 0:
                actions.append(f"MOVE {s_id} {d_id} {send}")

        if not actions:
            return "WAIT"
        return ";".join(actions)

    def act_parsed(self, game: Game, player_idx: int) -> ParsedTurn:
        return game.parse_player_output(player_idx, self.act(game, player_idx))

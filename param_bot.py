from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Factory:
    id: int
    owner_rel: int  # 1 = me, -1 = enemy, 0 = neutral
    units: int
    production: int
    disabled: int


@dataclass
class Troop:
    owner_rel: int  # 1 = me, -1 = enemy
    src: int
    dst: int
    units: int
    eta: int


def read_int() -> int:
    while True:
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        line = line.strip()
        if line:
            return int(line)


def load_weights(path: Path) -> Dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, float] = {}
    for k, v in data.items():
        if isinstance(v, bool):
            out[k] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def getf(w: Dict[str, float], key: str, default: float = 0.0) -> float:
    return float(w.get(key, default))


def geti(w: Dict[str, float], key: str, default: int = 0) -> int:
    return int(w.get(key, default))


def main() -> None:
    weights_path = Path(__file__).with_name("weights_default.json")
    if len(sys.argv) >= 2:
        weights_path = Path(sys.argv[1])
    w = load_weights(weights_path)

    try:
        factory_count = read_int()
        link_count = read_int()
    except EOFError:
        return

    dist = [[10**9] * factory_count for _ in range(factory_count)]
    neigh: List[List[Tuple[int, int]]] = [[] for _ in range(factory_count)]
    for i in range(factory_count):
        dist[i][i] = 0

    for _ in range(link_count):
        a, b, d = map(int, sys.stdin.readline().split())
        dist[a][b] = d
        dist[b][a] = d
        neigh[a].append((b, d))
        neigh[b].append((a, d))

    turn = 0
    bombs_left = 2
    bombed_targets: Set[int] = set()

    while True:
        try:
            entity_count = read_int()
        except EOFError:
            return

        turn += 1

        factories: List[Factory] = [Factory(i, 0, 0, 0, 0) for i in range(factory_count)]
        troops: List[Troop] = []

        for _ in range(entity_count):
            parts = sys.stdin.readline().split()
            if len(parts) != 7:
                continue
            entity_id_s, entity_type, arg1, arg2, arg3, arg4, arg5 = parts
            entity_id = int(entity_id_s)
            a1 = int(arg1)
            a2 = int(arg2)
            a3 = int(arg3)
            a4 = int(arg4)
            a5 = int(arg5)

            if entity_type == "FACTORY":
                factories[entity_id] = Factory(
                    id=entity_id,
                    owner_rel=a1,
                    units=a2,
                    production=a3,
                    disabled=a4,
                )
            elif entity_type == "TROOP":
                troops.append(Troop(owner_rel=a1, src=a2, dst=a3, units=a4, eta=a5))
            else:
                # BOMB: enemy information is partially hidden; ignore for this simple bot.
                pass

        my_factories = [f for f in factories if f.owner_rel == 1]
        enemy_factories = [f for f in factories if f.owner_rel == -1]

        if not my_factories:
            print("WAIT", flush=True)
            continue

        horizon = max(1, geti(w, "incoming_horizon", 3))
        incoming_enemy: Dict[int, int] = {f.id: 0 for f in my_factories}
        for t in troops:
            if t.owner_rel == -1 and t.dst in incoming_enemy and t.eta <= horizon:
                incoming_enemy[t.dst] += t.units

        actions: List[str] = []
        spent: Dict[int, int] = {}
        bomb_route: Optional[Tuple[int, int]] = None

        # BOMB (higher leagues)
        if geti(w, "bomb_enabled", 1) == 1 and bombs_left > 0 and enemy_factories:
            early_turn = geti(w, "bomb_early_turn", 25)
            if turn <= early_turn:
                best: Optional[Tuple[float, int, int]] = None  # score, src, dst
                for ef in enemy_factories:
                    if ef.id in bombed_targets:
                        continue

                    # only allow direct bomb routes
                    best_src = None
                    best_d = 10**9
                    for mf in my_factories:
                        d = dist[mf.id][ef.id]
                        if d < best_d:
                            best_d = d
                            best_src = mf
                    if best_src is None or best_d >= 10**9:
                        continue

                    score = (
                        getf(w, "bomb_bias")
                        + getf(w, "bomb_prod") * ef.production
                        + getf(w, "bomb_units") * ef.units
                        + getf(w, "bomb_dist") * best_d
                    )
                    cand = (score, best_src.id, ef.id)
                    if best is None or cand[0] > best[0]:
                        best = cand

                if best is not None and best[0] > 0.0:
                    actions.append(f"BOMB {best[1]} {best[2]}")
                    bombs_left -= 1
                    bombed_targets.add(best[2])
                    bomb_route = (best[1], best[2])

        # INC (higher leagues)
        if geti(w, "inc_enabled", 1) == 1:
            enemy_ids = [f.id for f in enemy_factories]
            for f in sorted(my_factories, key=lambda x: (x.production, x.units), reverse=True):
                if f.production >= 3:
                    continue
                if f.units < 10:
                    continue

                dte = 999
                if enemy_ids:
                    dte = min(dist[f.id][e] for e in enemy_ids)
                    if dte >= 10**9:
                        dte = 999

                reserve = int(
                    getf(w, "reserve_base", 8.0)
                    + getf(w, "reserve_prod", 3.0) * f.production
                    + incoming_enemy.get(f.id, 0)
                )
                already_spent = spent.get(f.id, 0)
                spare = max(0, (f.units - already_spent) - reserve)

                score = (
                    getf(w, "inc_bias")
                    + getf(w, "inc_prod") * f.production
                    + getf(w, "inc_dist_to_enemy") * dte
                    + getf(w, "inc_spare_units") * spare
                )
                if score > 0.0 and (f.units - already_spent) >= (10 + reserve):
                    actions.append(f"INC {f.id}")
                    spent[f.id] = already_spent + 10

        # MOVE
        for src in sorted(my_factories, key=lambda f: f.units, reverse=True):
            reserve = int(
                getf(w, "reserve_base", 8.0)
                + getf(w, "reserve_prod", 3.0) * src.production
                + incoming_enemy.get(src.id, 0)
            )
            already_spent = spent.get(src.id, 0)
            available = max(0, (src.units - already_spent) - reserve)
            if available <= 0:
                continue

            best: Optional[Tuple[float, int, int]] = None  # score, dst_id, need
            for dst_id, d in neigh[src.id]:
                dst = factories[dst_id]
                if dst.owner_rel == 1:
                    continue
                if bomb_route is not None and (src.id, dst_id) == bomb_route:
                    continue

                defenders = dst.units
                if dst.owner_rel != 0:
                    effective = max(0, d - dst.disabled)
                    defenders += dst.production * effective
                need = defenders + 1

                is_enemy = 1.0 if dst.owner_rel == -1 else 0.0
                is_neutral = 1.0 if dst.owner_rel == 0 else 0.0

                score = (
                    getf(w, "move_bias")
                    + getf(w, "move_prod") * dst.production
                    + getf(w, "move_enemy_bonus") * is_enemy
                    + getf(w, "move_neutral_bonus") * is_neutral
                    + getf(w, "move_dist") * d
                    + getf(w, "move_need") * need
                    + getf(w, "move_dst_units") * dst.units
                    + getf(w, "move_src_units") * src.units
                )

                cand = (score, dst_id, need)
                if best is None or cand[0] > best[0]:
                    best = cand

            if best is None:
                continue

            _, dst_id, need = best
            dst = factories[dst_id]

            if dst.owner_rel == 0:
                if available < need:
                    continue
                send = need
            else:
                send = need if available >= need else max(0, available // 2)

            if send > 0:
                actions.append(f"MOVE {src.id} {dst_id} {send}")

        print((";".join(actions) if actions else "WAIT"), flush=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Factory:
    id: int
    owner: int  # 1 = me, -1 = enemy, 0 = neutral
    units: int
    production: int
    disabled: int  # turns left with production disabled (bomb effect in higher leagues)

    def future_defenders(self, travel_time: int) -> int:
        """Rough estimate of defenders when a troop arriving in travel_time lands."""
        if self.owner == 0:
            # Neutral factories do not produce until captured.
            return self.units
        if self.disabled >= travel_time:
            return self.units
        effective_turns = travel_time - self.disabled
        return self.units + self.production * max(0, effective_turns)


@dataclass
class Troop:
    owner: int
    src: int
    dst: int
    units: int
    eta: int


@dataclass
class Bomb:
    owner: int
    src: int
    dst: int
    eta: int


def debug(*args: object) -> None:
    print(*args, file=sys.stderr)


def read_int() -> int:
    while True:
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        line = line.strip()
        if line != "":
            return int(line)


def main() -> None:
    try:
        factory_count = read_int()
        link_count = read_int()
    except EOFError:
        return

    # Distances are complete graph in the official referee, but we still store what we receive.
    dist = [[10**9] * factory_count for _ in range(factory_count)]
    for i in range(factory_count):
        dist[i][i] = 0

    for _ in range(link_count):
        a, b, d = map(int, sys.stdin.readline().split())
        dist[a][b] = d
        dist[b][a] = d

    # Persistent match state (needed for bombs / higher-league play)
    turn = 0
    bombs_left = 2  # In the official referee, higher leagues give 2 bombs.
    bombed_targets: Set[int] = set()

    # Main loop
    while True:
        # CodinGame sometimes feeds input without extra blank lines, but being defensive
        # here prevents accidental blocking/ValueError from malformed reads.
        try:
            entity_count = read_int()
        except EOFError:
            return

        turn += 1

        factories: Dict[int, Factory] = {}
        troops: List[Troop] = []
        bombs: List[Bomb] = []

        for _ in range(entity_count):
            entity_id, entity_type, arg1, arg2, arg3, arg4, arg5 = sys.stdin.readline().split()
            entity_id_i = int(entity_id)
            arg1_i = int(arg1)
            arg2_i = int(arg2)
            arg3_i = int(arg3)
            arg4_i = int(arg4)
            arg5_i = int(arg5)

            if entity_type == "FACTORY":
                factories[entity_id_i] = Factory(
                    id=entity_id_i,
                    owner=arg1_i,
                    units=arg2_i,
                    production=arg3_i,
                    disabled=arg4_i,
                )
            elif entity_type == "TROOP":
                troops.append(
                    Troop(
                        owner=arg1_i,
                        src=arg2_i,
                        dst=arg3_i,
                        units=arg4_i,
                        eta=arg5_i,
                    )
                )
            elif entity_type == "BOMB":
                # For enemy bombs, destination/eta can be hidden (-1).
                bombs.append(
                    Bomb(
                        owner=arg1_i,
                        src=arg2_i,
                        dst=arg3_i,
                        eta=arg4_i,
                    )
                )
            else:
                # BOMB (or other future entity types): ignored for now.
                pass

        my_factories = [f for f in factories.values() if f.owner == 1]
        enemy_factories = [f for f in factories.values() if f.owner == -1]
        neutral_factories = [f for f in factories.values() if f.owner == 0]

        if not my_factories:
            print("WAIT", flush=True)
            continue

        # Simple threat estimate: enemy troops landing soon on each of my factories.
        incoming_enemy_soon: Dict[int, int] = {f.id: 0 for f in my_factories}
        incoming_enemy_total: Dict[int, int] = {f.id: 0 for f in my_factories}
        for t in troops:
            if t.owner == -1 and t.dst in incoming_enemy_total:
                incoming_enemy_total[t.dst] += t.units
                if t.eta <= 3:
                    incoming_enemy_soon[t.dst] += t.units

        # Distance to closest enemy factory (used to decide safe INC).
        enemy_ids = [f.id for f in enemy_factories]
        dist_to_enemy: Dict[int, int] = {}
        for f in my_factories:
            if not enemy_ids:
                dist_to_enemy[f.id] = 10**9
            else:
                dist_to_enemy[f.id] = min(dist[f.id][e] for e in enemy_ids)

        actions: List[str] = []

        # ---
        # BOMB (higher leagues)
        # ---
        # Heuristic: early bomb on high-production, high-unit enemy factory.
        if bombs_left > 0 and enemy_factories and turn <= 25:
            # Prefer production 3, then most units.
            best_enemy = max(enemy_factories, key=lambda f: (f.production, f.units))
            if best_enemy.id not in bombed_targets and (best_enemy.production >= 2 and best_enemy.units >= 15):
                # Source: closest of my factories.
                src_bomb = min(my_factories, key=lambda f: dist[f.id][best_enemy.id])
                if src_bomb.id != best_enemy.id:
                    actions.append(f"BOMB {src_bomb.id} {best_enemy.id}")
                    bombs_left -= 1
                    bombed_targets.add(best_enemy.id)
                    bomb_route = (src_bomb.id, best_enemy.id)
                else:
                    bomb_route = None
            else:
                bomb_route = None
        else:
            bomb_route = None

        # ---
        # INC (higher leagues)
        # ---
        # Cost is 10 cyborgs in the official referee.
        COST_INC = 10
        for f in sorted(my_factories, key=lambda x: (x.production, x.units), reverse=True):
            if f.production >= 3:
                continue
            # Only upgrade if relatively safe and we can afford it.
            if dist_to_enemy.get(f.id, 0) >= 4 and f.units >= COST_INC + max(5, 2 * f.production) + incoming_enemy_soon.get(f.id, 0):
                actions.append(f"INC {f.id}")
                # Decrement a local view so we don't over-spend from this factory.
                f.units -= COST_INC

        # ---
        # MOVE
        # ---
        # Expand into high-production neutrals, then attack enemy production.
        for src in sorted(my_factories, key=lambda f: f.units, reverse=True):
            # Reserve a basic garrison + near-term threat.
            reserve = max(8, 3 * src.production) + incoming_enemy_soon.get(src.id, 0)
            available = max(0, src.units - reserve)
            if available <= 0:
                continue

            def best_target(src_factory: Factory) -> Optional[Tuple[Factory, int]]:
                candidates: List[Factory] = []

                # Prefer neutrals with production > 0 first.
                candidates.extend(sorted(neutral_factories, key=lambda f: (f.production, -f.units), reverse=True))
                candidates.extend(sorted(enemy_factories, key=lambda f: (f.production, -f.units), reverse=True))
                if not candidates:
                    return None

                best: Optional[Tuple[Factory, float, int]] = None
                for dst in candidates:
                    if dst.id == src_factory.id:
                        continue
                    if bomb_route is not None and (src_factory.id, dst.id) == bomb_route:
                        continue  # don't send troops on the same route as our bomb this turn

                    d = dist[src_factory.id][dst.id]
                    if d >= 10**8:
                        continue

                    defenders = dst.future_defenders(d)
                    need = defenders + 1

                    # Value higher production and closer distance.
                    # Neutrals get a big boost so we expand early.
                    value = (dst.production * 6.0) + (3.0 if dst.owner == 0 else 0.0)
                    cost = need
                    score = (cost / max(1.0, value)) * (d + 0.5)

                    if best is None or score < best[1]:
                        best = (dst, score, need)

                if best is None:
                    return None
                return (best[0], best[2])

            picked = best_target(src)
            if picked is None:
                continue
            dst, need = picked

            if dst.owner == 0:
                if available >= need:
                    actions.append(f"MOVE {src.id} {dst.id} {need}")
            else:
                # Attack if we can capture, or if we significantly outnumber the target now.
                if available >= need:
                    send = need
                else:
                    # Pressure attack: keep some units at home.
                    send = max(0, available // 2)
                if send > 0:
                    actions.append(f"MOVE {src.id} {dst.id} {send}")

        if actions:
            # In Wood 3, only the first MOVE is applied; in higher leagues, multiple actions work.
            print(";".join(actions), flush=True)
        else:
            print("WAIT", flush=True)


if __name__ == "__main__":
    main()

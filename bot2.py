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
    disabled: int


@dataclass
class Troop:
    owner: int  # 1 = me, -1 = enemy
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


def read_int() -> int:
    while True:
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        line = line.strip()
        if line:
            return int(line)


def simulate_cost_for_factory(
    factory: Factory,
    inbound: List[Tuple[int, int]],
    production: int,
) -> int:
    """Port of the Haskell `cost'` idea.

    Returns negative if (after resolving inbound troops) the factory is owned by me,
    positive otherwise. Magnitude is remaining unit count.

    inbound: list of (owner, units) where owner is 1 or -1, grouped per arrival already.
    production: factory.production

    Note: This is an approximation; it ignores bomb-disable for simplicity (same as the Haskell)."""

    # No inbound troops => cost is just current state.
    if not inbound:
        return -factory.units if factory.owner == 1 else factory.units

    owner = factory.owner
    units = factory.units

    # inbound is provided as a list of (eta, owner, units) but grouped by caller.
    # Here we accept pre-expanded as (eta, owner, units) ???
    raise RuntimeError("simulate_cost_for_factory called with wrong inbound shape")


def compute_costs(
    factories: List[Factory],
    troops: List[Troop],
) -> List[int]:
    """Compute a cost value per factory (Haskell-style).

    Negative => we own it and have spare units.
    Positive => we'd need that many units to own/keep it, given inbound troops.
    """

    by_dst: Dict[int, List[Troop]] = {}
    for t in troops:
        by_dst.setdefault(t.dst, []).append(t)

    costs: List[int] = [0 for _ in factories]

    for f in factories:
        inbound = by_dst.get(f.id, [])
        if not inbound:
            costs[f.id] = -f.units if f.owner == 1 else f.units
            continue

        # Group arrivals by eta
        groups: Dict[int, List[Troop]] = {}
        for t in inbound:
            groups.setdefault(t.eta, []).append(t)

        time = 0
        owner = f.owner
        units = f.units
        pr = f.production

        for eta in sorted(groups.keys()):
            delta = eta - time
            if owner != 0:
                units += pr * max(0, delta)

            arrivals = groups[eta]
            arriving_me = sum(t.units for t in arrivals if t.owner == 1)
            arriving_enemy = sum(t.units for t in arrivals if t.owner == -1)

            # Troops fight each other first.
            common = min(arriving_me, arriving_enemy)
            arriving_me -= common
            arriving_enemy -= common

            # Remaining troops fight the factory.
            if arriving_me > 0:
                if owner == 1:
                    units += arriving_me
                else:
                    if arriving_me > units:
                        owner = 1
                        units = arriving_me - units
                    else:
                        units -= arriving_me

            if arriving_enemy > 0:
                if owner == -1:
                    units += arriving_enemy
                else:
                    if arriving_enemy > units:
                        owner = -1
                        units = arriving_enemy - units
                    else:
                        units -= arriving_enemy

            time = eta

        # End: map to signed cost.
        costs[f.id] = -units if owner == 1 else units

    return costs


def compute_weighted_proximity(
    factories: List[Factory],
    dist: List[List[int]],
) -> List[Tuple[int, int]]:
    """Port of Haskell weightedTroopProximity.

    For each key factory, compute (ownForce, enemyForce) based on distances.
    Weighted force from a factory is cyborgs / max(dist-4, 1). Neutral factories ignored.
    """

    n = len(factories)
    out: List[Tuple[int, int]] = [(0, 0) for _ in range(n)]

    for key in range(n):
        own_force = 0
        enemy_force = 0
        for i, f in enumerate(factories):
            if f.owner == 0:
                continue
            d = max(dist[key][i] - 4, 1)
            weighted = f.units // d
            if f.owner == 1:
                own_force += weighted
            elif f.owner == -1:
                enemy_force += weighted
        out[key] = (own_force, enemy_force)

    return out


def compute_nutzen(
    factories: List[Factory],
    dist: List[List[int]],
) -> List[int]:
    prox = compute_weighted_proximity(factories, dist)
    nutz: List[int] = [0 for _ in factories]

    for i, f in enumerate(factories):
        own_force, enemy_force = prox[i]
        denom = max((enemy_force // 2), 1)
        if f.owner == 0:
            nutz[i] = ((3 * f.production) * own_force) // denom
        elif f.owner == -1:
            nutz[i] = ((6 * f.production) * own_force) // denom
        else:
            nutz[i] = ((9 * f.production) * own_force) // denom

    return nutz


def get_own_max_factory(factories: List[Factory]) -> Optional[Factory]:
    own = [f for f in factories if f.owner == 1]
    if not own:
        return None
    return max(own, key=lambda f: f.units)


def pick_bomb_target(
    factories: List[Factory],
    bombs_left: int,
    bomb_timer: int,
    last_target: Optional[int],
) -> Optional[Tuple[int, int]]:
    """Port-ish of pickBestBombTarget/boom.

    Choose an enemy production-3 factory if possible, otherwise production-2.
    Launch only if bombs_left > 0 and (bomb_timer <= 0 or target != last_target).

    Returns (src, dst).
    """

    if bombs_left <= 0:
        return None

    my_factories = [f for f in factories if f.owner == 1]
    if not my_factories:
        return None

    candidates = [f for f in factories if f.owner == -1 and f.production == 3]
    if len(candidates) < 2:
        candidates = [f for f in factories if f.owner == -1 and f.production == 2]

    if not candidates:
        return None

    # Deterministic: pick by highest units.
    candidates.sort(key=lambda f: f.units, reverse=True)

    target = candidates[0].id
    if last_target is not None and target == last_target and len(candidates) > 1:
        target = candidates[1].id

    if last_target is not None and target == last_target and bomb_timer > 0:
        return None

    src = my_factories[0].id
    return (src, target)


def from_max_to_closest_not_own(
    factories: List[Factory],
    dist: List[List[int]],
    costs: List[int],
) -> Optional[Tuple[int, int, int]]:
    """Port of fromMaxToClosestNotOwn/getClosestNotOwn.

    Returns (src, dst, units) or None.
    """

    src_f = get_own_max_factory(factories)
    if src_f is None:
        return None

    start = src_f.id
    own_cy = src_f.units

    candidates: List[int] = []
    for f in factories:
        if f.id == start:
            continue
        if f.owner == 1:
            continue
        if f.production < 1:
            continue
        # Haskell constraints
        if own_cy <= costs[f.id]:
            continue
        if own_cy <= dist[start][f.id] * 2:
            continue
        if costs[f.id] < 0:
            continue
        candidates.append(f.id)

    if not candidates:
        return None

    dst = min(candidates, key=lambda fid: dist[start][fid])
    target = factories[dst]

    if target.owner == 0:
        send = target.units + 1
    else:
        send = costs[dst] + target.production + 1

    if send <= 0:
        return None

    send = min(send, src_f.units)
    if send <= 0:
        return None

    return (start, dst, send)


def max_nutzen_cost_moves(
    factories: List[Factory],
    dist: List[List[int]],
    costs: List[int],
    nutz: List[int],
) -> List[Tuple[int, int, int]]:
    """Port-ish of getMaxNutzenCostMove.

    Picks one target factory with best ratio (nutzen / cost), then funds it from safe sources
    (own factories with negative cost).

    Returns list of (src, dst, units) moves.
    """

    enemy_production = sum(3 * f.production for f in factories if f.owner == -1)

    best_idx: Optional[int] = None
    best_ratio = -1.0
    for i, (c, n) in enumerate(zip(costs, nutz)):
        denom = 1 if c == 0 else abs(c)
        ratio = n / denom
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = i

    if best_idx is None:
        return []

    # If the best target is already ours (negative cost), do nothing.
    if costs[best_idx] < 0:
        return []

    to_pay = costs[best_idx] + enemy_production
    if to_pay <= 0:
        return []

    # Candidate sources are our factories with negative cost.
    sources: List[Tuple[int, int]] = []  # (factory_id, available_units)
    for f in factories:
        if f.owner != 1:
            continue
        c = costs[f.id]
        if c < 0:
            available = max(0, abs(c) - 1)
            if available > 0:
                sources.append((f.id, available))

    if not sources:
        return []

    sources.sort(key=lambda x: dist[x[0]][best_idx])

    moves: List[Tuple[int, int, int]] = []
    for src, available in sources:
        if to_pay <= 0:
            break
        send = min(available, to_pay)
        if send > 0:
            moves.append((src, best_idx, send))
            to_pay -= send

    if to_pay > 0:
        return []

    return moves


def main() -> None:
    try:
        factory_count = read_int()
        link_count = read_int()
    except EOFError:
        return

    dist = [[10**9] * factory_count for _ in range(factory_count)]
    for i in range(factory_count):
        dist[i][i] = 0

    for _ in range(link_count):
        a, b, d = map(int, sys.stdin.readline().split())
        dist[a][b] = d
        dist[b][a] = d

    turn = 0
    bombs_left = 2
    bomb_timer = 0
    last_bomb_target: Optional[int] = None

    while True:
        try:
            entity_count = read_int()
        except EOFError:
            return

        turn += 1
        bomb_timer = max(0, bomb_timer - 1)

        factories: List[Factory] = [Factory(i, 0, 0, 0, 0) for i in range(factory_count)]
        troops: List[Troop] = []

        for _ in range(entity_count):
            parts = sys.stdin.readline().split()
            if not parts:
                continue
            entity_id = int(parts[0])
            entity_type = parts[1]
            arg1 = int(parts[2])
            arg2 = int(parts[3])
            arg3 = int(parts[4])
            arg4 = int(parts[5])
            arg5 = int(parts[6])

            if entity_type == "FACTORY":
                factories[entity_id] = Factory(
                    id=entity_id,
                    owner=arg1,
                    units=arg2,
                    production=arg3,
                    disabled=arg4,
                )
            elif entity_type == "TROOP":
                troops.append(Troop(owner=arg1, src=arg2, dst=arg3, units=arg4, eta=arg5))
            else:
                # Bombs not needed for this bot's internal sim.
                pass

        my_factories = [f for f in factories if f.owner == 1]
        if not my_factories:
            print("WAIT", flush=True)
            continue

        costs = compute_costs(factories, troops)
        nutz = compute_nutzen(factories, dist)

        actions: List[str] = []

        # --- Bomb logic ---
        bomb_choice = pick_bomb_target(factories, bombs_left, bomb_timer, last_bomb_target)
        if bomb_choice is not None:
            src, dst = bomb_choice
            actions.append(f"BOMB {src} {dst}")
            bombs_left -= 1
            bomb_timer = 5
            last_bomb_target = dst

        # --- Movement logic ---
        if turn < 6:
            # Early: repeatedly expand from max factory to closest viable target.
            for _ in range(6):
                move = from_max_to_closest_not_own(factories, dist, costs)
                if move is None:
                    break
                src, dst, send = move
                actions.append(f"MOVE {src} {dst} {send}")

                # Apply a minimal local update (so repeated moves don't overspend).
                factories[src].units -= send
                if factories[src].units < 0:
                    factories[src].units = 0
        else:
            # Later: choose best cost/nutzen target and fund from safe sources.
            moves = max_nutzen_cost_moves(factories, dist, costs, nutz)
            for src, dst, send in moves:
                actions.append(f"MOVE {src} {dst} {send}")

        if actions:
            print(";".join(actions), flush=True)
        else:
            print("WAIT", flush=True)


if __name__ == "__main__":
    main()

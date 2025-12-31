from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple



DEBUG = False
OUTPUT_CAP = 512


W: Dict[str, float] = {
    "bomb_bias": 1.1063437887326228,
    "bomb_dist": -2.530881403897263,
    "bomb_early_turn": 25.0,
    "bomb_enabled": 1.0,
    "bomb_min_my_factories": 2.0,
    "bomb_prod": 4.79155628867034,
    "bomb_units": 1.6429737714516381,
    "inc_bias": 0.587910805423072,
    "inc_dist_to_enemy": 0.8455546403706212,
    "inc_enabled": 1.0,
    "inc_min_my_factories": 2.0,
    "inc_min_turn": 2.0,
    "inc_prod": -6.404894819853926,
    "inc_spare_units": 0.0,
    "incoming_horizon": 3.0,
    "min_inc_spare": 2.0,
    "min_move_units": 2.0,
    "move_bias": 1.2367368737679247,
    "move_dist": -5.329252656168499,
    "move_dst_units": 0.0,
    "move_enemy_bonus": 4.749647675778643,
    "move_incoming_horizon": 5.0,
    "move_need": 0.0,
    "move_neutral_bonus": 2.2593506985300293,
    "move_prod": 9.882955815895672,
    "move_src_units": -1.0311406023281635,
    "neutral_focus_bonus": 3.0,
    "neutral_focus_until_my_factories": 4.0,
    "reinforce_enabled": 1.0,
    "reinforce_min_send": 1.0,
    "reserve_base": 0.0,
    "reserve_prod": 0.29774775446883256
}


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


def getf(w: Dict[str, float], key: str, default: float = 0.0) -> float:
    return float(w.get(key, default))


def geti(w: Dict[str, float], key: str, default: int = 0) -> int:
    return int(w.get(key, default))


def sanitize_msg(text: str) -> str:
    # Must never contain ';' (command separator) or newlines.
    # Keep it ASCII-ish to avoid any encoding surprises.
    text = text.replace(";", ",")
    text = text.replace("\r", " ").replace("\n", " ")
    cleaned_chars: List[str] = []
    for ch in text:
        o = ord(ch)
        if 32 <= o < 127:
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append(" ")
    return " ".join("".join(cleaned_chars).split())


def append_msg_with_cap(base_action_line: str, msg: str, cap: int = OUTPUT_CAP) -> str:
    # Ensure the final printed line is <= cap by truncating (or dropping) MSG only.
    msg = sanitize_msg(msg)
    prefix = base_action_line + ";MSG "
    if len(prefix) >= cap:
        return base_action_line
    remaining = cap - len(prefix)
    if remaining <= 0:
        return base_action_line
    return prefix + msg[:remaining]


def main() -> None:
    w = W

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
        neutral_factories = [f for f in factories if f.owner_rel == 0]

        def build_turn_msg(action_count: int) -> str:
            my_u = sum(f.units for f in my_factories)
            en_u = sum(f.units for f in enemy_factories)
            return (
                f"t={turn} b={bombs_left} mf={len(my_factories)} ef={len(enemy_factories)} "
                f"nf={len(neutral_factories)} mu={my_u} eu={en_u} tr={len(troops)} a={action_count}"
            )

        if not my_factories:
            out = "WAIT"
            if DEBUG:
                out = append_msg_with_cap(out, build_turn_msg(0), cap=OUTPUT_CAP)
            print(out, flush=True)
            continue

        horizon = max(1, geti(w, "incoming_horizon", 3))
        incoming_enemy: Dict[int, int] = {f.id: 0 for f in my_factories}
        incoming_me: Dict[int, int] = {f.id: 0 for f in my_factories}
        horizon_move = max(1, geti(w, "move_incoming_horizon", horizon))
        incoming_me_all: Dict[int, int] = {i: 0 for i in range(factory_count)}
        for t in troops:
            if t.owner_rel == -1 and t.dst in incoming_enemy and t.eta <= horizon:
                incoming_enemy[t.dst] += t.units
            if t.owner_rel == 1 and t.dst in incoming_me and t.eta <= horizon:
                incoming_me[t.dst] += t.units
            if t.owner_rel == 1 and t.eta <= horizon_move:
                incoming_me_all[t.dst] += t.units

        actions: List[str] = []
        spent: Dict[int, int] = {}
        bomb_route: Optional[Tuple[int, int]] = None

        min_move_units = max(1, geti(w, "min_move_units", 2))
        min_inc_spare = max(0, geti(w, "min_inc_spare", 2))
        reinforce_enabled = geti(w, "reinforce_enabled", 1) == 1
        reinforce_min_send = max(1, geti(w, "reinforce_min_send", 1))
        inc_min_turn = max(1, geti(w, "inc_min_turn", 2))
        inc_min_my_factories = max(1, geti(w, "inc_min_my_factories", 2))
        bomb_min_my_factories = max(1, geti(w, "bomb_min_my_factories", 2))
        neutral_focus_until = max(1, geti(w, "neutral_focus_until_my_factories", 4))
        neutral_focus_bonus = getf(w, "neutral_focus_bonus", 0.0)

        # REINFORCE threatened factories (defense first)
        # Only supports direct-link reinforcement (consistent with our neighbor-only MOVE policy).
        if reinforce_enabled:
            threatened: List[Tuple[int, int]] = []  # (need_units, dst_id)
            for dst in my_factories:
                inc_e = incoming_enemy.get(dst.id, 0)
                if inc_e <= 0:
                    continue
                inc_m = incoming_me.get(dst.id, 0)
                need = inc_e - (dst.units + inc_m) + 1
                if need > 0:
                    threatened.append((need, dst.id))

            threatened.sort(reverse=True)

            for need, dst_id in threatened:
                if need <= 0:
                    continue

                sources: List[Tuple[int, int]] = []  # (dist, src_id)
                for src in my_factories:
                    if src.id == dst_id:
                        continue
                    for nb, d in neigh[src.id]:
                        if nb == dst_id:
                            sources.append((d, src.id))
                            break

                sources.sort()

                for d, src_id in sources:
                    if need <= 0:
                        break

                    if bomb_route is not None and (src_id, dst_id) == bomb_route:
                        continue

                    src = factories[src_id]
                    if src.owner_rel != 1:
                        continue

                    reserve = int(
                        getf(w, "reserve_base", 8.0)
                        + getf(w, "reserve_prod", 3.0) * src.production
                        + incoming_enemy.get(src.id, 0)
                    )
                    reserve = max(0, reserve)
                    already_spent = spent.get(src.id, 0)
                    available = max(0, (src.units - already_spent) - reserve)
                    if available <= 0:
                        continue

                    send = min(available, need)
                    if send < reinforce_min_send:
                        continue

                    actions.append(f"MOVE {src.id} {dst_id} {send}")
                    spent[src.id] = already_spent + send
                    need -= send

        # BOMB (higher leagues)
        if (
            geti(w, "bomb_enabled", 1) == 1
            and bombs_left > 0
            and enemy_factories
            and len(my_factories) >= bomb_min_my_factories
        ):
            early_turn = geti(w, "bomb_early_turn", 25)
            if turn <= early_turn:
                best: Optional[Tuple[float, int, int]] = None  # score, src, dst
                for ef in enemy_factories:
                    if ef.id in bombed_targets:
                        continue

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
        if (
            geti(w, "inc_enabled", 1) == 1
            and turn >= inc_min_turn
            and len(my_factories) >= inc_min_my_factories
        ):
            enemy_ids = [f.id for f in enemy_factories]
            for f in sorted(my_factories, key=lambda x: (x.production, x.units), reverse=True):
                if f.production >= 3:
                    continue
                if f.units < 10:
                    continue
                # Never INC when we're already under immediate threat.
                if incoming_enemy.get(f.id, 0) > 0:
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
                reserve = max(0, reserve)
                already_spent = spent.get(f.id, 0)
                spare = max(0, (f.units - already_spent) - reserve)

                score = (
                    getf(w, "inc_bias")
                    + getf(w, "inc_prod") * f.production
                    + getf(w, "inc_dist_to_enemy") * dte
                    + getf(w, "inc_spare_units") * spare
                )
                if score > 0.0 and (f.units - already_spent) >= (10 + reserve + min_inc_spare):
                    actions.append(f"INC {f.id}")
                    spent[f.id] = already_spent + 10

        # MOVE
        for src in sorted(my_factories, key=lambda f: f.units, reverse=True):
            reserve = int(
                getf(w, "reserve_base", 8.0)
                + getf(w, "reserve_prod", 3.0) * src.production
                + incoming_enemy.get(src.id, 0)
            )
            reserve = max(0, reserve)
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
                required = defenders + 1
                incoming_to_dst = incoming_me_all.get(dst_id, 0)
                if incoming_to_dst >= required:
                    continue
                need = required - incoming_to_dst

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
                if dst.owner_rel == 0 and len(my_factories) < neutral_focus_until:
                    score += neutral_focus_bonus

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

            if send <= 0:
                continue
            # Avoid dribbling tiny attacks that rarely matter.
            # Keep 1-unit sends only when the computed need is 1 (cheap neutral pickup).
            if need > 1 and send < min_move_units:
                continue

            if send > 0:
                actions.append(f"MOVE {src.id} {dst_id} {send}")

        out = (";".join(actions) if actions else "WAIT")
        if DEBUG:
            out = append_msg_with_cap(out, build_turn_msg(len(actions)), cap=OUTPUT_CAP)
        print(out, flush=True)


if __name__ == "__main__":
    main()

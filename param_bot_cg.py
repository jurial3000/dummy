from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


DEBUG = False
OUTPUT_CAP = 512


W: Dict[str, float] = {
  "bomb_bias": 1.7565875902554482,
  "bomb_dist": -0.9965963596669426,
  "bomb_early_turn": 25.0,
  "bomb_enabled": 1.0,
  "bomb_min_my_factories": 2.0,
  "bomb_prod": 8.965668105244593,
  "bomb_units": -3.6747248723926798,
  "expand_enabled": 1.0,
  "expand_max_splits_per_factory": 3.0,
  "expand_min_neutral_prod": 1.0,
  "expand_only_until_turn": 6.0,
    "inc_bias": -5.0,
  "inc_block_if_expandable_neutral": 1.0,
  "inc_catchup_deficit": 2.0,
  "inc_catchup_enabled": 1.0,
  "inc_catchup_min_dte": 4.0,
  "inc_catchup_start_turn": 15.0,
  "inc_dist_to_enemy": 5.427187576169825,
  "inc_enabled": 1.0,
    "inc_missing": 16.823893507823907,
  "inc_min_my_factories": 2.0,
  "inc_min_turn": 2.0,
  "inc_prod": -16.823893507823907,
  "inc_spare_units": 0.10288834849382589,
  "incoming_horizon": 3.0,
  "min_inc_spare": 2.0,
  "min_move_units": 2.0,
  "move_bias": 4.057084335152141,
  "move_dist": -8.560025550425657,
  "move_dst_units": -1.4607281826596985,
  "move_enemy_bonus": 9.986111745238157,
    "move_enemy_partial_min_ratio": 0.5,
  "move_incoming_horizon": 5.0,
  "move_need": 0.0,
  "move_neutral_bonus": -1.4996531231038355,
  "move_prod": 14.253833475323539,
  "move_src_units": -4.391321661315999,
  "neutral_focus_bonus": 0.34198790084642927,
  "neutral_focus_until_my_factories": 4.0,
  "reinforce_enabled": 1.0,
  "reinforce_min_send": 1.0,
    "support_enabled": 1.0,
    "support_min_send": 2.0,
    "support_send_ratio": 0.55,
  "reserve_base": 0.0,
  "reserve_floor_base": 0.0,
  "reserve_floor_prod": 0.0,
  "reserve_prod": 0.0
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


@dataclass
class Bomb:
    owner_rel: int  # 1 = me, -1 = enemy
    src: int
    dst: int  # -1 if unknown
    eta: int  # -1 if unknown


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


def calc_reserve(w: Dict[str, float], production: int, incoming_enemy_units: int) -> int:
    # Reserve is critical for not bleeding factories to small counter-attacks.
    # Some trained weight sets push reserve_* close to 0; using int() would truncate
    # and effectively remove reserves entirely. Use ceil + a small production-based
    # floor so the bot stays stable even with aggressive weights.
    reserve_f = (
        getf(w, "reserve_base", 8.0)
        + getf(w, "reserve_prod", 3.0) * production
        + incoming_enemy_units
    )
    reserve = int(reserve_f + 0.999)
    reserve = max(0, reserve)

    floor_f = getf(w, "reserve_floor_base", 0.0) + getf(w, "reserve_floor_prod", 0.0) * production
    floor = max(0, int(floor_f + 0.999))
    reserve = max(floor, reserve)
    return reserve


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
        bombs: List[Bomb] = []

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
            elif entity_type == "BOMB":
                # Enemy destination may be hidden (dst=-1). In CodinGame, remaining turns (eta)
                # is usually known; in some simulators it can be hidden (-1).
                bombs.append(Bomb(owner_rel=a1, src=a2, dst=a3, eta=a4))
            else:
                # Unknown entity type.
                pass

        my_factories = [f for f in factories if f.owner_rel == 1]
        enemy_factories = [f for f in factories if f.owner_rel == -1]
        neutral_factories = [f for f in factories if f.owner_rel == 0]

        my_total_prod = sum(f.production for f in my_factories)
        enemy_total_prod = sum(f.production for f in enemy_factories)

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

        # ---
        # Enemy bomb inference (Silver+)
        # ---
        enemy_bomb_threat_eta: Dict[int, int] = {}
        if enemy_factories:
            enemy_ids = [f.id for f in enemy_factories]
            dist_to_enemy: List[int] = [999 for _ in range(factory_count)]
            for i in range(factory_count):
                best = 10**9
                for e in enemy_ids:
                    d = dist[i][e]
                    if d < best:
                        best = d
                dist_to_enemy[i] = 999 if best >= 10**9 else best
        else:
            dist_to_enemy = [999 for _ in range(factory_count)]

        for b in bombs:
            if b.owner_rel != -1:
                continue
            if b.src < 0:
                continue
            if b.eta is None or b.eta <= 0:
                continue
            if b.dst is not None and b.dst >= 0:
                if factories[b.dst].owner_rel == 1:
                    enemy_bomb_threat_eta[b.dst] = min(enemy_bomb_threat_eta.get(b.dst, 999), b.eta)
                continue

            candidates = [f for f in my_factories if dist[b.src][f.id] == b.eta]
            if not candidates:
                continue
            best_f = max(candidates, key=lambda f: (f.production, f.units, dist_to_enemy[f.id]))
            enemy_bomb_threat_eta[best_f.id] = min(enemy_bomb_threat_eta.get(best_f.id, 999), b.eta)

        # Evacuate if bomb is about to land (eta<=2).
        for threatened in sorted(my_factories, key=lambda f: (enemy_bomb_threat_eta.get(f.id, 999), -f.production, -f.units)):
            eta = enemy_bomb_threat_eta.get(threatened.id)
            if eta is None or eta > 2:
                continue

            evac_dst: Optional[int] = None
            evac_score = -1
            for nb, _d in neigh[threatened.id]:
                if factories[nb].owner_rel != 1:
                    continue
                s = dist_to_enemy[nb]
                if s > evac_score:
                    evac_score = s
                    evac_dst = nb
            if evac_dst is None:
                continue

            reserve_f = (
                getf(w, "reserve_base", 8.0)
                + getf(w, "reserve_prod", 3.0) * threatened.production
                + incoming_enemy.get(threatened.id, 0)
            )
            reserve = max(1, int(reserve_f + 0.999))
            already_spent = spent.get(threatened.id, 0)
            available = max(0, (threatened.units - already_spent) - reserve)
            if available <= 0:
                continue

            actions.append(f"MOVE {threatened.id} {evac_dst} {available}")
            spent[threatened.id] = already_spent + available

        min_move_units = max(1, geti(w, "min_move_units", 2))
        move_enemy_partial_min_ratio = max(0.0, min(1.0, getf(w, "move_enemy_partial_min_ratio", 0.6)))
        min_inc_spare = max(0, geti(w, "min_inc_spare", 2))
        support_enabled = geti(w, "support_enabled", 1) == 1
        support_send_ratio = max(0.0, min(1.0, getf(w, "support_send_ratio", 0.55)))
        support_min_send = max(1, geti(w, "support_min_send", min_move_units))
        reinforce_enabled = geti(w, "reinforce_enabled", 1) == 1
        reinforce_min_send = max(1, geti(w, "reinforce_min_send", 1))
        inc_min_turn = max(1, geti(w, "inc_min_turn", 2))
        inc_min_my_factories = max(1, geti(w, "inc_min_my_factories", 2))
        inc_catchup_enabled = geti(w, "inc_catchup_enabled", 1) == 1
        inc_catchup_start_turn = max(0, geti(w, "inc_catchup_start_turn", 15))
        inc_catchup_deficit = max(1, geti(w, "inc_catchup_deficit", 2))
        inc_catchup_min_dte = max(0, geti(w, "inc_catchup_min_dte", 4))
        bomb_min_my_factories = max(1, geti(w, "bomb_min_my_factories", 2))
        neutral_focus_until = max(1, geti(w, "neutral_focus_until_my_factories", 4))
        neutral_focus_bonus = getf(w, "neutral_focus_bonus", 0.0)
        expand_enabled = geti(w, "expand_enabled", 1) == 1
        expand_only_until_turn = max(0, geti(w, "expand_only_until_turn", 6))
        expand_max_splits = max(1, geti(w, "expand_max_splits_per_factory", 3))
        expand_min_neutral_prod = max(0, geti(w, "expand_min_neutral_prod", 1))
        inc_block_if_expandable_neutral = geti(w, "inc_block_if_expandable_neutral", 1) == 1
        expand_min_dist_to_enemy = max(0, geti(w, "expand_min_dist_to_enemy", 5))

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

                    reserve = calc_reserve(w, src.production, incoming_enemy.get(src.id, 0))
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

        # EXPAND neutrals early (allow a few splits per factory)
        if expand_enabled and expand_only_until_turn > 0 and turn <= expand_only_until_turn:
            for src in sorted(my_factories, key=lambda f: f.units, reverse=True):
                if enemy_factories:
                    dte_src = min(dist[src.id][ef.id] for ef in enemy_factories)
                    if dte_src < expand_min_dist_to_enemy:
                        continue
                if incoming_enemy.get(src.id, 0) > 0:
                    continue
                reserve = calc_reserve(w, src.production, incoming_enemy.get(src.id, 0))
                already_spent = spent.get(src.id, 0)
                available = max(0, (src.units - already_spent) - reserve)
                if available <= 0:
                    continue

                splits = 0
                while splits < expand_max_splits:
                    best_n: Optional[Tuple[float, int, int]] = None  # score, dst_id, need
                    for dst_id, d in neigh[src.id]:
                        dst = factories[dst_id]
                        if dst.owner_rel != 0:
                            continue
                        if dst.production < expand_min_neutral_prod:
                            continue

                        required = dst.units + 1
                        incoming_to_dst = incoming_me_all.get(dst_id, 0)
                        if incoming_to_dst >= required:
                            continue
                        need = required - incoming_to_dst
                        if need <= 0 or need > available:
                            continue

                        score = (
                            getf(w, "move_bias")
                            + getf(w, "move_prod") * dst.production
                            + getf(w, "move_neutral_bonus")
                            + getf(w, "move_dist") * d
                            + getf(w, "move_need") * need
                            + getf(w, "move_dst_units") * dst.units
                            + getf(w, "move_src_units") * src.units
                        )
                        if len(my_factories) < neutral_focus_until:
                            score += neutral_focus_bonus
                        cand = (score, dst_id, need)
                        if best_n is None or cand[0] > best_n[0]:
                            best_n = cand

                    if best_n is None:
                        break

                    _, dst_id, need = best_n
                    send = need
                    if send <= 0 or send > available:
                        break

                    actions.append(f"MOVE {src.id} {dst_id} {send}")
                    already_spent = spent.get(src.id, 0)
                    spent[src.id] = already_spent + send
                    incoming_me_all[dst_id] = incoming_me_all.get(dst_id, 0) + send
                    available -= send
                    splits += 1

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
                # Also avoid INC if an enemy bomb is about to land here.
                if enemy_bomb_threat_eta.get(f.id, 999) <= 2:
                    continue

                dte = 999
                if enemy_ids:
                    dte = min(dist[f.id][e] for e in enemy_ids)
                    if dte >= 10**9:
                        dte = 999

                reserve = calc_reserve(w, f.production, incoming_enemy.get(f.id, 0))
                already_spent = spent.get(f.id, 0)
                spare = max(0, (f.units - already_spent) - reserve)

                prod_deficit = enemy_total_prod - my_total_prod
                if (
                    inc_catchup_enabled
                    and turn >= inc_catchup_start_turn
                    and prod_deficit >= inc_catchup_deficit
                    and dte >= inc_catchup_min_dte
                    and (f.units - already_spent) >= (10 + reserve + min_inc_spare)
                ):
                    actions.append(f"INC {f.id}")
                    spent[f.id] = already_spent + 10
                    continue

                if inc_block_if_expandable_neutral and expand_enabled and expand_only_until_turn > 0 and turn <= expand_only_until_turn:
                    budget_if_no_inc = max(0, (f.units - already_spent) - reserve)
                    budget_if_skip_inc = budget_if_no_inc + 10
                    block_inc = False
                    for dst_id, d in neigh[f.id]:
                        dst = factories[dst_id]
                        if dst.owner_rel != 0:
                            continue
                        if dst.production < expand_min_neutral_prod:
                            continue
                        required = dst.units + 1
                        incoming_to_dst = incoming_me_all.get(dst_id, 0)
                        need = required - incoming_to_dst
                        if need <= 0:
                            continue
                        if need <= budget_if_skip_inc and need > budget_if_no_inc:
                            block_inc = True
                            break
                    if block_inc:
                        continue

                # Prefer INC on higher-production factories (e.g. 2->3 is usually best),
                # not on 0-prod factories. Use missing production (3 - prod).
                missing_prod = 3 - f.production
                inc_missing_w = getf(w, "inc_missing", -getf(w, "inc_prod", 0.0))
                score = (
                    getf(w, "inc_bias")
                    + inc_missing_w * missing_prod
                    + getf(w, "inc_dist_to_enemy") * dte
                    + getf(w, "inc_spare_units") * spare
                )
                if score > 0.0 and (f.units - already_spent) >= (10 + reserve + min_inc_spare):
                    actions.append(f"INC {f.id}")
                    spent[f.id] = already_spent + 10

        # MOVE
        for src in sorted(my_factories, key=lambda f: f.units, reverse=True):
            reserve = calc_reserve(w, src.production, incoming_enemy.get(src.id, 0))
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
                # No direct neighbor target (enemy/neutral). Optional support move to push units
                # toward the front using neighbor-only transfers.
                if support_enabled and enemy_factories and dist_to_enemy[src.id] < 999:
                    best_nb: Optional[int] = None
                    best_dte = dist_to_enemy[src.id]
                    for nb, _d in neigh[src.id]:
                        if factories[nb].owner_rel != 1:
                            continue
                        nb_dte = dist_to_enemy[nb]
                        if nb_dte < best_dte:
                            best_dte = nb_dte
                            best_nb = nb
                    if best_nb is not None:
                        send = int(available * support_send_ratio + 0.999)
                        send = max(support_min_send, send)
                        send = min(available, send)
                        if send > 0:
                            actions.append(f"MOVE {src.id} {best_nb} {send}")
                continue

            _, dst_id, need = best
            dst = factories[dst_id]

            if dst.owner_rel == 0:
                if available < need:
                    # Can't afford the neutral capture yet; push units forward instead of stalling.
                    if support_enabled and enemy_factories and dist_to_enemy[src.id] < 999:
                        best_nb: Optional[int] = None
                        best_dte = dist_to_enemy[src.id]
                        for nb, _d in neigh[src.id]:
                            if factories[nb].owner_rel != 1:
                                continue
                            nb_dte = dist_to_enemy[nb]
                            if nb_dte < best_dte:
                                best_dte = nb_dte
                                best_nb = nb
                        if best_nb is not None:
                            send = int(available * support_send_ratio + 0.999)
                            send = max(support_min_send, send)
                            send = min(available, send)
                            if send > 0:
                                actions.append(f"MOVE {src.id} {best_nb} {send}")
                    continue
                send = need
            else:
                if available >= need:
                    send = need
                else:
                    min_send = int(need * move_enemy_partial_min_ratio + 0.999)
                    min_send = max(min_move_units, min_send)
                    if available < min_send:
                        # Can't meet min-commit for an enemy attack; push units toward the front.
                        if support_enabled and enemy_factories and dist_to_enemy[src.id] < 999:
                            best_nb: Optional[int] = None
                            best_dte = dist_to_enemy[src.id]
                            for nb, _d in neigh[src.id]:
                                if factories[nb].owner_rel != 1:
                                    continue
                                nb_dte = dist_to_enemy[nb]
                                if nb_dte < best_dte:
                                    best_dte = nb_dte
                                    best_nb = nb
                            if best_nb is not None:
                                send = int(available * support_send_ratio + 0.999)
                                send = max(support_min_send, send)
                                send = min(available, send)
                                if send > 0:
                                    actions.append(f"MOVE {src.id} {best_nb} {send}")
                        continue
                    send = available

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
            extra = ""
            if enemy_bomb_threat_eta:
                near = sorted((eta, fid) for fid, eta in enemy_bomb_threat_eta.items() if eta <= 3)
                if near:
                    extra = " bomb@" + ",".join(f"{fid}:{eta}" for eta, fid in near[:3])
            out = append_msg_with_cap(
                out,
                build_turn_msg(len(actions)) + f" mp={my_total_prod} ep={enemy_total_prod}" + extra,
                cap=OUTPUT_CAP,
            )
        print(out, flush=True)


if __name__ == "__main__":
    main()

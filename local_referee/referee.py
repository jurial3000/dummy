from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Constants taken from CodinGame's Referee.java (LEAGUE_LEVEL=3 / higher leagues)
MIN_FACTORY_COUNT = 7
MAX_FACTORY_COUNT = 15
MIN_PRODUCTION_RATE = 0
MAX_PRODUCTION_RATE = 3
MIN_TOTAL_PRODUCTION_RATE = 4
PLAYER_INIT_UNITS_MIN = 15
PLAYER_INIT_UNITS_MAX = 30
WIDTH = 16000
HEIGHT = 6500
EXTRA_SPACE_BETWEEN_FACTORIES = 300
COST_INCREASE_PRODUCTION = 10
DAMAGE_DURATION = 5
MAX_ROUNDS = 200
BOMBS_PER_PLAYER = 2


PlayerIdx = int  # 0 or 1


@dataclass
class PlayerState:
    id: PlayerIdx
    score: int = 0
    remaining_bombs: int = BOMBS_PER_PLAYER
    dead: bool = False


@dataclass
class Factory:
    id: int
    x: int
    y: int
    owner: Optional[PlayerIdx]  # None => neutral
    unit_count: int
    production_rate: int
    disabled: int = 0

    def radius(self, factory_count: int) -> int:
        return 600 if factory_count > 10 else 700

    def current_production(self) -> int:
        return self.production_rate if self.disabled == 0 and self.owner is not None else 0

    def to_player_line(self, player_idx: PlayerIdx) -> str:
        ownership = 0
        if self.owner is not None:
            ownership = 1 if self.owner == player_idx else -1
        # FACTORY: arg1 owner, arg2 units, arg3 production, arg4 disabled, arg5 unused
        return f"{self.id} FACTORY {ownership} {self.unit_count} {self.production_rate} {self.disabled} 0"


@dataclass
class Troop:
    id: int
    owner: PlayerIdx
    source: int
    destination: int
    unit_count: int
    remaining_turns: int

    def to_player_line(self, player_idx: PlayerIdx) -> str:
        ownership = 1 if self.owner == player_idx else -1
        # TROOP: arg1 owner, arg2 src, arg3 dst, arg4 units, arg5 remaining
        return (
            f"{self.id} TROOP {ownership} {self.source} {self.destination} {self.unit_count} {self.remaining_turns}"
        )


@dataclass
class Bomb:
    id: int
    owner: PlayerIdx
    source: int
    destination: int
    remaining_turns: int

    def to_player_line(self, player_idx: PlayerIdx) -> str:
        if self.owner == player_idx:
            # BOMB (own): arg1=1, arg2=src, arg3=dst, arg4=remainingTurns, arg5=0
            return f"{self.id} BOMB 1 {self.source} {self.destination} {self.remaining_turns} 0"
        # BOMB (enemy): arg1=-1, arg2=src, arg3=-1, arg4=-1, arg5=0
        return f"{self.id} BOMB -1 {self.source} -1 -1 0"


@dataclass
class MoveAction:
    src: int
    dst: int
    units: int


@dataclass
class BombAction:
    src: int
    dst: int


@dataclass
class IncAction:
    src: int


@dataclass
class ParsedTurn:
    moves: List[MoveAction] = field(default_factory=list)
    bombs: List[BombAction] = field(default_factory=list)
    incs: List[IncAction] = field(default_factory=list)


class Game:
    def __init__(
        self,
        *,
        seed: int,
        factory_count: Optional[int] = None,
        initial_unit_count: Optional[int] = None,
    ) -> None:
        self.random = random.Random(seed)
        self.seed = seed

        self.players: List[PlayerState] = [PlayerState(0), PlayerState(1)]
        self.turn = 0

        self.factories: List[Factory] = []
        self.dist: List[List[int]] = []
        self.troops: List[Troop] = []
        self.bombs: List[Bomb] = []

        self._next_entity_id = 0

        self._generate_factories(factory_count=factory_count, initial_unit_count=initial_unit_count)

    @property
    def factory_count(self) -> int:
        return len(self.factories)

    def _new_entity_id(self) -> int:
        i = self._next_entity_id
        self._next_entity_id += 1
        return i

    def _generate_factories(self, *, factory_count: Optional[int], initial_unit_count: Optional[int]) -> None:
        # Decide factory count
        if factory_count is None:
            count = MIN_FACTORY_COUNT + self.random.randint(0, MAX_FACTORY_COUNT - MIN_FACTORY_COUNT)
        else:
            if not (MIN_FACTORY_COUNT <= factory_count <= MAX_FACTORY_COUNT):
                raise ValueError(f"factory_count must be in [{MIN_FACTORY_COUNT}, {MAX_FACTORY_COUNT}]")
            count = factory_count
        if count % 2 == 0:
            count += 1

        factory_radius = 600 if count > 10 else 700
        min_space = 2 * (factory_radius + EXTRA_SPACE_BETWEEN_FACTORIES)

        self.factories = []

        # IDs match Referee.java: factories are entities created first.
        for _ in range(count):
            _ = self._new_entity_id()

        # Center neutral factory: id 0
        self.factories.append(
            Factory(
                id=0,
                x=WIDTH // 2,
                y=HEIGHT // 2,
                owner=None,
                unit_count=0,
                production_rate=0,
            )
        )

        i = 1
        while i < count - 1:
            x = self.random.randrange(WIDTH // 2 - 2 * factory_radius) + factory_radius + EXTRA_SPACE_BETWEEN_FACTORIES
            y = self.random.randrange(HEIGHT - 2 * factory_radius) + factory_radius + EXTRA_SPACE_BETWEEN_FACTORIES

            valid = True
            for existing in self.factories:
                if math.dist((existing.x, existing.y), (x, y)) < min_space:
                    valid = False
                    break
            if not valid:
                continue

            production = MIN_PRODUCTION_RATE + self.random.randint(0, MAX_PRODUCTION_RATE - MIN_PRODUCTION_RATE)

            if i == 1:
                if initial_unit_count is not None:
                    if not (PLAYER_INIT_UNITS_MIN <= initial_unit_count <= PLAYER_INIT_UNITS_MAX):
                        raise ValueError(
                            f"initial_unit_count must be in [{PLAYER_INIT_UNITS_MIN}, {PLAYER_INIT_UNITS_MAX}]"
                        )
                    units = initial_unit_count
                else:
                    units = PLAYER_INIT_UNITS_MIN + self.random.randint(0, PLAYER_INIT_UNITS_MAX - PLAYER_INIT_UNITS_MIN)

                self.factories.append(
                    Factory(id=i, x=x, y=y, owner=0, unit_count=units, production_rate=production)
                )
                self.factories.append(
                    Factory(
                        id=i + 1,
                        x=WIDTH - x,
                        y=HEIGHT - y,
                        owner=1,
                        unit_count=units,
                        production_rate=production,
                    )
                )
                i += 2
            else:
                units = self.random.randint(0, 5 * production)
                self.factories.append(
                    Factory(id=i, x=x, y=y, owner=None, unit_count=units, production_rate=production)
                )
                self.factories.append(
                    Factory(
                        id=i + 1,
                        x=WIDTH - x,
                        y=HEIGHT - y,
                        owner=None,
                        unit_count=units,
                        production_rate=production,
                    )
                )
                i += 2

        # Compute distances (complete graph)
        self.dist = [[0 for _ in range(count)] for _ in range(count)]
        for a in self.factories:
            for b in self.factories:
                if a.id == b.id:
                    continue
                d = math.dist((a.x, a.y), (b.x, b.y))
                travel = int(round((d - 2 * factory_radius) / 800.0))
                self.dist[a.id][b.id] = travel

        # Ensure total production >= MIN_TOTAL_PRODUCTION_RATE (skip factory 0)
        total_prod = sum(f.production_rate for f in self.factories)
        for j in range(1, len(self.factories)):
            if total_prod >= MIN_TOTAL_PRODUCTION_RATE:
                break
            if self.factories[j].production_rate < MAX_PRODUCTION_RATE:
                self.factories[j].production_rate += 1
                total_prod += 1

    def get_init_input_lines(self) -> List[str]:
        links: List[str] = []
        n = self.factory_count
        for i in range(n):
            for j in range(i + 1, n):
                links.append(f"{i} {j} {self.dist[i][j]}")
        return [str(n), str(len(links)), *links]

    def get_turn_input_lines(self, player_idx: PlayerIdx) -> List[str]:
        entities: List[str] = []
        for f in self.factories:
            entities.append(f.to_player_line(player_idx))
        for t in self.troops:
            entities.append(t.to_player_line(player_idx))
        for b in self.bombs:
            entities.append(b.to_player_line(player_idx))
        return [str(len(entities)), *entities]

    def _kill_player(self, player_idx: PlayerIdx) -> None:
        p = self.players[player_idx]
        if p.dead:
            return
        p.dead = True
        p.score = 0

        for f in self.factories:
            if f.owner == player_idx:
                f.owner = None

        # Remove troops owned by that player (Referee.java does this)
        self.troops = [t for t in self.troops if t.owner != player_idx]
        # Bombs remain (Referee.java's setDead does not remove bombs)

    def parse_player_output(self, player_idx: PlayerIdx, line: str) -> ParsedTurn:
        # Mirrors Referee.java behavior: invalid output kills the player.
        out = ParsedTurn()
        line = (line or "").strip()
        if not line:
            return out

        # Simple splitter; good enough for local testing.
        actions = [a.strip() for a in line.split(";") if a.strip()]

        for action in actions:
            upper = action.upper()
            if upper == "WAIT":
                continue
            if upper.startswith("MSG"):
                continue

            parts = action.split()
            if not parts:
                continue

            kind = parts[0].upper()
            try:
                if kind == "MOVE" and len(parts) == 4:
                    src = int(parts[1])
                    dst = int(parts[2])
                    units = int(parts[3])
                    self._validate_src_dst(player_idx, src, dst, move=True)
                    out.moves.append(MoveAction(src, dst, units))
                elif kind == "BOMB" and len(parts) == 3:
                    src = int(parts[1])
                    dst = int(parts[2])
                    self._validate_src_dst(player_idx, src, dst, move=False)
                    out.bombs.append(BombAction(src, dst))
                elif kind == "INC" and len(parts) == 2:
                    src = int(parts[1])
                    self._validate_inc(player_idx, src)
                    out.incs.append(IncAction(src))
                else:
                    raise ValueError("invalid action")
            except Exception:
                self._kill_player(player_idx)
                return ParsedTurn()

        return out

    def _validate_src_dst(self, player_idx: PlayerIdx, src: int, dst: int, *, move: bool) -> None:
        n = self.factory_count
        if not (0 <= src < n and 0 <= dst < n):
            raise ValueError("out of range")
        if src == dst:
            raise ValueError("same src/dst")
        if self.factories[src].owner != player_idx:
            raise ValueError("src not owned")

    def _validate_inc(self, player_idx: PlayerIdx, src: int) -> None:
        n = self.factory_count
        if not (0 <= src < n):
            raise ValueError("out of range")
        if self.factories[src].owner != player_idx:
            raise ValueError("src not owned")

    def step(self, p0: ParsedTurn, p1: ParsedTurn) -> Tuple[bool, str]:
        """Advance one round. Returns (game_over, reason)."""
        self.turn += 1

        # --- Move troops and bombs ---
        for t in self.troops:
            t.remaining_turns -= 1
        for b in self.bombs:
            b.remaining_turns -= 1

        # --- Decrease disabled countdown ---
        for f in self.factories:
            if f.disabled > 0:
                f.disabled -= 1

        # --- Execute orders ---
        new_troops: List[Troop] = []
        new_bombs: List[Bomb] = []

        # Send bombs (player order: 0 then 1)
        for player_idx, parsed in ((0, p0), (1, p1)):
            if self.players[player_idx].dead:
                continue
            for ba in parsed.bombs:
                if self.players[player_idx].remaining_bombs <= 0:
                    continue
                # Forbid duplicate route bombs in the same turn
                if any(nb.source == ba.src and nb.destination == ba.dst for nb in new_bombs):
                    continue
                travel = self.dist[ba.src][ba.dst]
                bomb = Bomb(
                    id=self._new_entity_id(),
                    owner=player_idx,
                    source=ba.src,
                    destination=ba.dst,
                    remaining_turns=travel,
                )
                new_bombs.append(bomb)
                self.bombs.append(bomb)
                self.players[player_idx].remaining_bombs -= 1

        # Send troops
        for player_idx, parsed in ((0, p0), (1, p1)):
            if self.players[player_idx].dead:
                continue
            for ma in parsed.moves:
                src_f = self.factories[ma.src]
                units_to_move = min(src_f.unit_count, ma.units)
                if units_to_move <= 0:
                    continue
                # Forbid sending troops on the same route as a bomb launched this turn
                if any(nb.source == ma.src and nb.destination == ma.dst for nb in new_bombs):
                    continue
                src_f.unit_count -= units_to_move
                travel = self.dist[ma.src][ma.dst]
                # Merge troops with same route created this turn
                merged = None
                for nt in new_troops:
                    if nt.owner == player_idx and nt.source == ma.src and nt.destination == ma.dst and nt.remaining_turns == travel:
                        merged = nt
                        break
                if merged is not None:
                    merged.unit_count += units_to_move
                else:
                    troop = Troop(
                        id=self._new_entity_id(),
                        owner=player_idx,
                        source=ma.src,
                        destination=ma.dst,
                        unit_count=units_to_move,
                        remaining_turns=travel,
                    )
                    self.troops.append(troop)
                    new_troops.append(troop)

        # Increase
        for player_idx, parsed in ((0, p0), (1, p1)):
            if self.players[player_idx].dead:
                continue
            for ia in parsed.incs:
                f = self.factories[ia.src]
                if f.unit_count >= COST_INCREASE_PRODUCTION and f.production_rate < MAX_PRODUCTION_RATE:
                    f.production_rate += 1
                    f.unit_count -= COST_INCREASE_PRODUCTION

        # --- Create new units ---
        for f in self.factories:
            f.unit_count += f.current_production()

        # --- Solve battles ---
        units_ready: Dict[int, List[int]] = {f.id: [0, 0] for f in self.factories}
        remaining_troops: List[Troop] = []
        for t in self.troops:
            if t.remaining_turns <= 0:
                units_ready[t.destination][t.owner] += t.unit_count
            else:
                remaining_troops.append(t)
        self.troops = remaining_troops

        for f in self.factories:
            r0, r1 = units_ready[f.id]
            common = min(r0, r1)
            r0 -= common
            r1 -= common

            for player_idx, attackers in ((0, r0), (1, r1)):
                if attackers <= 0:
                    continue
                if f.owner == player_idx:
                    f.unit_count += attackers
                else:
                    if attackers > f.unit_count:
                        f.owner = player_idx
                        f.unit_count = attackers - f.unit_count
                    else:
                        f.unit_count -= attackers

        # --- Solve bombs ---
        remaining_bombs: List[Bomb] = []
        for b in self.bombs:
            if b.remaining_turns <= 0:
                dest = self.factories[b.destination]
                damage = min(dest.unit_count, max(10, dest.unit_count // 2))
                dest.unit_count -= damage
                dest.disabled = DAMAGE_DURATION
            else:
                remaining_bombs.append(b)
        self.bombs = remaining_bombs

        # --- Update score ---
        for p in self.players:
            p.score = 0
        for f in self.factories:
            if f.owner is not None:
                self.players[f.owner].score += f.unit_count
        for t in self.troops:
            self.players[t.owner].score += t.unit_count

        # --- Check end conditions ---
        game_over = False
        for p in self.players:
            if p.score == 0:
                production = 0
                for f in self.factories:
                    if f.owner == p.id:
                        production += f.production_rate
                if production == 0:
                    game_over = True
                else:
                    game_over = False
                    break

        if game_over:
            return True, "endReached"
        return False, ""

    def winner(self) -> Optional[PlayerIdx]:
        s0 = self.players[0].score
        s1 = self.players[1].score
        if s0 == s1:
            return None
        return 0 if s0 > s1 else 1

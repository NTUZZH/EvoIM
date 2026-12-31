"""Archive of policy programs: islands, cells, parent selection and migration.

Population
    The archive holds at most ``capacity`` programs (default 60) on ``islands`` islands (default 4) of equal
    size, that is 15 programs per island. Every island starts with all programs of the initial population.

Cells
    A program belongs to one cell of a grid over two descriptors of the tuned rule: the complexity K, with
    the classes K <= 4, 5-7, 8-10, 11-14, 15-19 and K >= 20, and the inspection intensity (inspections per
    component and step), with the classes 0, (0, 0.02], (0.02, 0.06], (0.06, 0.18], (0.18, 0.5] and
    (0.5, 1]. The class limits are fixed, so a cell means the same in every run and every setting. The best
    program of a cell is its elite. "Best" always means the highest score; ties go to the lower complexity
    and then to the earlier program.

Insertion
    1. An invalid program is not inserted.
    2. Two programs have the same structure when their syntax trees are equal after the values of the
       constants are removed. Two programs behave alike when their mean cost and their inspection intensity
       on the common score episodes are equal, for example when they differ only in a priority that has no
       effect. An island holds one program per structure and one per behavior, the better one.
    3. The program enters its cell. When the island then exceeds its size, one program is removed: first
       from the programs that are not the elite of their cell, taking the fullest cell and in it the lowest
       score; when all programs are elites, the elite with the lowest score. The best program of an island
       is therefore never removed, and a rare combination of complexity and inspection intensity is kept
       longer than a further variant in a crowded cell.

Parent selection
    A call goes to the island that has received the fewest calls so far, so all islands get equal shares.
    With probability ``exploit`` (default 0.7) the parent is drawn from all programs of the island with a
    probability proportional to (1 - q)^r, where r is the rank by score (0 for the best) and q = 0.25.
    Otherwise a cell is drawn among the occupied cells with a probability proportional to 1 / (1 + v), where
    v is the number of parents already drawn from this cell, and its elite becomes the parent. The first rule
    exploits good programs, the second one keeps every occupied cell in use.
    With probability ``second_parent`` (default 0.5) a second rule is shown. It comes from another island,
    drawn uniformly, by the same rank rule, and has a structure that differs from the first parent. With a
    single island it comes from another cell of this island.

Migration
    After every ``migration_interval`` processed calls (default 40, on average 10 per island) the best
    program of island i is copied to island i + 1 (ring). All copies are taken before the first one is
    inserted, and a copy follows the insertion rules above.

The state is a function of the ordered list of processed records and of the parents that were drawn, so an
interrupted run is restored by replaying its log.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from bisect import bisect_left
from dataclasses import asdict, dataclass, field

import numpy as np

COMPLEXITY_LIMITS = (4, 7, 10, 14, 19)                 # upper limits of the classes, the last class is open
INTENSITY_LIMITS = (0.0, 0.02, 0.06, 0.18, 0.5)
RANK_DECAY = 0.25


@dataclass
class ArchiveConfig:
    capacity: int = 60
    islands: int = 4
    exploit: float = 0.7
    second_parent: float = 0.5
    migration_interval: int = 40

    def __post_init__(self):
        if self.islands < 1 or self.capacity < self.islands:
            raise ValueError("the archive needs at least one program per island")
        for name in ("exploit", "second_parent"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} is a probability")


@dataclass
class Program:
    """One evaluated program with the values that the search needs."""
    id: str
    text: str
    constants: dict
    score: float
    cost: float
    cost_se: float
    complexity: int
    intensity: float
    structure: str = ""
    feedback: str = ""
    cost_parts: dict = field(default_factory=dict)
    order: int = 0

    @property
    def cell(self) -> tuple[int, int]:
        return (bisect_left(COMPLEXITY_LIMITS, self.complexity),
                bisect_left(INTENSITY_LIMITS, self.intensity))

    @property
    def rank_key(self) -> tuple:
        return (-round(self.score, 12), self.complexity, self.order)

    def behaves_like(self, other: "Program") -> bool:
        return (math.isclose(self.cost, other.cost, rel_tol=1e-12)
                and math.isclose(self.intensity, other.intensity, rel_tol=1e-12))


class _DropValues(ast.NodeTransformer):
    """Replaces the value of every entry of PARAMS and removes docstrings."""

    def __init__(self, keep_values: bool):
        self.keep_values = keep_values

    def visit_Assign(self, node):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if names == ["PARAMS"] and isinstance(node.value, ast.Dict) and not self.keep_values:
            for entry in node.value.values:
                if isinstance(entry, (ast.Tuple, ast.List)) and entry.elts:
                    entry.elts[0] = ast.Constant(value=0)
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            node.body = node.body[1:] or [ast.Pass()]
        return node


def structure_key(text: str, keep_values: bool = False) -> str:
    """Identifier of the rule structure: comments, layout, docstrings and constant values do not matter.

    With ``keep_values`` the values of the constants are part of the key; this is used when no tuner runs.
    A text that is not valid Python has a key of its own text.
    """
    try:
        dump = ast.dump(_DropValues(keep_values).visit(ast.parse(text)))
    except (SyntaxError, ValueError, RecursionError):
        dump = "text:" + text
    return hashlib.sha256(dump.encode()).hexdigest()[:16]


class Archive:
    def __init__(self, config: ArchiveConfig | None = None):
        self.config = config or ArchiveConfig()
        self.size = self.config.capacity // self.config.islands
        self.islands: list[dict[str, Program]] = [{} for _ in range(self.config.islands)]
        self.draws: dict[tuple[int, tuple[int, int]], int] = {}      # (island, cell) -> parents drawn
        self.processed = 0                                          # calls processed, for migration
        self.migrations = 0

    # ---------------------------------------------------------------- content
    def members(self, island: int) -> list[Program]:
        """Programs of one island, best first."""
        return sorted(self.islands[island].values(), key=lambda p: p.rank_key)

    def programs(self) -> list[Program]:
        """All distinct programs of the archive, best first."""
        found = {p.id: p for island in self.islands for p in island.values()}
        return sorted(found.values(), key=lambda p: p.rank_key)

    def cells(self, island: int) -> dict[tuple[int, int], list[Program]]:
        out: dict[tuple[int, int], list[Program]] = {}
        for p in self.members(island):
            out.setdefault(p.cell, []).append(p)
        return out

    def best(self) -> Program | None:
        programs = self.programs()
        return programs[0] if programs else None

    def __len__(self) -> int:
        return sum(len(island) for island in self.islands)

    # ---------------------------------------------------------------- insertion
    def insert(self, program: Program, island: int) -> str:
        """Returns "inserted", "replaced", "duplicate" or "rejected"."""
        members = self.islands[island]
        equal = [p for p in members.values() if p.structure == program.structure or p.behaves_like(program)]
        if any(p.rank_key <= program.rank_key for p in equal):
            return "duplicate"
        for p in equal:
            del members[p.id]
        outcome = "replaced" if equal else "inserted"
        members[program.id] = program
        if len(members) > self.size:
            victim = self._victim(island)
            del members[victim.id]
            if victim.id == program.id:
                return "rejected"
        return outcome

    def _victim(self, island: int) -> Program:
        cells = self.cells(island).values()
        crowded = [group for group in cells if len(group) > 1]
        if crowded:
            fullest = max(len(group) for group in crowded)
            return max((group[-1] for group in crowded if len(group) == fullest), key=lambda p: p.rank_key)
        return max((group[0] for group in cells), key=lambda p: p.rank_key)

    def close_call(self) -> bool:
        """Counts one processed call and migrates when the interval is reached."""
        self.processed += 1
        n = self.config.islands
        if n == 1 or self.config.migration_interval < 1 or self.processed % self.config.migration_interval:
            return False
        migrants = [next(iter(self.members(i)), None) for i in range(n)]
        for i, program in enumerate(migrants):
            if program is not None:
                self.insert(program, (i + 1) % n)
        self.migrations += 1
        return True

    # ---------------------------------------------------------------- selection
    @staticmethod
    def _by_rank(programs: list[Program], rng: np.random.Generator) -> Program:
        weight = (1.0 - RANK_DECAY) ** np.arange(len(programs))
        return programs[int(rng.choice(len(programs), p=weight / weight.sum()))]

    def select(self, island: int, rng: np.random.Generator) -> list[Program]:
        """Draws the first parent and, when the configuration allows it, a second rule."""
        members = self.members(island)
        if not members:
            raise ValueError(f"island {island} is empty")
        if rng.random() < self.config.exploit:
            first = self._by_rank(members, rng)
        else:
            cells = self.cells(island)
            keys = sorted(cells)
            weight = np.array([1.0 / (1 + self.draws.get((island, key), 0)) for key in keys])
            first = cells[keys[int(rng.choice(len(keys), p=weight / weight.sum()))]][0]
        parents = [first]
        if rng.random() < self.config.second_parent:
            if self.config.islands > 1:
                step = 1 + int(rng.integers(self.config.islands - 1))
                pool = self.members((island + step) % self.config.islands)
            else:
                pool = [p for p in members if p.cell != first.cell]
            pool = [p for p in pool if p.structure != first.structure]
            if pool:
                parents.append(self._by_rank(pool, rng))
        self.count_draw(island, first.cell)
        return parents

    def count_draw(self, island: int, cell: tuple[int, int]) -> None:
        key = (island, tuple(cell))
        self.draws[key] = self.draws.get(key, 0) + 1

    # ---------------------------------------------------------------- state
    def state(self) -> dict:
        return {
            "config": asdict(self.config),
            "processed": self.processed,
            "migrations": self.migrations,
            "islands": [[{"id": p.id, "score": p.score, "cost": p.cost, "complexity": p.complexity,
                          "intensity": p.intensity, "cell": list(p.cell)} for p in self.members(i)]
                        for i in range(self.config.islands)],
            "draws": [[island, *cell, count] for (island, cell), count in sorted(self.draws.items())],
        }

    def digest(self) -> str:
        """Hash of the state; two runs with the same digest hold the same programs in the same places.

        The numbers of drawn parents are left out, because they include the calls that are still in flight.
        """
        content = self.state()
        del content["draws"]
        content["constants"] = {p.id: p.constants for p in self.programs()}
        content["structures"] = {p.id: p.structure for p in self.programs()}
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


# -------------------------------------------------------------------- end of a run
def cost_complexity_front(programs: list[Program]) -> list[Program]:
    """Programs that no other program beats in cost and complexity, by increasing complexity."""
    front: list[Program] = []
    for p in sorted(programs, key=lambda p: (p.complexity, p.cost, p.order)):
        if not front or p.cost < front[-1].cost:
            front.append(p)
    return front


def reported_rule(programs: list[Program], tolerance: float = 0.01) -> Program | None:
    """The rule with the lowest complexity among those within ``tolerance`` of the lowest cost."""
    if not programs:
        return None
    limit = min(p.cost for p in programs) * (1.0 + tolerance)
    return min((p for p in programs if p.cost <= limit), key=lambda p: (p.complexity, p.cost, p.order))

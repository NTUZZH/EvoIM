"""Rules of the archive: cells, insertion, removal, parent selection, migration, front."""
from collections import Counter

import numpy as np

from evoim.archive import (Archive, ArchiveConfig, Program, cost_complexity_front, reported_rule,
                           structure_key)


def program(i, score, complexity=5, intensity=0.1, structure=None):
    return Program(id=f"p{i}", text="", constants={}, score=score, cost=100 / score + i * 1e-6, cost_se=0.1,
                   complexity=complexity, intensity=intensity, structure=structure or f"s{i}", order=i)


def test_cells_follow_the_documented_classes():
    cells = [program(0, 1, k, 0.0).cell[0] for k in (0, 4, 5, 7, 8, 10, 11, 14, 15, 19, 20, 40)]
    assert cells == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    cells = [program(0, 1, 1, x).cell[1] for x in (0, 1e-9, 0.02, 0.021, 0.06, 0.18, 0.19, 0.5, 0.51, 1.0)]
    assert cells == [0, 1, 1, 2, 2, 3, 4, 4, 5, 5]


def test_structure_key_ignores_values_comments_and_layout():
    a = 'PARAMS = {"x": (1, 0, 2, "int")}\ndef policy(assets, system, t, memory, c):\n    return assets["pf"] > c["x"], t\n'
    b = '# note\nPARAMS = {\n  "x": (2, 0, 2, "int"),\n}\ndef policy(assets, system, t, memory, c):\n    # why\n' \
        '    return (assets["pf"] > c["x"], t)\n'
    assert structure_key(a) == structure_key(b)
    assert structure_key(a, keep_values=True) != structure_key(b, keep_values=True)
    assert structure_key(a) != structure_key(a.replace(">", "<"))
    assert structure_key(a) != structure_key(a.replace("0, 2", "0, 3"))        # other bounds, other search space
    assert structure_key("no python (") != structure_key("no python [")


def test_insertion_keeps_one_program_per_structure_and_behavior():
    a = Archive(ArchiveConfig(capacity=10, islands=1))
    assert a.insert(program(1, 1.0, structure="x"), 0) == "inserted"
    assert a.insert(program(2, 0.9, structure="x"), 0) == "duplicate"
    assert a.insert(program(3, 1.1, structure="x"), 0) == "replaced"
    assert [p.id for p in a.members(0)] == ["p3"]
    twin = program(4, 1.1, complexity=4)
    twin.cost = a.members(0)[0].cost                    # same behavior, simpler rule
    assert a.insert(twin, 0) == "replaced"
    assert [p.id for p in a.members(0)] == ["p4"]


def test_removal_takes_crowded_cells_first_and_never_the_best():
    a = Archive(ArchiveConfig(capacity=4, islands=1))
    a.insert(program(1, 0.2, 2, 0.0), 0)                # poor, alone in its cell
    for i, score in ((2, 1.0), (3, 0.9), (4, 0.8)):
        a.insert(program(i, score), 0)
    assert a.insert(program(5, 0.85), 0) == "inserted"
    assert [p.id for p in a.members(0)] == ["p2", "p3", "p5", "p1"]
    assert a.insert(program(6, 0.1), 0) == "rejected"
    # only elites: the one with the lowest score leaves
    b = Archive(ArchiveConfig(capacity=3, islands=1))
    for i, (score, k) in enumerate(((1.0, 2), (0.5, 6), (0.7, 9), (0.6, 12))):
        b.insert(program(i, score, k), 0)
    assert [p.id for p in b.members(0)] == ["p0", "p2", "p3"]
    rng = np.random.default_rng(0)
    c = Archive(ArchiveConfig(capacity=60, islands=4))
    best = -1.0
    for i in range(600):
        p = program(i, float(rng.random()), int(rng.integers(0, 25)), float(rng.random()))
        c.insert(p, 0)
        best = max(best, p.score)
        assert c.members(0)[0].score == best and len(c.members(0)) <= 15
    assert len(c.members(0)) == 15 and len(c.cells(0)) == 15    # full of elites in the end


def test_parent_selection():
    a = Archive(ArchiveConfig(capacity=80, islands=4, exploit=1.0, second_parent=1.0))
    for island in range(4):
        for i in range(5):
            a.insert(program(10 * island + i, 1.0 - 0.1 * i, complexity=2 + 5 * i), island)
    rng = np.random.default_rng(1)
    pairs = [a.select(0, rng) for _ in range(4000)]
    share = Counter(p[0].id for p in pairs)
    weight = 0.75 ** np.arange(5)
    expected = weight / weight.sum()
    observed = np.array([share[f"p{i}"] for i in range(5)]) / 4000
    assert np.abs(observed - expected).max() < 4 * np.sqrt(0.25 / 4000)
    others = Counter(int(p[1].id[1:]) // 10 for p in pairs)
    assert set(others) == {1, 2, 3} and min(others.values()) > 1200
    # exploration visits all cells evenly
    a = Archive(ArchiveConfig(capacity=20, islands=1, exploit=0.0, second_parent=0.0))
    for i in range(5):
        a.insert(program(i, 1.0 - 0.1 * i, complexity=2 + 4 * i), 0)
    count = Counter(a.select(0, rng)[0].id for _ in range(500))
    assert len(count) == 5 and max(count.values()) - min(count.values()) < 50


def test_second_parent_has_another_structure_and_works_on_one_island():
    a = Archive(ArchiveConfig(capacity=20, islands=2, second_parent=1.0))
    p = program(1, 1.0)
    a.insert(p, 0)
    a.insert(p, 1)
    assert len(a.select(0, np.random.default_rng(0))) == 1
    b = Archive(ArchiveConfig(capacity=20, islands=1, second_parent=1.0))
    for i in range(4):
        b.insert(program(i, 1.0 - 0.1 * i, complexity=3 + 6 * (i // 2)), 0)
    for s in range(50):
        first, second = b.select(0, np.random.default_rng(s))
        assert first.cell != second.cell


def test_migration_ring():
    a = Archive(ArchiveConfig(capacity=20, islands=4, migration_interval=3))
    for i in range(4):
        a.insert(program(i, 1.0 - 0.1 * i), i)
    assert [a.close_call() for _ in range(3)] == [False, False, True]
    assert [[p.id for p in a.members(i)] for i in range(4)] == [["p0", "p3"], ["p0", "p1"], ["p1", "p2"], ["p2", "p3"]]
    one = Archive(ArchiveConfig(capacity=20, islands=1, migration_interval=1))
    assert not one.close_call()


def test_front_and_reported_rule():
    programs = [program(0, 1.00, 10), program(1, 0.995, 6), program(2, 0.9, 3), program(3, 0.8, 4), program(4, 0.5, 0)]
    assert [p.id for p in cost_complexity_front(programs)] == ["p4", "p2", "p1", "p0"]
    assert reported_rule(programs).id == "p1"           # within 1% of the lowest cost and simpler
    assert reported_rule([]) is None and cost_complexity_front([]) == []

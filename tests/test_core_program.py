"""Loading, static checks, complexity and rendering of policy programs."""
import numpy as np
import pytest

from evoim.helpers import HelperError, system_max, system_mean, system_sum, top
from evoim.program import MAX_LINES, Param, ProgramError, load_program
from tests.toy_env import HEURISTIC, THRESHOLD

HEAD = 'PARAMS = {"x": (0.1, 0.01, 1.0, "log")}\ndef policy(assets, system, t, memory, c):\n    pf = assets["pf"]\n'
TAIL = '\n    return np.where(pf > c["x"], INSPECT, NO_ACTION), pf\n'


def body(line):
    return HEAD + "    " + line + TAIL


def error(text):
    with pytest.raises(ProgramError) as info:
        load_program(text)
    return info.value


# ------------------------------------------------------------------------------------ hostile and invalid text
ESCAPES = [
    'y = pf.__class__', 'y = pf.__class__.__base__.__subclasses__()', 'y = ().__class__',
    'y = policy.__globals__', 'y = np.where.__globals__', 'y = np.__dict__', 'y = np.lib',
    'y = np.lib.npyio.DataSource()', 'y = np.load("a.npy")', 'y = np.fromfile("a")', 'y = np.save("a", pf)',
    'y = np.memmap("a")', 'y = np.genfromtxt("a")', 'y = np.ctypeslib', 'y = np.f2py', 'y = np.testing',
    'y = np.random.rand()', 'y = np.frompyfunc', 'y = np.vectorize', 'y = np.apply_along_axis',
    'pf.tofile("a")', 'pf.dump("a")', 'y = pf.base', 'y = pf.ctypes', 'pf.setflags(write=True)',
    'pf.flags.writeable = True', 'y = pf.data', 'y = pf.view()', 'y = pf.dtype',
    'y = getattr(pf, "base")', 'y = globals()', 'y = locals()', 'y = vars()', 'y = dir()',
    'y = eval("1")', 'exec("1")', 'y = compile("1", "a", "eval")', 'y = open("a")', 'y = __import__("os")',
    'y = __builtins__', 'y = type(pf)', 'y = object', 'y = print', 'y = input()', 'y = breakpoint()',
    'y = "{0.__class__}".format(pf)', 'y = f"{pf.__class__}"', 'y = "%s" % pf', 'y = "a" * 2',
    'y = str(pf)', 'y = pf.astype("O")', 'y = np.zeros(pf.shape, dtype="O")', 'y = np.array(pf, dtype=object)',
    'import os', 'from os import path', 'y = lambda: 1', 'y = [i for i in pf]', 'y = (i for i in pf)',
    'for i in pf: pass', 'while True: pass', 'def f(): pass', 'class A: pass', 'try: pass\n    except: pass',
    'with pf: pass', 'raise pf', 'assert pf', 'del pf', 'global pf', 'y = yield', 'y = (z := 1)', 'y = {1: 2}',
    'y = {1}', 'y = pf @ pf', 'y = 1 << t', 'y = b"a"', 'y = 1j', 'np = 1', 'np.where = 1', 'top = 1',
    'assets["pf"] = 1', 'system["n"] = 1', 'c["x"] = 1', 'y = np.where(*pf)', 'y = np.where(**memory)',
    'y = memory.pop("a")', 'y = memory.update', 'y = c.values()', 'y = np', 'y = __name__', '_y = 1',
    'y = np.sum', 'policy(assets, system, t, memory, c)', 'y = (np.sum)(pf)', 'y = memory[pf]',
    'y = assets.get(pf)', 'y = pf.T',
]
HARMLESS = {'y = np', 'y = np.sum'}               # names without a call give no access to anything


@pytest.mark.parametrize("line", [x for x in ESCAPES if x not in HARMLESS])
def test_escape_is_rejected(line):
    assert error(body(line)).kind in ("interface", "limit", "syntax")


def test_module_object_is_not_reachable():
    """Inside a program ``np`` holds only the allowed functions."""
    from evoim.program import numpy_namespace
    np_in_rule = numpy_namespace()
    assert not hasattr(np_in_rule, "lib") and not hasattr(np_in_rule, "load")
    assert np_in_rule is not numpy_namespace()                 # a rule cannot change the functions of another one
    assert error(body("y = np\n    z = y.lib")).kind == "interface"
    assert error(body("y = np.sum\n    z = y(pf)")).kind == "interface"


@pytest.mark.parametrize("text, part", [
    ("", "empty"),
    ("def policy(:", "syntax error"),
    ("PARAMS = {}", "policy"),
    (HEAD.split("\n", 1)[1] + TAIL, "PARAMS is missing"),
    (body("y = pf > 0.37"), "0.37"),
    (body("y = pf * 3\n    z = pf + 100.0"), "must be declared in PARAMS and used as c['name'], or removed: 3 (line 4), 100.0 (line 5)"),
    (body("y = steps_left"), "system['steps_left']"),
    (body("y = 2 / 0.5"), "literal numbers"),
    (body('y = c["z"]'), "'z' is not declared"),
    (body("y = x"), "write c['x']"),
    (body("y = c.x"), "write c['x']"),
    (body("y = assets.pf"), "write assets['pf']"),
    (body("y = undefined"), "'undefined' is not available"),
    (body("y = len(pf)"), "system['n']"),
    (body("y = pf.sum()"), "axis=1"),
    (body("y = np.max(pf, axis=0)"), "axis"),
    (body("y = np.repeat(pf, 2)"), "axis=1"),
    (body("if np.any(pf > 0): pf = 2 * pf"), "remove the test"),
    (body("y = np.argsort(pf, axis=0)"), "axis"),
    (body("for i in pf: pass"), "loops are not allowed"),
    (HEAD + "    action = pf", "return action, priority"),
    (HEAD.replace("memory, c", "memory") + TAIL, "policy(assets, system, t, memory, c)"),
    (HEAD.replace('"log"', '"exp"') + TAIL, "scale"),
    (HEAD.replace("0.01", "0.0") + TAIL, "log scale"),
    (HEAD.replace("0.01", "2.0") + TAIL, "lower bound"),
    (HEAD.replace("0.1,", "max(1, 2),") + TAIL, "(value, low, high, scale)"),
    ("x = 1\n" + HEAD + TAIL, "outside the function"),
])
def test_message_names_the_problem(text, part):
    message = error(text).message
    assert part in message and len(message) < 250


def test_limits():
    many = ", ".join(f'"p{i}": (1, 0, 2, "linear")' for i in range(13))
    assert "limit is 12" in error("PARAMS = {" + many + "}\ndef policy(assets, system, t, memory, c):\n"
                                  "    return assets['pf'], assets['pf']").message
    lines = "".join(f"    y{i} = pf\n" for i in range(MAX_LINES - 2))
    assert load_program(HEAD + lines + TAIL).logic_lines == MAX_LINES
    assert "limit is 40" in error(HEAD + lines + "    z = pf\n" + TAIL).message
    # joining statements on one line does not help
    assert error(HEAD + "    " + "; ".join(f"y{i} = pf" for i in range(MAX_LINES)) + TAIL).kind == "limit"
    assert error("#" * 20_000).kind == "limit"
    assert error(HEAD + "    y = " + "(" * 500 + "pf" + ")" * 500 + TAIL).kind == "syntax"
    assert error(HEAD + "    y = " + "-" * 5000 + "pf" + TAIL).kind in ("syntax", "limit")


# ------------------------------------------------------------------------------------ measures
def test_logic_lines_ignore_formatting():
    text = THRESHOLD.replace("    return action, pf", '''
    # a comment

    return (action,
            pf)''')
    assert load_program(text).logic_lines == load_program(THRESHOLD).logic_lines == 5
    text = body('if t > 1:\n        y = pf\n    elif t > 0:\n        y = 2 * pf\n    else:\n        y = pf')
    assert load_program(text).logic_lines == 2 + 6


def test_complexity():
    p = load_program(THRESHOLD)
    assert (len(p.params), p.branches, p.sorts, p.complexity) == (3, 4, 0, 7)      # two masks, two np.where
    p = load_program(HEURISTIC)
    assert (len(p.params), p.branches, p.sorts, p.complexity) == (2, 3, 1, 6)      # t-mask, two np.where, top
    assert load_program(body("y = np.argsort(pf)")).sorts == 1
    assert load_program(body("y = 1 if t > 1 else 0")).branches == 2
    assert load_program(body("y = np.select([pf > 0, pf > 1], [pf, pf], 0)")).branches == 3
    assert load_program(body("y = (pf > 0) & (pf < 1) & (t > 2)")).branches == 2   # one mask statement


# ------------------------------------------------------------------------------------ constants
def test_replace_and_render_constants():
    p = load_program("import numpy as np\n# reduces inspections\n" + THRESHOLD)
    q = load_program(p.render({"ins": 0.0123456, "rep": 5.0, "stop": 3.4, "unknown": 1}))
    assert q.constants == {"ins": 0.0123, "rep": 1.0, "stop": 3}
    assert q.source == p.source and q.complexity == p.complexity
    assert p.with_constants({"ins": 0.2}).constants["ins"] == 0.2 and p.constants["ins"] == 0.05
    assert load_program(q.text).text == q.text
    assert p.comment == "reduces inspections"
    assert "0.0123" in q.readable() and 'c["' not in q.readable() and "c['" not in q.readable()


def test_unused_constant_is_dropped_and_value_is_moved_into_bounds():
    text = body("y = pf").replace('"log")}', '"log"), "z": (1, 0, 5, "int")}').replace("(0.1,", "(7.0,")
    p = load_program(text)
    assert list(p.params) == ["x"] and p.constants["x"] == 1.0 and "'z' removed" in p.notes[0]


def test_unit_coordinates():
    log, linear, integer = Param(1e-3, 1e-6, 1e-1, "log"), Param(1, 0, 4, "linear"), Param(2, 1, 9, "int")
    assert log.to_unit(1e-6) == 0 and log.from_unit(1) == 0.1 and log.from_unit(log.to_unit(4e-4)) == 4e-4
    assert linear.from_unit(0.25) == 1.0
    assert [integer.from_unit(integer.to_unit(v)) for v in range(1, 10)] == list(range(1, 10))
    assert isinstance(integer.from_unit(0.3), int) and integer.from_unit(-3) == 1 and integer.from_unit(9) == 9


# ------------------------------------------------------------------------------------ helpers
def test_top():
    rng = np.random.default_rng(0)
    for n, m in ((5, 2), (30, 3), (30, 17), (4, 9), (6, 0)):
        score = rng.integers(0, 6, (50, n)).astype(float)              # many ties
        mask = rng.random((50, n)) < 0.7
        expected = np.zeros((50, n), dtype=bool)
        for e in range(50):
            inside = [i for i in np.argsort(-score[e], kind="stable") if mask[e, i]]
            expected[e, inside[:m]] = True
        assert np.array_equal(top(score, m, mask), expected)
        assert np.array_equal(top(score, np.full((50, 1), m + 0.3), mask), expected)
    assert top(np.array([[1.0, 1.0, 1.0]]), 1).tolist() == [[True, False, False]]
    for bad in (lambda: top(np.array([[np.nan, 1.0]]), 1), lambda: top(score, np.nan), lambda: top(score, mask),
                lambda: top(score, 1, score), lambda: top(score[0], 1), lambda: system_sum(score[0])):
        with pytest.raises(HelperError):
            bad()


def test_system_aggregates():
    x = np.arange(6.0).reshape(2, 3)
    assert system_sum(x).tolist() == [[3], [12]] and system_max(x).tolist() == [[2], [5]]
    assert system_mean(x).tolist() == [[1], [4]] and system_sum(x > 2).tolist() == [[0], [3]]

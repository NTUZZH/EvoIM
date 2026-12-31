"""Policy programs: loading, static checks, complexity and rendering.

A program is untrusted text that defines ``PARAMS`` and ``policy(assets, system, t, memory, c)``
(fields: ``evoim/envs/base.py``). ``load_program`` parses the text and accepts only the constructs of a fixed
list; it never executes anything. ``Program.build`` compiles the checked tree in a name space that holds
nothing but the allowed functions. ``evoim/sandbox.py`` adds a separate process with a time limit and a
memory limit.

Messages of ``ProgramError`` are returned to the author of the rule, so each one names the line, the
violated limit and the repair.
"""

from __future__ import annotations

import ast
import io
import math
import tokenize
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from evoim.helpers import ACTION_CODES, HELPERS

MAX_CONSTANTS = 12
MAX_LINES = 40
LINE_WIDTH = 100            # a longer statement counts as several lines of logic
MAX_TEXT = 12_000           # characters
SCALES = ("log", "linear", "int")
ARGUMENTS = ("assets", "system", "t", "memory", "c")
SOURCE_NAME = "<rule>"
MAX_NUMBER = 1e12          # largest absolute value of a number in the text
SIGNIFICANT_DIGITS = 3      # tuned constants are rounded, so that the printed rule is the evaluated rule


class ProgramError(ValueError):
    """A program breaks a rule of the interface. ``kind`` is a short category for the run record.

    Kinds: ``syntax``, ``limit``, ``interface``, ``runtime``, ``output``, ``time``, ``memory``.
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message

    def __reduce__(self):
        return ProgramError, (self.kind, self.message)


# ------------------------------------------------------------------------------------------ constants
@dataclass(frozen=True)
class Param:
    """One named constant: value, bounds and the scale on which it is tuned."""

    value: float
    low: float
    high: float
    scale: str

    def clean(self, value) -> float | int:
        """Round to the printed precision and keep the value inside the bounds."""
        if self.scale == "int":
            return int(min(max(round(float(value)), self.low), self.high))
        value = float(f"{float(value):.{SIGNIFICANT_DIGITS}g}")
        return float(min(max(value, self.low), self.high))

    def to_unit(self, value) -> float:
        """Position of a value inside the bounds, 0 at the lower and 1 at the upper bound."""
        value = min(max(float(value), self.low), self.high)
        if self.scale == "log":
            return math.log(value / self.low) / math.log(self.high / self.low)
        return (value - self.low) / (self.high - self.low)

    def from_unit(self, u) -> float | int:
        """Inverse of ``to_unit``, rounded by ``clean``."""
        u = min(max(float(u), 0.0), 1.0)
        if self.scale == "log":
            return self.clean(self.low * (self.high / self.low) ** u)
        return self.clean(self.low + (self.high - self.low) * u)


def _show(value) -> str:
    return str(value) if isinstance(value, int) else repr(float(value))


# ------------------------------------------------------------------------------------------ allowed names
def _stable_argsort(a, axis=-1, kind=None):
    return np.argsort(a, axis=axis, kind="stable")


NUMPY_FUNCTIONS = {name: getattr(np, name) for name in """
    where select clip minimum maximum abs absolute sign sqrt square power exp expm1 log log10 log1p tanh
    floor ceil rint round mod floor_divide
    zeros ones full zeros_like ones_like full_like broadcast_to arange array asarray stack concatenate
    logical_and logical_or logical_not logical_xor isfinite isnan nan_to_num
    sum mean max min amax amin any all count_nonzero argmax argmin prod median std var
    sort cumsum cumprod take_along_axis repeat
""".split()}
NUMPY_FUNCTIONS["argsort"] = _stable_argsort
NUMPY_VALUES = {"inf": np.inf, "newaxis": None, "bool_": np.bool_,
                "int32": np.int32, "int64": np.int64, "float64": np.float64}



def numpy_namespace() -> SimpleNamespace:
    """The object that a rule sees as ``np``: the allowed functions and nothing else, new for every rule."""
    return SimpleNamespace(**NUMPY_FUNCTIONS, **NUMPY_VALUES)


def _numpy_import(name, *args, **kwargs):
    """Import function in the name space of a rule. A rule cannot name it, because the syntax-tree check refuses it.

    Compiled parts of numpy, for example ``x.clip`` and many error messages, load a helper module of numpy at the
    first use and look for the import function in the name space of the caller.
    """
    if name.split(".")[0] != "numpy":
        raise ImportError(f"{name} is not available")
    return __import__(name, *args, **kwargs)


BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "int": int, "float": float, "bool": bool}

# Methods and attributes of arrays and dictionaries.
ARRAY_METHODS = {"copy", "astype", "sum", "mean", "max", "min", "any", "all", "argmax", "argmin", "prod",
                 "clip", "round", "cumsum", "cumprod", "shape", "get", "setdefault"}
REDUCTIONS = {"sum", "mean", "max", "min", "amax", "amin", "any", "all", "count_nonzero", "argmax", "argmin",
              "prod", "median", "std", "var", "cumsum", "cumprod", "repeat"}
SORTS = {"argsort", "sort", "argmax", "argmin", "median"}
KEYWORDS = {"axis", "keepdims", "dtype", "mask", "m", "score", "default", "nan", "posinf", "neginf", "kind",
            "a_min", "a_max", "min", "max", "copy", "condlist", "choicelist", "fill_value", "shape", "where",
            "initial", "decimals", "ndmin", "repeats"}
FREE_NUMBERS = (0, 1, 2, 0.5)

_NODES = (
    ast.Assign, ast.AugAssign, ast.If, ast.Return, ast.Expr, ast.Pass,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.keyword, ast.Subscript,
    ast.Slice, ast.Tuple, ast.List, ast.Name, ast.Constant, ast.Attribute, ast.Load, ast.Store,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor,
    ast.UAdd, ast.USub, ast.Not, ast.Invert, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)
_NODE_HINTS = {
    "For": "loops are not allowed; arrays have shape (episodes, components), write array expressions",
    "While": "loops are not allowed; arrays have shape (episodes, components), write array expressions",
    "ListComp": "comprehensions are not allowed; write array expressions",
    "SetComp": "comprehensions are not allowed; write array expressions",
    "DictComp": "comprehensions are not allowed; write array expressions",
    "GeneratorExp": "comprehensions are not allowed; write array expressions",
    "Import": "imports are not allowed; np and the helpers are already defined",
    "ImportFrom": "imports are not allowed; np and the helpers are already defined",
    "FunctionDef": "nested functions are not allowed; write the logic inside policy",
    "Lambda": "lambda is not allowed; write the expression directly",
    "Try": "try is not allowed; use memory.get('key', default) for a missing entry",
    "JoinedStr": "formatted text is not allowed",
    "Dict": "dictionaries are not allowed; use memory['key'] = value",
    "MatMult": "matrix products are not allowed",
    "Starred": "argument unpacking is not allowed",
    "NamedExpr": "':=' is not allowed; write the assignment on its own line",
    "AnnAssign": "type annotations are not allowed; write name = value",
}
# Names of features of the interface, used only to give a better hint.
ASSET_NAMES = {"pf", "pf_next", "p_detect", "cond_mean", "last_outcome", "steps_since_inspection",
               "steps_since_repair", "importance", "level", "cost_inspect", "cost_repair", "cost_replace",
               "cost_major_repair", "obs", "length", "traffic", "capacity", "rating", "age"}
SYSTEM_NAMES = {"n", "k", "pf_sys", "horizon", "steps_left", "discount", "campaign_cost", "budget_remaining",
                "steps_until_renewal", "common_factor"}
_INPUTS = {"assets", "system", "memory", "c"}
_RESERVED = {"np", "PARAMS", "policy", *ARGUMENTS, *ACTION_CODES, *HELPERS, *BUILTINS}


def _fail(node, message, kind="interface"):
    line = getattr(node, "lineno", None)
    raise ProgramError(kind, f"line {line}: {message}" if line else message)


def _number(node):
    """Value of a numeric literal, with an optional minus sign, or None."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return sign * node.value
    return None


def index_numbers(node) -> set[int]:
    """Identifiers of the integer literals written directly as an index or a slice bound; these are free."""
    found = set()
    for part in (node.elts if isinstance(node, ast.Tuple) else [node]):
        for bound in ((part.lower, part.upper, part.step) if isinstance(part, ast.Slice) else (part,)):
            if bound is not None and isinstance(_number(bound), int):
                found.add(id(bound.operand if isinstance(bound, ast.UnaryOp) else bound))
    return found


# ------------------------------------------------------------------------------------------ static check
class _Checker(ast.NodeVisitor):
    """Walks the body of ``policy`` and rejects everything outside the allowed constructs."""

    def __init__(self, constants, assigned, sequences=frozenset()):
        self.constants = constants
        self.assigned = assigned
        self.sequences = sequences               # variables that hold a shape or a list, not an array
        self.used_constants: set[str] = set()
        self.asset_fields: set[str] = set()
        self.system_fields: set[str] = set()
        self.uses_memory = False
        self.free: set[int] = set()              # nodes that hold an allowed literal
        self.numbers: list[tuple] = []           # undeclared numbers: (line, value)

    def visit(self, node):
        if not isinstance(node, _NODES):
            name = type(node).__name__
            _fail(node, _NODE_HINTS.get(name, f"{name} is not allowed in a rule"))
        return super().visit(node)

    def visit_Name(self, node):
        name = node.id
        if isinstance(node.ctx, ast.Store):
            if name in _RESERVED or name.startswith("_"):
                _fail(node, f"'{name}' is a reserved name; choose another variable name")
            return
        if name == "memory":
            self.uses_memory = True
        if name in self.assigned or name in ARGUMENTS or name in ACTION_CODES or name == "np" \
                or name in HELPERS or name in BUILTINS:
            return
        if name in self.constants:
            _fail(node, f"write c['{name}'] to use the constant '{name}'")
        if name in ASSET_NAMES or name in SYSTEM_NAMES:
            owner = "assets" if name in ASSET_NAMES else "system"
            _fail(node, f"the name '{name}' is not defined; read it with {owner}['{name}']")
        hint = {"len": "; use system['n'] for the number of components",
                "sum": "; use system_sum(x)", "math": "; use np",
                "PARAMS": "; use c['name'] for a constant"}.get(name, "")
        _fail(node, f"the name '{name}' is not available{hint}")

    def visit_Attribute(self, node):
        name = node.attr
        if not isinstance(node.ctx, ast.Load):
            _fail(node, "attributes cannot be assigned")
        if isinstance(node.value, ast.Name) and node.value.id == "np":
            if name not in NUMPY_FUNCTIONS and name not in NUMPY_VALUES:
                hint = "; use the action codes and boolean arrays" if name in ("argwhere", "nonzero") else ""
                _fail(node, f"np.{name} is not available{hint}")
            return
        if name not in ARRAY_METHODS:
            owner = node.value.id if isinstance(node.value, ast.Name) else None
            if owner in _INPUTS:
                _fail(node, f"write {owner}['{name}'] to read an entry of {owner}")
            hint = {"argsort": "; use np.argsort or top", "sort": "; use np.sort",
                    "T": "; the first axis holds independent episodes",
                    "reshape": "; use slices such as x[:, ::2] and np.repeat(x, 2, axis=1)"}.get(name, "")
            _fail(node, f"the attribute '.{name}' is not available{hint}")
        self.visit(node.value)

    def visit_Constant(self, node):
        value = node.value
        if value is None or value is True or value is False or value is Ellipsis or id(node) in self.free:
            return
        if isinstance(value, str):
            _fail(node, "text is allowed only as a key of assets, system, memory and c")
        if type(value) not in (int, float):
            _fail(node, f"the literal {value!r} is not allowed")
        if value not in FREE_NUMBERS:
            self.numbers.append((node.lineno, value))

    def check_numbers(self):
        """One message for all undeclared numbers, so that one repair is enough."""
        if self.numbers:
            shown = ", ".join(f"{value!r} (line {line})" for line, value in self.numbers[:8])
            more = f" and {len(self.numbers) - 8} more" if len(self.numbers) > 8 else ""
            raise ProgramError("limit", f"numbers must be declared in PARAMS and used as c['name'], or removed: "
                                        f"{shown}{more} (free numbers: 0, 1, 2, 0.5)")

    def visit_BinOp(self, node):
        if not any(isinstance(sub, ast.Name) for sub in ast.walk(node)):
            _fail(node, "arithmetic on literal numbers is not allowed; declare the value in PARAMS", "limit")
        self.generic_visit(node)

    def visit_Subscript(self, node):
        owner = node.value.id if isinstance(node.value, ast.Name) else None
        if isinstance(node.ctx, ast.Store) and owner in ("assets", "system", "c"):
            _fail(node, f"{owner} cannot be changed; only memory keeps values between steps")
        if owner in _INPUTS:
            self._key(owner, node.slice, node)
        else:
            self._first_axis(node)
            self.free |= index_numbers(node.slice)
        self.generic_visit(node)

    def _first_axis(self, node):
        """Refuse x[0], x[-1] and x[::-1]: the rows are independent episodes. Shapes and lists have no such axis."""
        first = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) and node.slice.elts else node.slice
        fixed = isinstance(_number(first), int) or \
            isinstance(first, ast.Slice) and any((first.lower, first.upper, first.step))
        value = node.value
        sequence = isinstance(value, (ast.List, ast.Tuple)) or _call_name(value) in ("where", "get", "setdefault") \
            or isinstance(value, ast.Attribute) and value.attr == "shape" \
            or isinstance(value, ast.Name) and value.id in self.sequences \
            or isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == "memory"
        if fixed and not sequence:
            _fail(node, "the first axis holds independent episodes and cannot be indexed with a number; write "
                        "x[:, 0] for the first component")

    def _key(self, owner, node, parent):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            _fail(parent, f"{owner} is a dictionary; write {owner}['name'] with the name as plain text")
        self.free.add(id(node))
        self._record(owner, node.value, parent)

    def _record(self, owner, key, node):
        if owner == "assets":
            self.asset_fields.add(key)
        elif owner == "system":
            self.system_fields.add(key)
        elif owner == "c":
            if key not in self.constants:
                _fail(node, f"the constant '{key}' is not declared in PARAMS")
            self.used_constants.add(key)

    def visit_Compare(self, node):
        if isinstance(node.ops[0], (ast.In, ast.NotIn)):
            owner = node.comparators[0]
            if len(node.ops) != 1 or not isinstance(owner, ast.Name) or owner.id not in _INPUTS \
                    or not isinstance(node.left, ast.Constant) or not isinstance(node.left.value, str):
                _fail(node, "'in' is allowed only in the form 'key' in assets, system or memory")
            self.free.add(id(node.left))
            self._record(owner.id, node.left.value, node)
        self.generic_visit(node)

    def visit_Call(self, node):
        func = node.func
        if isinstance(func, ast.Name):
            name, owner = func.id, None
            if name in self.assigned or name in ARGUMENTS or name in ACTION_CODES:
                _fail(node, f"'{name}' is not a function")
        elif isinstance(func, ast.Attribute):
            name = func.attr
            owner = func.value.id if isinstance(func.value, ast.Name) else ""
        else:
            _fail(node, "only np functions, the helpers and array methods can be called")
        for item in node.keywords:
            if item.arg is None:
                _fail(node, "argument unpacking is not allowed")
            if item.arg not in KEYWORDS:
                _fail(node, f"the argument '{item.arg}' is not available")
            if item.arg == "kind" and isinstance(item.value, ast.Constant):
                self.free.add(id(item.value))
            if item.arg == "axis" and _number(item.value) not in (1, -1):
                _fail(node, "the axis must be 1 (components); axis 0 holds independent episodes")
        if name in ("get", "setdefault") and owner is not None:
            if owner == "c":
                _fail(node, "write c['name'] to read a constant")
            if owner not in _INPUTS or not node.args or (name == "setdefault" and owner != "memory"):
                _fail(node, f".{name} is available only for memory and the input dictionaries")
            self._key(owner, node.args[0], node)
        elif name in REDUCTIONS and owner is not None:
            self._axis(node, name, is_method=owner != "np")
        self.generic_visit(node)

    def _axis(self, node, name, is_method):
        """A reduction must run over the components, never over the episodes."""
        axis = next((k.value for k in node.keywords if k.arg == "axis"), None)
        position = 0 if is_method else 2 if name == "repeat" else 1
        if axis is None and len(node.args) > position:
            axis = node.args[position]
        if axis is None or _number(axis) not in (1, -1):
            if name in ("any", "all"):
                _fail(node, f"{name} must run over the components: write np.{name}(x, axis=1, keepdims=True), or "
                            f"remove the test, because array operations also work when nothing is selected")
            if name == "repeat":
                _fail(node, "repeat needs axis=1; axis 0 holds independent episodes")
            _fail(node, f"{name} must run over the components of each system: write axis=1, keepdims=True "
                        f"or use system_sum, system_max, system_mean")


# ------------------------------------------------------------------------------------------ measures
def _statements(body):
    for stmt in body:
        yield stmt
        if isinstance(stmt, ast.If):
            yield from _statements(stmt.body)
            yield from _statements(stmt.orelse)


def count_lines(body) -> int:
    """Lines of logic, independent of the formatting: one per statement, ``if`` and ``else`` header.

    A statement longer than ``LINE_WIDTH`` characters counts as several lines.
    """
    total = 0
    for stmt in body:
        if isinstance(stmt, ast.If):
            total += _width(f"if {ast.unparse(stmt.test)}:") + count_lines(stmt.body)
            is_elif = len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)
            if stmt.orelse:
                total += count_lines(stmt.orelse) + (0 if is_elif else 1)
        else:
            total += _width(ast.unparse(stmt))
    return total


def _width(text):
    return max(1, math.ceil(len(text) / LINE_WIDTH))


def _call_name(node):
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
    return None


def _count_statement(node) -> tuple[int, int]:
    """Branches and sorts of one statement; the body of an ``if`` is counted separately."""
    root = node.test if isinstance(node, ast.If) else node
    branches = 1 if isinstance(node, ast.If) else 0
    sorts = 0
    mask = False

    def walk(sub, inside):
        nonlocal branches, sorts, mask
        name = _call_name(sub)
        if name == "top" or name in SORTS:
            sorts += 1
        if isinstance(sub, ast.Compare) and not inside:
            mask = True
        if name == "where":
            branches += 1
            for i, arg in enumerate(sub.args):
                walk(arg, inside or i == 0)
            for item in sub.keywords:
                walk(item.value, inside)
            return
        if name == "select" and sub.args and isinstance(sub.args[0], (ast.List, ast.Tuple)):
            branches += len(sub.args[0].elts)
            walk(sub.args[0], True)
            for arg in sub.args[1:]:
                walk(arg, inside)
            return
        if isinstance(sub, ast.IfExp):
            branches += 1
            walk(sub.test, True)
            walk(sub.body, inside)
            walk(sub.orelse, inside)
            return
        for child in ast.iter_child_nodes(sub):
            walk(child, inside)

    walk(root, isinstance(node, ast.If))
    return branches + (1 if mask else 0), sorts


# ------------------------------------------------------------------------------------------ the program
@dataclass(frozen=True)
class Program:
    """A checked policy program.

    ``constants_count + branches + sorts`` is the complexity K. ``notes`` lists harmless corrections made
    while loading, for example the removal of a constant that the rule never reads.
    """

    params: dict[str, Param]
    source: str                                  # text of the function ``policy``, comments included
    branches: int
    sorts: int
    logic_lines: int
    asset_fields: frozenset = frozenset()
    system_fields: frozenset = frozenset()
    uses_memory: bool = False
    comment: str = ""
    notes: tuple = ()
    _tree: ast.Module = field(default=None, repr=False, compare=False)

    @property
    def complexity(self) -> int:
        return len(self.params) + self.branches + self.sorts

    @property
    def constants(self) -> dict:
        return {name: p.value for name, p in self.params.items()}

    @property
    def text(self) -> str:
        return self.render()

    def clean_constants(self, values: dict | None = None) -> dict:
        """Declared values, replaced by ``values`` where the names match, rounded and inside the bounds."""
        values = values or {}
        return {name: p.clean(values.get(name, p.value)) for name, p in self.params.items()}

    def with_constants(self, values: dict) -> "Program":
        """Same rule with new values in ``PARAMS``."""
        clean = self.clean_constants(values)
        return replace(self, params={name: replace(p, value=clean[name]) for name, p in self.params.items()})

    def render(self, values: dict | None = None) -> str:
        """Program text with an aligned ``PARAMS`` block; ``values`` replaces the constants."""
        clean = self.clean_constants(values)
        rows = [(f'"{name}":', _show(clean[name]), _show(p.low), _show(p.high), f'"{p.scale}"')
                for name, p in self.params.items()]
        if not rows:
            return "PARAMS = {}\n\n" + self.source + "\n"
        w = [max(len(row[j]) for row in rows) for j in range(5)]
        lines = [f"    {a:<{w[0]}} ({b + ',':<{w[1] + 1}} {lo + ',':<{w[2] + 1}} {hi + ',':<{w[3] + 1}} {s}),"
                 for a, b, lo, hi, s in rows]
        return "PARAMS = {\n    # name: (value, low, high, scale)\n" + "\n".join(lines) + "\n}\n\n" \
            + self.source + "\n"

    def readable(self, values: dict | None = None) -> str:
        """The function with every constant written as a number, for display."""
        clean = self.clean_constants(values)

        class Insert(ast.NodeTransformer):
            def visit_Subscript(self, node):
                self.generic_visit(node)
                if isinstance(node.value, ast.Name) and node.value.id == "c":
                    return ast.copy_location(ast.Constant(clean[node.slice.value]), node)
                return node

        tree = Insert().visit(ast.parse(self.source))
        return ast.unparse(tree) + "\n"

    def build(self, tree: ast.Module | None = None, names: dict | None = None):
        """Compile the checked tree and return the function ``policy``. Executes only its definition.

        ``tree`` replaces the tree by an instrumented copy of it, and ``names`` adds the functions this copy calls.
        """
        space = {"__builtins__": {**BUILTINS, "__import__": _numpy_import}, "np": numpy_namespace(), **ACTION_CODES, **HELPERS,
                 **(names or {})}
        exec(compile(tree or self._tree, SOURCE_NAME, "exec"), space)
        return space["policy"]


def _read_params(node) -> dict[str, Param]:
    if not isinstance(node, ast.Dict):
        _fail(node, "PARAMS must be a dictionary {\"name\": (value, low, high, \"scale\")}")
    params = {}
    for key, item in zip(node.keys, node.values):
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.isidentifier()
                and not key.value.startswith("_")):
            _fail(node, "every name in PARAMS must be a plain name in quotation marks")
        name = key.value
        if name in params:
            _fail(key, f"PARAMS declares '{name}' twice")
        numbers = [_number(e) for e in item.elts[:3]] if isinstance(item, (ast.Tuple, ast.List)) else []
        scale = item.elts[3].value if len(numbers) == 3 and len(item.elts) == 4 \
            and isinstance(item.elts[3], ast.Constant) else None
        if scale is None or None in numbers:
            _fail(key, f"PARAMS['{name}'] must be (value, low, high, scale) with plain numbers")
        if scale not in SCALES:
            _fail(key, f"PARAMS['{name}']: the scale must be \"log\", \"linear\" or \"int\"")
        try:
            value, low, high = (float(x) for x in numbers)
        except OverflowError:
            _fail(key, f"PARAMS['{name}']: a number is too large")
        if not all(math.isfinite(x) and abs(x) <= MAX_NUMBER for x in (value, low, high)):
            _fail(key, f"PARAMS['{name}']: a number is too large")
        if scale == "int":
            low, high = math.ceil(low), math.floor(high)
            value = round(value)
        if low >= high:
            _fail(key, f"PARAMS['{name}']: the lower bound must be below the upper bound")
        if scale == "log" and low <= 0:
            _fail(key, f"PARAMS['{name}']: a log scale needs a lower bound above 0")
        params[name] = Param(min(max(value, low), high), low, high, scale)
    if len(params) > MAX_CONSTANTS:
        _fail(node, f"PARAMS has {len(params)} constants; the limit is {MAX_CONSTANTS}", "limit")
    return params


def _comment_lines(text, before_line):
    """Comments above the function that are not markers of an editable block."""
    out = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.start[0] >= before_line:
                break
            if token.type == tokenize.COMMENT and token.start[1] == 0 and "EVOLVE-BLOCK" not in token.string:
                out.append(token.string.lstrip("# ").rstrip())
    except (tokenize.TokenError, IndentationError):
        pass
    return "\n".join(out)


def _reject_large_numbers(module):
    """A number beyond ``MAX_NUMBER`` has no use in a rule, and an integer with thousands of digits cannot be printed."""
    for node in ast.walk(module):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and not abs(node.value) <= MAX_NUMBER:
            _fail(node, f"a number is too large; the limit is {MAX_NUMBER:g}", "limit")


def load_program(text: str) -> Program:
    """Parse and check a program. Raises ``ProgramError`` with a message for the author of the rule.

    The text is untrusted, so no other exception leaves this function.
    """
    try:
        return _load(text)
    except (ValueError, OverflowError, RecursionError, MemoryError) as err:
        if isinstance(err, ProgramError):
            raise
        raise ProgramError("syntax", f"the program cannot be processed ({type(err).__name__})") from None


def _load(text: str) -> Program:
    if not isinstance(text, str) or not text.strip():
        raise ProgramError("syntax", "the program is empty")
    if len(text) > MAX_TEXT:
        raise ProgramError("limit", f"the program has {len(text)} characters; the limit is {MAX_TEXT}")
    # The parser ends a line at these characters only; ``str.splitlines`` would also split at others.
    text = text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4)
    try:
        module = ast.parse(text)
    except SyntaxError as err:
        line = (err.text or "").strip()
        raise ProgramError("syntax", f"line {err.lineno}: syntax error: {err.msg}"
                                     + (f" in `{line[:80]}`" if line else "")) from None
    except (ValueError, RecursionError, MemoryError):
        raise ProgramError("syntax", "the program cannot be parsed") from None
    _reject_large_numbers(module)

    params_node = function = None
    for stmt in module.body:
        if isinstance(stmt, ast.Import) and [(a.name, a.asname) for a in stmt.names] == [("numpy", "np")]:
            continue                                    # np is already defined; the line has no effect
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "PARAMS":
            if params_node is not None:
                _fail(stmt, "PARAMS is defined twice")
            params_node = stmt.value
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == "policy":
            if function is not None:
                _fail(stmt, "policy is defined twice")
            function = stmt
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            _fail(stmt, _NODE_HINTS["Import"])
        else:
            _fail(stmt, "only PARAMS and the function policy may stand outside the function")
    if params_node is None:
        raise ProgramError("interface", "PARAMS is missing; write PARAMS = {} for a rule without constants")
    if function is None:
        raise ProgramError("interface", "the function policy(assets, system, t, memory, c) is missing")
    params = _read_params(params_node)

    args = function.args
    names = tuple(a.arg for a in args.args)
    if names != ARGUMENTS or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs \
            or args.defaults or function.decorator_list:
        _fail(function, "the function must be policy(assets, system, t, memory, c)")
    for a in args.args:
        a.annotation = None
    function.returns = None
    body = function.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]                                 # docstring
    if not body:
        _fail(function, "the function policy is empty")

    assigned = {n.id for stmt in body for n in ast.walk(stmt)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    sequences = {n.targets[0].id for stmt in body for n in ast.walk(stmt)
                 if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and (isinstance(n.value, (ast.List, ast.Tuple))
                      or isinstance(n.value, ast.Attribute) and n.value.attr == "shape")}
    checker = _Checker(params, assigned, sequences)
    try:
        for stmt in body:
            checker.visit(stmt)
        checker.check_numbers()
        if not any(isinstance(s, ast.Return) and isinstance(s.value, ast.Tuple) and len(s.value.elts) == 2
                   for s in _statements(body)):
            _fail(function, "policy has no line 'return action, priority' (is the program complete?)")
        lines = count_lines(body)
    except RecursionError:
        raise ProgramError("limit", "an expression is nested too deeply") from None
    if lines > MAX_LINES:
        raise ProgramError("limit", f"the rule has {lines} lines of logic; the limit is {MAX_LINES}")

    counts = [_count_statement(s) for s in _statements(body)]
    unused = [name for name in params if name not in checker.used_constants]
    notes = tuple(f"constant '{name}' removed because the rule never reads it" for name in unused)
    source = "\n".join(line.rstrip() for line in text.split("\n")[function.lineno - 1:function.end_lineno])
    return Program(
        params={name: p for name, p in params.items() if name in checker.used_constants},
        source=source,
        branches=sum(b for b, _ in counts),
        sorts=sum(s for _, s in counts),
        logic_lines=lines,
        asset_fields=frozenset(checker.asset_fields),
        system_fields=frozenset(checker.system_fields),
        uses_memory=checker.uses_memory,
        comment=_comment_lines(text, function.lineno),
        notes=notes,
        _tree=ast.Module(body=[function], type_ignores=[]),
    )

"""Removes parts of a rule that hardly change its cost, tunes the rest again, and returns the program.

One step replaces an operation by one of its operands (a & b, a | b, a + b, a * b, a - b, a / b, np.where, np.minimum, np.maximum,
~a, -a), removes an if branch, or replaces a constant by 0 or 1. The step with the largest cut in complexity and lines is taken while the
mean cost on 4,000 episodes of the search stream that the tuner does not use (first 500,000) stays within 0.1% of the original.
"""
import ast
import copy

import numpy as np

from evoim.evaluator import evaluate
from evoim.program import ProgramError, load_program

FIRST, EPISODES, LIMIT, SCREEN = 500_000, 4_000, 1e-3, 200


def clean(tree):
    """Drops assignments to names that are never read, and constants that are never used."""
    f = next(x for x in tree.body if isinstance(x, ast.FunctionDef))
    for x in ast.walk(tree):                                            # docstrings and plain text statements
        if hasattr(x, "body") and isinstance(x.body, list):
            x.body = [b for b in x.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))] or x.body
    while True:
        read = {x.id for x in ast.walk(f) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
        change = False
        for x in ast.walk(f):
            for field in ("body", "orelse"):
                block = getattr(x, field, None)
                if not isinstance(block, list):
                    continue
                keep = [b for b in block if not (isinstance(b, (ast.Assign, ast.AugAssign)) and all(
                    isinstance(n, ast.Name) and n.id not in read or isinstance(n, ast.Tuple) and all(isinstance(e, ast.Name) and e.id not in read for e in n.elts)
                    for n in (b.targets if isinstance(b, ast.Assign) else [b.target])))]
                if len(keep) < len(block):
                    setattr(x, field, keep if keep or field == "orelse" else [ast.Pass()])
                    change = True
        if not change:
            break
    used = {x.slice.value for x in ast.walk(f) if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id == "c" and isinstance(x.slice, ast.Constant)}
    for x in tree.body:
        if isinstance(x, ast.Assign):
            pairs = [(k, v) for k, v in zip(x.value.keys, x.value.values) if k.value in used]
            x.value = ast.Dict([k for k, _ in pairs], [v for _, v in pairs])
    return tree


def options(node):
    if isinstance(node, ast.BinOp):
        return [node.left, node.right]
    if isinstance(node, ast.BoolOp):
        return list(node.values)
    if isinstance(node, ast.UnaryOp):
        return [node.operand]
    if isinstance(node, ast.IfExp):
        return [node.body, node.orelse]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("where", "minimum", "maximum", "clip"):
        return node.args[1:] if node.func.attr == "where" else node.args[:1] if node.func.attr == "clip" else list(node.args)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "c":
        return [ast.Constant(0), ast.Constant(1)]
    return []


def candidates(tree):
    count = sum(1 for _ in ast.walk(tree))
    for i in range(count):
        node = list(ast.walk(tree))[i]
        n = len(options(node)) + (2 if isinstance(node, ast.If) else 0)
        for j in range(n):
            new = copy.deepcopy(tree)
            target = list(ast.walk(new))[i]
            if isinstance(target, ast.If):
                replacement = target.body if j == 0 else target.orelse
                for x in ast.walk(new):
                    for field in ("body", "orelse"):
                        block = getattr(x, field, None)
                        if isinstance(block, list) and any(b is target for b in block):
                            k = next(k for k, b in enumerate(block) if b is target)
                            block[k:k + 1] = replacement
            else:
                replacement = options(target)[j]

                class Swap(ast.NodeTransformer):
                    def visit(self, x):
                        return replacement if x is target else super().generic_visit(x)
                new = Swap().visit(new)
            yield new


def size(p):
    return p.complexity + p.logic_lines + len(p.constants)


def prune(text, env, report=print):
    cost = lambda p: evaluate(p, None, env, EPISODES, "search", FIRST).mean
    text = load_program(text).render()
    now, seen = load_program(text), set()
    limit = cost(now) * (1 + LIMIT)
    screen = evaluate(now, None, env, SCREEN, "search", FIRST).mean
    while True:
        tree = clean(ast.parse(now.render()))
        found = []
        for new in candidates(tree):
            try:
                t = ast.unparse(ast.fix_missing_locations(clean(new)))
                if t in seen:
                    continue
                p = load_program(t)
                if size(p) >= size(now) and len(t) >= len(ast.unparse(tree)):
                    continue
                if evaluate(p, None, env, SCREEN, "search", FIRST).mean > screen * 1.015:      # quick refusal
                    seen.add(t)
                    continue
                c = cost(p)
            except (ProgramError, ValueError, SyntaxError, IndexError):
                seen.add(t)
                continue
            if np.isfinite(c) and c <= limit:
                found.append((size(p), len(t), c, t))
            else:
                seen.add(t)
        if not found:
            return now.render()
        best = min(found)
        now = load_program(best[3])
        report(f"  size {best[0]} K {now.complexity} lines {now.logic_lines} constants {len(now.constants)} cost {best[2]:.3f}", flush=True)

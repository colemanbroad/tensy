"""Symbolic ranges of integer expressions. They catch a gather that always misses."""

from fractions import Fraction

from . import ast as A

# A bound is linear in the lengths: {"i": 1, "": -1} is |i| - 1.
ONE = {"": 1}

def add(a, b, scale=1):
    return {k: a.get(k, 0) + scale * b.get(k, 0) for k in a.keys() | b.keys()}

## True if p ≥ 0 whenever every length is at least 1.
def nonnegative(p):
    return all(c >= 0 for k, c in p.items() if k) and sum(p.values()) >= 0

## Smallest and largest value of expr, or None. `length(name)` is a bound or None, and `known` holds local ranges.
def value_range(expr, length, known):
    if isinstance(expr, A.Num):
        return ({"": int(expr.text)},) * 2 if expr.text.isdigit() else None
    if isinstance(expr, A.Coordinate):
        size = length(expr.id)
        return size and ({}, add(size, ONE, -1))
    if isinstance(expr, A.SizeExpr):
        expr = expr.expr
    if isinstance(expr, A.Name):
        if expr.id in known:
            return known[expr.id]
        size = length(expr.id)
        return size and (size, size)
    if isinstance(expr, A.Broadcast):
        return value_range(expr.body, length, known)
    if isinstance(expr, A.Unary) and expr.op in "+-":
        r = value_range(expr.operand, length, known)
        return r and (r if expr.op == "+" else (add({}, r[1], -1), add({}, r[0], -1)))
    if not isinstance(expr, A.Binary):
        return None
    left, right = (value_range(e, length, known) for e in (expr.left, expr.right))
    if right is None:
        return None
    if expr.op == "%" and right[0] == right[1] and nonnegative(add(right[0], ONE, -1)):
        return {}, add(right[0], ONE, -1)
    if left is None:
        return None
    if expr.op in ("+", "-"):
        lo, hi = right if expr.op == "+" else right[::-1]
        scale = 1 if expr.op == "+" else -1
        return add(left[0], lo, scale), add(left[1], hi, scale)
    k = right[0].get("", 0)
    if expr.op == "//" and right == ({"": k},) * 2 and k > 0 and nonnegative(left[0]):
        return {}, add({}, left[1], Fraction(1, k))
    return None

## True if every value is negative or at least `size`.
def always_outside(values, size):
    if values is None:
        return False
    lo, hi = values
    return nonnegative(add(add({}, hi, -1), ONE, -1)) or nonnegative(add(lo, size, -1))

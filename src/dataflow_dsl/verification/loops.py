"""Closed-form effect sums for uniform loops and clipped tile extents.

This never expands the body, including for static bounds. Unsupported sums
return None so the verifier must reject them rather than invent a count.
"""
from ..ir.expr import free_symbols, maximum, minimum, same_expr


def sum_effect(value, variable, begin, end, step, count):
    if variable.symbol not in free_symbols(value):
        return value * count
    # The tile extents partition [begin,end), including the final short tile.
    tile = minimum(variable + step, end) - variable
    if same_expr(value, tile) or same_expr(value, maximum(tile, 0)):
        return maximum(end - begin, 0)
    if value.op in ("add", "sub"):
        left = sum_effect(value.args[0], variable, begin, end, step, count)
        right = sum_effect(value.args[1], variable, begin, end, step, count)
        if left is not None and right is not None:
            return left + right if value.op == "add" else left - right
    if value.op == "mul":
        left, right = value.args
        if variable.symbol not in free_symbols(left):
            summed = sum_effect(right, variable, begin, end, step, count)
            return None if summed is None else left * summed
        if variable.symbol not in free_symbols(right):
            summed = sum_effect(left, variable, begin, end, step, count)
            return None if summed is None else summed * right
    return None

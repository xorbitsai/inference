"""Variable-step AB3 flow solver: one midpoint step, then AB2, then AB3."""

import math


def default_steps(sampler):
    """AB3's midpoint adds one model evaluation to its 15 solver intervals."""
    return {"ab3": 15, "euler50": 50}.get(sampler, 16)


def ab_weights(nodes: list[float], start: float, end: float) -> list[float]:
    """Integrate the degree-one or degree-two Lagrange velocity interpolant."""
    middle, half = (start + end) / 2, (start - end) / 2
    quadrature = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))
    return [
        sum(
            math.prod((point - other) / (node - other) for j, other in enumerate(nodes) if j != index)
            for point in quadrature
        )
        / 2
        for index, node in enumerate(nodes)
    ]


def ab3(initial, grid: list[float], velocity, update):
    """Use midpoint startup, then AB2 and variable-step AB3."""
    state, history = initial, []
    for index, (current, following) in enumerate(zip(grid, grid[1:])):
        h = current - following
        value = velocity(state, current, index, False)
        history = [(current, value), *history[:2]]
        if index == 0:
            midpoint = update(state, value, h / 2)
            value = velocity(midpoint, current - h / 2, index, True)
        else:
            weights = ab_weights([time for time, _ in history], current, following)
            value = sum(w * v for w, (_, v) in zip(weights, history, strict=True))
        state = update(state, value, h)
    return state

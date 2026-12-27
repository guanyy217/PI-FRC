"""Exact arithmetic check of the population identity on finite score laws.

Synthetic distributions only. This script fits no model and reads no labels.
Run python check_score_ties.py with Python 3.9+ and the standard library.
"""
from fractions import Fraction as F
from itertools import product

SCORES = (-1, 0, 1, 2)
ZERO, ONE = F(0), F(1)
WIDTHS = (F(1, 4), F(1))
MIXTURES = ((F(1, 2), F(1, 4)), (F(3, 4), F(1, 4)), (F(3, 4), F(1, 2)))
CUTS = tuple(F(i, 2) for i in range(-3, 6))


def mix(positive, negative, fraction):
    return tuple(fraction * p + (1 - fraction) * n for p, n in zip(positive, negative))


def curve(p, u, h, cut):
    """Return (pooled mass, gap) knots, with the right endpoint at the cut."""
    if not h:
        values = [(ZERO, ZERO)]
        fp = fu = ZERO
        index = 0
        for score, a, b in zip(SCORES, p, u):
            fp += a
            fu += b
            values.append(((fp + fu) / 2, fu - fp))
            if score <= cut:
                index = len(values) - 1
        return values, index
    grid = sorted({z + k*h for z in SCORES for k in (-1, 1)} | {cut})
    values = []
    for t in grid:
        weights = [min(ONE, max(ZERO, (t-z+h)/(2*h))) for z in SCORES]
        fp = sum(a*w for a, w in zip(p, weights))
        fu = sum(b*w for b, w in zip(u, weights))
        values.append(((fp + fu) / 2, fu - fp))
    return values, grid.index(cut)


def positive_integral(a, b):
    """Integral of the positive part of a line over the unit interval."""
    if max(a, b) <= 0:
        return ZERO
    if min(a, b) >= 0:
        return (a+b)/2
    return max(a, b)**2 / (2*abs(a-b))


def parts(p, u, width, cut):
    """Return raw and smoothed areas and the two removed areas, before rho."""
    views = [curve(p, u, h, cut) for h in (ZERO, width)]
    height = min(points[j][1] for points, j in views)
    result = []
    for points, j in views:
        area = sum(((y-x)*(a+b)/2 for (x, a), (y, b) in zip(points, points[1:])), ZERO)
        removed = ZERO
        for side in (points[j::-1], points[j:]):
            cap = max(ZERO, height)
            for (x, a), (y, b) in zip(side, side[1:]):
                removed += abs(y-x)*positive_integral(a-cap, b-cap)
                cap = max(ZERO, min(cap, b))
        result.extend((area, removed))
    return tuple(result)


def pairwise(p, u):
    return sum(a*b*((i>j) + F(i==j, 2)) for i, a in enumerate(p)
               for j, b in enumerate(u)) - F(1, 2)


def require(ok, context):
    if not ok:
        raise ArithmeticError(context)


def check():
    laws = [tuple(F(c, 3) for c in counts)
            for counts in product(range(4), repeat=len(SCORES)) if sum(counts) == 3]
    checked = at_jump = nonzero = 0
    for pos, neg in product(laws, repeat=2):
        for h, c in product(WIDTHS, CUTS):
            clean = parts(pos, neg, h, c)
            require(clean[0] == pairwise(pos, neg), ("clean AUC", pos, neg))
            for beta, pi in MIXTURES:
                p, u = mix(pos, neg, beta), mix(pos, neg, pi)
                observed = parts(p, u, h, c)
                require(observed[0] == pairwise(p, u), ("mixture AUC", p, u))
                target = tuple((beta-pi)*v for v in clean)
                require(observed == target, (pos, neg, h, c, beta, pi, observed, target))
                checked += 1
                at_jump += any(z == c and a+b > 0 for z, a, b in zip(SCORES, pos, neg))
                nonzero += (clean[1]+clean[3] > 0)
    require(checked == 21600 and at_jump and nonzero, "Grid incomplete")
    print(f"Checked {checked} mixtures and cuts, including {at_jump} cuts on score atoms.")
    print(f"Nonzero total removal in {nonzero} cases. All four identities hold exactly.")


def endpoint_example():
    """A plain right-endpoint sum at a jump uses different tie weights."""
    pos, neg = (ZERO, ZERO, ONE, ZERO), (ZERO, ONE, ZERO, ZERO)
    beta, pi, h, c = F(3, 4), F(1, 2), F(1, 4), F(1, 2)
    p, u = mix(pos, neg, beta), mix(pos, neg, pi)
    line = parts(p, u, h, c)
    points, _ = curve(p, u, ZERO, c)
    right = sum((y-x)*b for (x, _), (y, b) in zip(points, points[1:]))
    require(line == (F(1, 8), ZERO, F(1, 8), ZERO) and right == F(3, 32), "Endpoint example")
    print(f"Raw area with interpolation {line[0]}, using right endpoints alone {right}.")


if __name__ == "__main__":
    endpoint_example()
    check()

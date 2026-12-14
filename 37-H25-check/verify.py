"""Exact finite checks for the spatial shift in H21 and the time index in H25."""

from collections import defaultdict
from fractions import Fraction
from math import comb, prod


def convolute(left, right):
    result = defaultdict(Fraction)
    for x, px in left.items():
        for y, py in right.items():
            result[x + y] += px * py
    return dict(result)


def power(law, exponent):
    result = {0: Fraction(1)}
    for _ in range(exponent):
        result = convolute(result, law)
    return result


def step(law, m):
    result = defaultdict(Fraction)
    for total, probability in power(law, m).items():
        result[max(total - 1, 0)] += probability
    return dict(result)


def check_spatial_shift():
    # A polynomial kernel with mass at zero tests both boundary coordinates.
    kernel = {0: Fraction(3, 5), 1: Fraction(2, 3), 3: Fraction(4, 7)}
    a = Fraction(3, 10)
    filtered = convolute(kernel, power({0: 1, 1: a - 1}, 2))
    for t in range(-4, 9):
        direct = (
            kernel.get(t + 1, 0) - kernel.get(t, 0)
            + 2 * a * kernel.get(t, 0)
            - a**2 * sum(value for k, value in kernel.items() if k >= t)
        )
        from_filter = -sum(value for k, value in filtered.items() if k >= t + 2)
        assert direct == from_filter


def critical_pair(m, n):
    d = m - 1

    def critical_weight(k):
        return (d * k - 1) * m**k

    base_two = Fraction(1, 1 + critical_weight(2))
    base = {0: 1 - base_two, 2: base_two}
    target = critical_weight(n + 1)
    mix = Fraction(critical_weight(n + 2) - target,
                   critical_weight(n + 2) - critical_weight(n))
    high = Fraction(1, 4 * (1 + target))

    def attach(packet):
        law = {k: p * (1 - high * (1 + target)) for k, p in base.items()}
        law[0] += high * target
        for k, p in packet.items():
            law[k] = law.get(k, 0) + high * p
        assert min(law.values()) >= 0 and sum(law.values()) == 1
        assert sum(critical_weight(k) * p for k, p in law.items()) == 0
        return law

    return attach({n + 1: 1}), attach({n: mix, n + 2: 1 - mix})


def check_first_visible_generation(m, n):
    first, second = critical_pair(m, n)
    point_difference = first.get(n, 0) - second.get(n, 0)
    assert point_difference != 0
    zero_probabilities = []
    survival_differences = []
    for generation in range(n + 1):
        survival_differences.append(second[0] - first[0])
        if generation < n:
            assert survival_differences[-1] == 0
            zero_probabilities.append(first[0])
            first, second = step(first, m), step(second, m)
    expected = -m**n * point_difference * prod(zero_probabilities)**(m - 1)
    assert survival_differences[n] == expected != 0
    for order in range(1, n + 1):
        observed = sum(
            (-1)**(order - offset) * comb(order, offset)
            * survival_differences[n - order + offset]
            for offset in range(order + 1)
        )
        assert observed == expected


def check_marked_paths(m, height):
    law = {0: Fraction(1, 2), 2: Fraction(1, 3), 7: Fraction(1, 6)}
    marked = {7: law[7]}  # Probability weighted by the number of marked leaves.
    large_atom = marked[7] * m**7
    spine = {0: Fraction(1)}
    no_branch = {0: Fraction(1)}
    one_branch = {}
    several_branches = {}
    for depth in range(1, height + 1):
        # Direct tagged-tree recursion in ordinary, untilted probabilities.
        tagged_inputs = convolute(marked, power(law, m - 1))
        marked = {total - 1: m * value for total, value in tagged_inputs.items()}
        assert min(marked) > 0  # A size-seven leaf survives every tested depth.

        # Independently compute the product of tilted side-branch polynomials.
        tilted = {k: m**k * p for k, p in law.items()}
        siblings = power(tilted, m - 1)
        none = law[0]**(m - 1)
        single = {k: (m - 1) * law[0]**(m - 2) * p
                  for k, p in tilted.items() if k > 0}
        multi = {k: p - single.get(k, 0)
                 for k, p in siblings.items() if k > 0 and p != single.get(k, 0)}
        for component, extra in ((no_branch, {}), (one_branch, single),
                                 (several_branches, multi)):
            for k in component:
                component[k] *= none
            for k, p in convolute(spine, extra).items():
                component[k] = component.get(k, 0) + p
        spine = convolute(spine, siblings)
        for k, value in spine.items():
            assert value == sum(part.get(k, 0) for part in
                                (no_branch, one_branch, several_branches))
        predicted = {7 - depth + k: large_atom * p for k, p in spine.items()}
        observed = {k: m**k * p for k, p in marked.items()}
        assert predicted == observed
        law = step(law, m)


if __name__ == "__main__":
    check_spatial_shift()
    # Keep tree sizes small. The comparisons use exact rational arithmetic.
    for branching, height in ((2, 3), (2, 4), (3, 3), (4, 3)):
        check_first_visible_generation(branching, height)
    for branching in (2, 3, 4):
        check_marked_paths(branching, 3)
    print("13 spatial indices, 4 pairs of critical orbits and 9 tagged-tree levels passed.")

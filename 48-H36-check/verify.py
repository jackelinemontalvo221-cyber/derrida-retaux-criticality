"""Exact finite-tree checks for the first marked split of positive mass."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import prod


@dataclass(frozen=True)
class Node:
    mass: int
    open_path: bool
    children: tuple = ()


def tree_from_leaves(leaves, m):
    generation = [Node(mass, True) for mass in leaves]
    while len(generation) > 1:
        parents = []
        for start in range(0, len(generation), m):
            children = tuple(generation[start:start + m])
            total = sum(child.mass for child in children)
            accessible = total >= 1 and any(child.open_path for child in children)
            parents.append(Node(max(total - 1, 0), accessible, children))
        generation = parents
    return generation[0]


def first_split(root, include_open_zero=False):
    node = root
    step = 0
    while node.children:
        step += 1
        if include_open_zero:
            assert node.open_path
            alive = [(i, c) for i, c in enumerate(node.children) if c.open_path]
        else:
            assert node.mass > 0
            alive = [(i, c) for i, c in enumerate(node.children) if c.mass > 0]
        if len(alive) > 1:
            return step, tuple((i, c.mass) for i, c in alive)
        assert len(alive) == 1
        node = alive[0][1]
    return None


def marginal_laws(weights, m, n):
    mass = sum(weights.values())
    laws = [{v: Fraction(w, mass) for v, w in weights.items()}]
    for _ in range(n):
        sums = {0: Fraction(1)}
        for _ in range(m):
            combined = defaultdict(Fraction)
            for k, prob in sums.items():
                for v, child_prob in laws[-1].items():
                    combined[k + v] += prob * child_prob
            sums = combined
        parent = defaultdict(Fraction)
        for k, prob in sums.items():
            parent[max(k - 1, 0)] += prob
        laws.append(dict(parent))
    return laws


def law_from_telescoping(laws, m):
    n = len(laws) - 1
    tilted = [{v: m**v * p for v, p in law.items() if v} for law in laws]
    outcomes = {}
    spine = Fraction(1)
    for step in range(1, n + 1):
        i = n - step
        r = laws[i][0]
        for values in product(laws[i], repeat=m):
            marked = tuple((s, v) for s, v in enumerate(values) if v)
            k = sum(values) - step
            if k <= 0 or len(marked) < 2:
                continue
            positive = prod(tilted[i][v] for _, v in marked)
            weight = spine * r**(m - len(marked)) * positive / m
            # Joint, rather than conditional, probability of root k and this mark.
            outcomes[k, (step, marked)] = weight / m**k
        spine *= r**(m - 1)
    for v, a0 in tilted[0].items():
        k = v - n
        if k > 0:
            outcomes[k, None] = spine * a0 / m**k
    return outcomes


def check(m, n, support):
    # Give each positive mass weight one and choose the atom at zero by criticality.
    weights = {v: 1 for v in support}
    weights[0] = sum(((m - 1)*v - 1) * m**v for v in support)
    assert weights[0] > 0
    laws = marginal_laws(weights, m, n)
    denominator = sum(weights.values())**(m**n)
    root_counts = Counter()
    marked_counts = Counter()
    positive_unary = Counter()
    open_unary = Counter()
    open_zero_count = 0
    for leaves in product(weights, repeat=m**n):
        weight = prod(weights[v] for v in leaves)
        root = tree_from_leaves(leaves, m)
        root_counts[root.mass] += weight
        if root.mass > 0:
            split = first_split(root)
            marked_counts[root.mass, split] += weight
            open_split = first_split(root, include_open_zero=True)
            for event, counts in ((split, positive_unary), (open_split, open_unary)):
                until = n if event is None else event[0]
                for h in range(until):
                    counts[root.mass, h] += weight
        elif root.open_path:
            open_zero_count += weight
    for v, p in laws[n].items():
        assert root_counts[v] == p * denominator
    assert sum(root_counts.values()) == denominator
    from_tree = {event: Fraction(count, denominator) for event, count in marked_counts.items()}
    assert from_tree == law_from_telescoping(laws, m)
    open_zero = m * laws[n - 1].get(1, 0) * laws[n - 1][0]**(m - 1)
    assert open_zero_count == open_zero * denominator
    ratio_cases = equal_zero = strictly_different = 0
    for h in range(n):
        generations = range(n - h, n)
        open_factor = prod(laws[i - 1][0]**(m*(m - 1)) for i in generations)
        positive_factor = prod(laws[i][0]**(m - 1) for i in generations)
        for k in root_counts:
            if k > 0:
                pos = positive_unary[k, h]
                opened = open_unary[k, h]
                assert opened * positive_factor == pos * open_factor
                ratio_cases += 1
                equal_zero += pos == 0
                strictly_different += opened < pos
    arities = sorted({len(event[1]) for _, event in from_tree if event is not None})
    no_split = sum(event is None for _, event in from_tree)
    print(f"m={m}, n={n}, support={sorted(weights)}, configurations={len(weights)**(m**n)}, "
          f"marked outcomes={len(from_tree)}, split arities={arities}, terminal unary outcomes={no_split}")
    print(f"  no-split comparisons={ratio_cases}, both zero={equal_zero}, "
          f"open probability strictly smaller={strictly_different}")


if __name__ == "__main__":
    check(2, 3, (2,))
    check(3, 2, (2,))
    check(2, 3, (1, 4))
    check(3, 2, (1, 3))
    check(4, 2, (3,))
    # In slot 0 the total input equals one. This child is open and has zero mass.
    fixture = tree_from_leaves((0, 1, 0, 4), 2)
    assert fixture.mass == 2
    assert first_split(fixture) is None
    assert first_split(fixture, include_open_zero=True) == (1, ((0, 0), (1, 3)))
    print("Verified an open split at step 1 with no positive-mass split in the same tree.")

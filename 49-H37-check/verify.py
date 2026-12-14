"""Exact small-tree checks of two successive split generations and the open-tree coupling."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import prod


@dataclass(frozen=True)
class Node:
    mass: int
    open: bool
    children: tuple = ()


def tree(leaves, m):
    nodes = [Node(v, True) for v in leaves]
    while len(nodes) > 1:
        parents = []
        for j in range(0, len(nodes), m):
            children = tuple(nodes[j:j + m])
            total = sum(child.mass for child in children)
            parents.append(Node(max(0, total - 1),
                                total >= 1 and any(child.open for child in children),
                                children))
        nodes = parents
    return nodes[0]


def first_split(root):
    node = root
    step = 0
    while node.children:
        step += 1
        positive = tuple((j, c) for j, c in enumerate(node.children) if c.mass)
        if len(positive) > 1:
            return step, positive
        assert len(positive) == 1
        node = positive[0][1]
    return None


def mark(children):
    return tuple((j, c.mass) for j, c in children)


def second_record(root):
    first = first_split(root)
    if first is None:
        return None, None
    first_step, children = first
    candidates = []
    for slot, child in children:
        event = first_split(child)
        if event is not None:
            h, grandchildren = event
            candidates.append((h, slot, mark(grandchildren)))
    return (first_step, mark(children)), first_competitors(first_step, candidates)


def first_competitors(first_step, candidates):
    if not candidates:
        return None
    at = min(h for h, _, _ in candidates)
    return first_step + at, tuple((slot, offspring) for h, slot, offspring in candidates if h == at)


def zero_sibling_windows(root):
    """All exposed zero siblings, including at a split; true if the window coincides."""
    active = [root]
    counts = []
    agrees = True
    yield (), True
    while active and active[0].children:
        kids = [c for parent in active for c in parent.children]
        zero = [c for c in kids if c.mass == 0]
        counts.append(len(zero))
        if any(c.open for c in zero):
            agrees = False
        yield tuple(counts), agrees
        active = [c for c in kids if c.mass > 0]


def marginals(weights, m, n):
    total = sum(weights.values())
    laws = [{k: Fraction(w, total) for k, w in weights.items()}]
    for _ in range(n):
        sums = {0: Fraction(1)}
        for _slot in range(m):
            new = defaultdict(Fraction)
            for v, p in sums.items():
                for k, q in laws[-1].items():
                    new[v + k] += p * q
            sums = new
        nxt = defaultdict(Fraction)
        for k, p in sums.items():
            nxt[max(0, k - 1)] += p
        laws.append(dict(nxt))
    return laws


def clock_prediction(laws, m):
    """Renewal at the first split, made from independent conditional clocks of each child."""
    @lru_cache(None)
    def first_clock(n, k):
        events = {}
        single_weight = Fraction(1)
        for h in range(1, n + 1):
            law = laws[n - h]
            for masses in product(law, repeat=m):
                if sum(masses) != k + h:
                    continue
                positive = tuple((slot, v) for slot, v in enumerate(masses) if v)
                if len(positive) < 2:
                    continue
                events[h, positive] = single_weight * prod(law[v] for v in masses) / laws[n][k]
            single_weight *= m * law[0]**(m - 1)
        terminal = single_weight * laws[0].get(k + n, 0) / laws[n][k]
        if terminal:
            events[None] = terminal
        assert sum(events.values()) == 1
        return events

    n = len(laws) - 1
    outcomes = defaultdict(Fraction)
    for k, root_weight in laws[n].items():
        if k == 0:
            continue
        for first, weight in first_clock(n, k).items():
            if first is None:
                outcomes[k, None, None] += root_weight * weight
                continue
            h, children = first
            clocks = [first_clock(n - h, v) for _, v in children]
            for draws in product(*(clock.items() for clock in clocks)):
                candidates = []
                for (slot, _), (event, _) in zip(children, draws):
                    if event is not None:
                        candidates.append((event[0], slot, event[1]))
                second = first_competitors(h, candidates)
                outcomes[k, first, second] += root_weight * weight * prod(p for _, p in draws)
    return outcomes


def common_window_probability(laws, m, n, counts):
    # A zero leaf is itself the beginning of an open path; its failure probability is zero.
    value = Fraction(1)
    for level, count in enumerate(counts, 1):
        i = n - level
        closed_given_zero = laws[i - 1][0]**m / laws[i][0] if i else Fraction(0)
        value *= closed_given_zero**count
    return value


def run_case(m, n, support):
    weights = {v: 1 for v in support}
    weights[0] = sum(((m - 1)*v - 1)*m**v for v in support)
    assert weights[0] > 0
    laws = marginals(weights, m, n)
    denominator = sum(weights.values())**(m**n)
    records = Counter()
    windows = Counter()
    common_windows = Counter()
    for leaves in product(weights, repeat=m**n):
        root = tree(leaves, m)
        if not root.mass:
            continue
        weight = prod(weights[v] for v in leaves)
        first, second = second_record(root)
        records[root.mass, first, second] += weight
        for counts, agrees in zero_sibling_windows(root):
            windows[root.mass, counts] += weight
            if agrees:
                common_windows[root.mass, counts] += weight
    predicted = clock_prediction(laws, m)
    assert set(records) == set(predicted)
    assert all(count == predicted[event] * denominator for event, count in records.items())
    assert sum(records.values()) == (1 - laws[n][0]) * denominator
    for key, count in windows.items():
        _, counts = key
        assert common_windows[key] == count * common_window_probability(laws, m, n, counts)
    simultaneous = sum(second is not None and len(second[1]) > 1 for _, _, second in records)
    later = sum(second is not None and second[0] > first[0] + 1 for _, first, second in records)
    finite_agreement = sum(0 < common_windows[key] < count for key, count in windows.items()
                           if 0 < len(key[1]) < n)
    print(f"m={m}, n={n}, support={tuple(sorted(weights))}: {len(weights)**(m**n)} leaf configurations, "
          f"{len(records)} two-event records ({simultaneous} simultaneous, {later} delayed), "
          f"{len(windows)} window comparisons ({finite_agreement} nontrivial interior probabilities)")
    return len(records), len(windows), simultaneous, later, finite_agreement


def example_winner_probability():
    # First split at s=1/2, child masses 3/8 and 1/8. Use elementary integrals of p(w)e^{-6w}.
    L = Fraction(1, 2)
    a, b = Fraction(3, 8), Fraction(1, 8)
    A = 4 + 2*(a + b)/L
    C = sum(Fraction(coeff)/A**power for power, coeff in enumerate((1, 4, 12, 24, 24), 1))
    p1 = Fraction(1, 2) + (a - b)*C/L
    assert p1 == Fraction(439, 648)
    print("Continuous conditional winner probability:", p1)


if __name__ == "__main__":
    cases = [(2, 4, (2,)), (2, 3, (1, 4)), (3, 2, (1, 3)), (4, 2, (3,))]
    rows = [run_case(*case) for case in cases]
    totals = tuple(map(sum, zip(*rows)))
    assert all(totals)
    print("Totals (records, windows, simultaneous, delayed, interior discrepancies):", totals)
    example_winner_probability()

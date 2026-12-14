"""Exact leaf-path checks and numerical factorial moments for the hard DR tree.

The default run prints two independent truncations for the standard binary law.
The large-generation run uses double precision, and is not an error certificate.
Only NumPy is needed for the floating-point part. Use --exact-only without it.
"""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, exp, factorial, pi, prod, sin, sinh, sqrt, tan, tanh


def falling(n, j):
    return prod(n - i for i in range(j))


def add_convolution(left, right):
    result = Counter()
    for k, a in left.items():
        for l, b in right.items():
            result[k + l] += a * b
    return result


def allocate_orders(total, slots):
    if slots == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in allocate_orders(total - first, slots - 1):
            yield (first,) + rest


def next_exact(rows, m):
    """Un-tilted integer weights, including the separate S=0 atom for order 0."""
    new = []
    for order in range(len(rows)):
        result = Counter()
        for allocation in allocate_orders(order, m):
            coefficient = factorial(order) // prod(factorial(j) for j in allocation)
            values = Counter({0: coefficient})
            for j in allocation:
                values = add_convolution(values, rows[j])
            for total, weight in values.items():
                if total > 0 or order == 0:
                    result[max(total - 1, 0)] += weight
        new.append(result)
    return new


def actual_open_leaves(leaves, m):
    """Trace every original leaf and test the sum at every ancestor."""
    level = list(leaves)
    allowed = []
    while len(level) > 1:
        sums = [sum(level[i:i + m]) for i in range(0, len(level), m)]
        allowed.append([v >= 1 for v in sums])
        level = [max(0, v - 1) for v in sums]
    counts = Counter()
    for index, mass in enumerate(leaves):
        address = index
        for allow in allowed:
            address //= m
            if not allow[address]:
                break
        else:
            counts[mass] += 1
    return level[0], counts


def exact_case(m, weights, height, highest_order=4):
    alphabet = sorted(weights)
    assert sum(((m - 1) * k - 1) * m**k * w for k, w in weights.items()) == 0
    marks = (None,) + tuple(alphabet)
    direct = {mark: [Counter() for _ in range(highest_order + 1)] for mark in marks}
    categories = Counter()
    joint = Counter()
    nleaves = m**height
    configurations = len(alphabet)**nleaves
    for leaves in product(alphabet, repeat=nleaves):
        root, counts = actual_open_leaves(leaves, m)
        weight = prod(weights[v] for v in leaves)
        count = sum(counts.values())
        joint[root, count] += weight
        categories[(root > 0, count > 0)] += weight
        for mark in marks:
            size = count if mark is None else counts[mark]
            for order, row in enumerate(direct[mark]):
                row[root] += weight * falling(size, order)
    denom = sum(weights.values()) ** nleaves
    assert sum(categories.values()) == denom
    assert not categories[(True, False)]
    # Exact transform defects at a parameter on each side of one.
    for base in (Fraction(1, 2), Fraction(2)):
        law = Counter({k: Fraction(v, sum(weights.values())) for k, v in weights.items()})
        defect = Counter({k: p * (1 - base) for k, p in law.items()})
        for _ in range(height):
            plain_sum = Counter({0: 1})
            marked_sum = Counter({0: 1})
            keep = Counter({k: p - defect[k] for k, p in law.items()})
            for _ in range(m):
                plain_sum = add_convolution(plain_sum, law)
                marked_sum = add_convolution(marked_sum, keep)
            law, defect = Counter(), Counter()
            for total, p in plain_sum.items():
                law[max(0, total - 1)] += p
                if total:
                    defect[total - 1] += p - marked_sum[total]
        draw = Counter()
        for (k, count), v in joint.items():
            draw[k] += Fraction(v, denom) * (1 - base**count)
        assert draw == defect
    for mark in marks:
        rows = [
            Counter({k: w * falling(int(mark is None or k == mark), j) for k, w in weights.items()})
            for j in range(highest_order + 1)
        ]
        tilted_product = Fraction(1)
        initial_flux = Fraction(sum((k + 1) * m**k * w for k, w in rows[1].items()),
                                sum(weights.values()))
        current_denom = sum(weights.values())
        for _ in range(height):
            mass_row = rows[0]
            prev_zero = Fraction(mass_row[0], current_denom)
            prev_one = Fraction(mass_row[1], current_denom)
            G = Fraction(sum(m**k * v for k, v in mass_row.items()), current_denom)
            tilted_product *= G ** (m - 1)
            rows = next_exact(rows, m)
            current_denom **= m
        assert current_denom == denom
        assert rows == direct[mark]
        final_flux = Fraction(sum((k + 1) * m**k * w for k, w in rows[1].items()), denom)
        assert final_flux == tilted_product * initial_flux
        if height:
            assert Fraction(categories[(False, True)], denom) == m * prev_one * prev_zero**(m - 1)
            assert Fraction(categories[(False, False)], denom) == prev_zero**m
    event = lambda key: Fraction(categories[key], denom)
    raw = direct[None]
    mean = Fraction(sum(raw[1].values()), denom)
    m2 = Fraction(sum(raw[2].values()), denom) + mean
    print(f"m={m}, n={height}, weights={weights}, configurations={configurations}, "
          f"P(positive)={event((True, True))}, P(zero, open)={event((False, True))}, "
          f"P(open)={1-event((False, False))}, E[N]={mean}, E[N^2]={m2}")


def exact_checks():
    for m, weights, heights in [
        (2, {0: 4, 2: 1}, (0, 1, 2, 3, 4)),
        (2, {0: 4, 1: 5, 2: 1}, (2, 3)),
        (3, {0: 3, 1: 1}, (2,)),
        (4, {0: 8, 1: 1}, (2,)),
    ]:
        for height in heights:
            exact_case(m, weights, height)


def float_run(generations, width_ratio=None, order=2):
    import numpy as np

    last = max(generations)
    direct = width_ratio is None
    # A coefficient after one generation only reads positive input indices <= k+1.
    # The direct run keeps this entire backward range for the requested grid and
    # for every binary64 weight 2^-k used in the ordinary probability normalization.
    cap = last + max(last, 1074) + 2 if direct else max(8, int(np.ceil(last * width_ratio)))
    fft_size = 1 << (2 * cap + 1).bit_length()
    rows = np.zeros((order + 1, cap + 1))
    phi, first, second = rows[:3]
    phi[0], phi[2] = 0.8, 0.8
    first[:] = phi
    inv_tilt = np.exp2(-np.arange(min(1075, cap + 1)))
    position = np.arange(cap + 1)
    plus_one = position + 1
    flux_at_start = 16 / 5
    product_G = 1.
    largest_negative = 0.
    results = {}
    # Equal orders occur once, unequal orders occur twice in the symmetric sum.
    pairs = [(j, left, j-left, comb(j, left) * (0.5 if 2*left == j else 1))
             for j in range(order + 1) for left in range(j // 2 + 1)]
    for n in range(1, last + 1):
        r = phi[0]
        prev_one = phi[1] / 2
        product_G *= phi.sum()
        # Removing the 0-atoms before the FFT avoids loss of accuracy in the rare mass.
        inputs = rows.copy()
        inputs[:, 0] = 0
        if direct:
            shifted = np.zeros_like(rows)
            for j, left, right, coefficient in pairs:
                shifted[j] += coefficient * np.convolve(inputs[left], inputs[right])[1:cap + 2]
        else:
            transformed = np.fft.rfft(inputs, n=fft_size)
            spectra = np.zeros_like(transformed)
            for j, left, right, coefficient in pairs:
                spectra[j] += coefficient * transformed[left] * transformed[right]
            shifted = np.fft.irfft(spectra, n=fft_size)[:, 1:cap + 2].copy()
        for j, left, right, coefficient in pairs:
            shifted[j, :-1] += coefficient * (rows[left, 0] * rows[right, 1:] +
                                               rows[right, 0] * rows[left, 1:])
        # Normalize only the ordinary probability. The positive tail is tiny in ordinary units.
        rows = shifted
        phi, first, second = rows[:3]
        largest_negative = max(largest_negative, float(-shifted.min()))
        np.maximum(shifted, 0, out=shifted)
        q = float(np.dot(phi[1:len(inv_tilt)], inv_tilt[1:]))
        phi[0] = 1. - q
        if n in generations:
            unweighted = lambda array: float(np.dot(array[:len(inv_tilt)], inv_tilt))
            A = unweighted(first)
            E2 = unweighted(second) + A
            pos_first = float(np.dot(first[1:len(inv_tilt)], inv_tilt[1:]))
            pos_second = float(np.dot((second + first)[1:len(inv_tilt)], inv_tilt[1:]))
            survive = q * n**2
            zero_open = 2 * prev_one * r
            res = dict(EN=A, EN2_n2=E2 / n**2, EN2_by_mean2=E2 / (n * A)**2,
                       n2_positive=survive, n2_zero_open=zero_open * n**2,
                       n2_open=(zero_open + q) * n**2,
                       EN_zero=first[0] / phi[0], EN_open_n2=A / ((zero_open + q) * n**2),
                       EN_zero_open_n2=first[0] / (zero_open * n**2),
                       EN_pos_n2=pos_first / survive,
                       EN_k1_n2=first[1] / (n**2 * phi[1]),
                       EN_khalf_n2=first[n // 2] / (n**2 * phi[n // 2]),
                       EN_kn_n2=first[n] / (n**2 * phi[n]),
                       EN2_zero_n2=(second[0] + first[0]) / (phi[0] * n**2),
                       EN2_pos_n4=pos_second / (survive * n**2),
                       critical_defect=float(np.dot(position - 1, phi)),
                       flux_relative=float(np.dot(plus_one, first) / (flux_at_start * product_G) - 1),
                       minimum_clipped=largest_negative)
            if order >= 3:
                raw3 = rows[3] + 3 * second + first
                res["EN3_by_mean3"] = unweighted(raw3) / (n**4 * A**3)
            if order >= 4:
                raw4 = rows[4] + 6 * rows[3] + 7 * second + first
                res["EN4_by_mean4"] = unweighted(raw4) / (n**6 * A**4)
            results[n] = res
            method = "direct" if direct else "FFT"
            print(f"n={n}, {method}, cap={cap}: " + " ".join(f"{k}={v:.10g}" for k, v in res.items()), flush=True)
    return results


def transform_check(n, arguments, positive):
    """Direct nonnegative convolution for positive/negative exponents of the leaf count."""
    import numpy as np

    limit_cap = max(1074, n)
    size = limit_cap + n + 1
    phi = np.zeros(size)
    phi[0], phi[2] = .8, .8
    sign = 1 if positive else -1
    # Negative transforms use 3*N/n^2 (limiting mean one on open roots).
    # Positive parameters use N/n^2 itself, with critical value pi^2.
    parameters = [s if positive else 3*s for s in arguments]
    deviations = [sign * np.expm1(sign * p / n**2) * phi for p in parameters]
    untilt = np.exp2(-np.arange(1075))
    for _ in range(n):
        # If the child sum is zero then no leaf reaches its parent; this
        # explains the absence of a sum-zero term in each transform defect.
        open_zero = phi[0] * phi[1]
        phi_next = .5 * np.convolve(phi, phi)[1:size]
        q = np.dot(phi_next[1:1075], untilt[1:])
        phi_next[0] = 1 - q
        for index, v in enumerate(deviations):
            if v is None:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                new = np.convolve(v, phi + sign * .5 * v)[1:size]
            if np.all(np.isfinite(new)):
                deviations[index] = new
            else:
                print(f"n={n}, s={arguments[index]:g}: overflow at generation {_+1}")
                deviations[index] = None
        phi = phi_next
        size -= 1
    for s, d in zip(arguments, deviations):
        if d is None:
            continue
        z = sqrt(s if positive else 3*s)
        if positive and s >= pi*pi:
            base, exponent = float("inf"), 0.
        elif positive:
            base, exponent = (z / sin(z))**2, 2 * (1 - z / tan(z))
        else:
            base, exponent = (z / sinh(z))**2, 2 * (1 - z / tanh(z))
        uncond = sign * np.dot(d[:1075], untilt)
        quantity = "exp(sN/n^2)" if positive else "exp(-3sN/n^2)"
        print(f"n={n}, s={s:g}: transforms of {quantity}")
        print(f"  n^2*(E-1)={n**2*uncond:.9g}, candidate={8*(base-1):.9g}")
        print(f"  open={1+uncond/(q+open_zero):.9g}, "
              f"positive={1+sign*np.dot(d[1:1075], untilt[1:])/q:.9g}, "
              f"zero_open={1+sign*d[0]/open_zero:.9g}, candidate x=0: {base:.9g}")
        for k in (1, n // 2, n):
            x = k / n
            log_factor = x * exponent
            prediction = base * exp(log_factor) if log_factor < 700 else float("inf")
            print(f"  k={k}, value={1+sign*d[k]/phi[k]:.9g}, candidate={prediction:.9g}")


def decrement_check(n, parameters):
    """H45: independently change each original 2 to 1 with probability lambda/n^2."""
    import numpy as np

    # No leaf counts or marked-tree recursions enter this computation.
    # In the binary64 computation, only k<=1074 can contribute directly to q.
    untilt = np.exp2(-np.arange(1075))
    for parameter in parameters:
        probability = parameter / n**2
        if not 0 <= probability <= 1:
            raise ValueError("decrement probability must be between zero and one")
        size = n + len(untilt)
        tilted = np.zeros(size)
        tilted[0] = 4/5
        tilted[1] = (2/5) * probability
        tilted[2] = (4/5) * (1 - probability)
        for _ in range(n):
            tilted = .5 * np.convolve(tilted, tilted)[1:size]
            q = float(np.dot(tilted[1:len(untilt)], untilt[1:]))
            tilted[0] = 1 - q
            size -= 1
        z = sqrt(parameter) / 2
        prediction = 4 * (z / sinh(z))**2 if parameter > 0 else 4.
        print(f"H45: n={n}, lambda={parameter:g}, n^2*P(perturbed root>0)={n**2*q:.10g}, "
              f"prediction={prediction:.10g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-only", action="store_true")
    parser.add_argument("--float-only", action="store_true")
    parser.add_argument("--direct-check", action="store_true",
                        help="Also compare pointwise nonnegative, direct convolution against the FFTs.")
    parser.add_argument("--order", type=int, choices=(2, 3, 4), default=2,
                        help="Highest factorial moment to keep in the binary large-generation run.")
    transforms = parser.add_mutually_exclusive_group()
    transforms.add_argument("--laplace", type=float, nargs="+",
                            help="Direct binary transform checks of exp(-3sN/n^2) for these s>0.")
    transforms.add_argument("--mgf", type=float, nargs="+",
                            help="Direct binary transform checks of exp(sN/n^2) for these s>0.")
    transforms.add_argument("--decrement", type=float, nargs="+",
                            help="H45: independently lower each binary initial 2 to 1 with probability lambda/n^2.")
    parser.add_argument("--generations", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    parser.add_argument("--widths", nargs="+", type=float, default=[12, 20])
    args = parser.parse_args()
    if args.decrement is not None:
        if min(args.decrement) < 0 or min(args.generations) < 1:
            parser.error("H45 checks require lambda>=0 and generations >=1.")
        for n in sorted(set(args.generations)):
            decrement_check(n, args.decrement)
        return
    if args.laplace is not None or args.mgf is not None:
        parameters = args.mgf if args.mgf is not None else args.laplace
        if min(parameters) <= 0 or min(args.generations) < 2:
            parser.error("Transform checks require s>0 and generations >=2.")
        for n in sorted(set(args.generations)):
            transform_check(n, parameters, args.mgf is not None)
        return
    if not args.float_only:
        exact_checks()
    if not args.exact_only:
        if min(args.generations) < 2 or min(args.widths) < 1:
            parser.error("Numerical checks require generations >= 2 and widths >= 1")
        prev = None
        for width in args.widths + ([None] if args.direct_check else []):
            current = float_run(set(args.generations), width, args.order)
            if prev is not None:
                for n, row in sorted(current.items()):
                    cols = [k for k in row if k not in ("critical_defect", "flux_relative", "minimum_clipped")]
                    maximum = max(abs(row[k] - prev[n][k]) for k in cols)
                    print(f"n={n}, maximum absolute difference among reported observables={maximum:.4g}")
            prev = current


if __name__ == "__main__":
    main()

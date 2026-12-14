"""Two-sided, outward-rounded bounds on the subcritical binary decay rate."""

from fractions import Fraction
from math import isqrt
from pathlib import Path
import runpy


helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] / "59-H47-check" / "verify.py"))
ceil_div = helpers["ceil_div"]
square_coefficients = helpers["square_coefficients"]


def enclose(value, scale):
    scaled = Fraction(value) * scale
    return scaled.numerator // scaled.denominator, ceil_div(scaled.numerator, scaled.denominator)


def zero_atoms(p, height, bits):
    """Shrinking exact-dependence cone for r_i, 0 <= i <= height."""
    scale = 1 << bits
    atoms = {0: 1 - p, 2: p}
    bounds = [enclose(atoms.get(k, 0), scale) for k in range(height + 1)]
    low, high = map(list, zip(*bounds))
    slot = ceil_div(2 * bits + (height + 1).bit_length() + 2, 8)
    for i in range(height + 1):
        yield low[0], high[0]
        if i == height:
            break
        left, right = square_coefficients(low, slot), square_coefficients(high, slot)
        left[1] += left[0]
        right[1] += right[0]
        low = [v // scale for v in left[1:]]
        high = [min(scale, ceil_div(v, scale)) for v in right[1:]]


def certify(s, p, zeros, bits, test):
    scale = 1 << bits
    a, b = s.numerator, s.denominator
    low, high = enclose(1 - p + p * s * s, scale)
    for i, (rlow, rhigh) in enumerate(zeros):
        if test == "lower" and 2 * b * high < a * scale:
            return i
        if test == "upper" and b * low > a * scale:
            return i
        low = (b * low * low + (a - b) * rlow * rlow) // (a * scale)
        high = ceil_div(b * high * high + (a - b) * rhigh * rhigh, a * scale)
    raise RuntimeError(f"Threshold for {s} ({test}) not certified by step {len(zeros)-1}")


def normalized_log(s, D, upper):
    a, b = s.numerator, 2 * s.denominator
    low, high = helpers["log_atanh"](a - b, a + b)
    value = Fraction(isqrt(D) * (high if upper else low), 1 << 160)
    return helpers["decimal_bound"](value, 8, upper)


if __name__ == "__main__":
    # s values in ten-thousandths. All thresholds and comparisons are rational.
    cases = [(25, 39000, 39100, 24), (100, 26611, 26613, 50),
             (400, 22851, 22853, 82), (1600, 21332, 21334, 145),
             (6400, 20644, 20646, 248)]
    for D, lo, hi, height in cases:
        bits = 2 * height + 120
        p = Fraction(1, 5) - Fraction(1, D)
        zeros = list(zero_atoms(p, height, bits))
        s_lo, s_hi = Fraction(lo, 10000), Fraction(hi, 10000)
        i = certify(s_lo, p, zeros, bits, "lower")
        j = certify(s_hi, p, zeros, bits, "upper")
        print(f"D={D}: s_* in [{s_lo}, {s_hi}], generations {i}/{j}, "
              f"sqrt(D) chi in [{normalized_log(s_lo,D,False)}, {normalized_log(s_hi,D,True)}]")

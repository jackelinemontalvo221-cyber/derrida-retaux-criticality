"""Certified free-energy intervals for P(X0=2)=1/5+1/D, X0 in {0,2}.

Uses nonnegative integer convolution with outward dyadic rounding. No external
packages are required. The fourth row uses D=6400. Use --hex for the exact
dyadic lower and upper numerators. The certified intervals are for finite D.
"""

import argparse
import ctypes
import runpy
from fractions import Fraction
from math import floor, isqrt, log10
from pathlib import Path
from time import perf_counter


def ceil_div(a, b):
    return -((-a) // b)


def square_coefficients(row, slot, gmp=None):
    """Exact polynomial coefficients using carry-free integer packing."""
    packed = b"".join(v.to_bytes(slot, "little") for v in row)
    if gmp is None:
        integer = int.from_bytes(packed, "little")
        raw = (integer * integer).to_bytes(2 * len(packed), "little")
    else:
        # Reuse the project's optional exact GMP bindings (17-H6-check).
        gmp.load(gmp.z, len(packed), -1, 1, 0, 0, packed)
        gmp.sqr(gmp.z, gmp.z, gmp.z)
        buf = ctypes.create_string_buffer(2 * len(packed))
        count = ctypes.c_size_t()
        gmp.dump(buf, ctypes.byref(count), -1, 1, 0, 0, gmp.z)
        assert count.value <= len(buf)
        raw = buf.raw
    return [int.from_bytes(raw[j:j + slot], "little") for j in range(0, len(row)*slot, slot)]


def free_energy_interval(D, height, bits, gmp=None):
    scale = 1 << bits
    prob = Fraction(1, 5) + Fraction(1, D)
    atom = {0: 1 - prob, 2: prob}
    lower = [floor(atom.get(k, 0) * scale) for k in range(height)]
    upper = [ceil_div(x.numerator, x.denominator) for x in
             (Fraction(atom.get(k, 0) * scale) for k in range(height))]
    mean = 2 * prob * scale
    mean_lower, mean_upper = floor(mean), ceil_div(mean.numerator, mean.denominator)
    # A coefficient is at most height * scale^2 after clamping individual probabilities.
    slot = ceil_div(2 * bits + height.bit_length() + 2, 8)
    for step in range(height):
        rlow, rup = lower[0], upper[0]
        mean_lower = 2 * mean_lower - scale + rlow * rlow // scale
        mean_upper = 2 * mean_upper - scale + ceil_div(rup * rup, scale)
        if step + 1 == height:
            break
        low_conv = square_coefficients(lower, slot, gmp)
        up_conv = square_coefficients(upper, slot, gmp)
        # Output zero receives child sums zero and one. Positive output k needs only k+1.
        low_conv[1] += low_conv[0]
        up_conv[1] += up_conv[0]
        lower = [a // scale for a in low_conv[1:]]
        upper = [min(scale, ceil_div(a, scale)) for a in up_conv[1:]]
    # Telescoping costs imply 2^-H (E X_H-1) <= F <= 2^-H E X_H.
    return max(0, mean_lower - scale), mean_upper, height + bits


def log_atanh(a, b, bits=160, terms=64):
    """Outward dyadic bounds for 2 atanh(a/b), for 0<=a/b<=1/3."""
    assert 0 <= 3*a <= b
    scale = 1 << bits
    zl, zu = (scale*a)//b, ceil_div(scale*a, b)
    sql, squ = (scale*a*a)//(b*b), ceil_div(scale*a*a, b*b)
    lower = upper = 0
    for j in range(terms):
        denom = 2*j + 1
        lower += zl // denom
        upper += ceil_div(zu, denom)
        zl = zl*sql // scale
        zu = ceil_div(zu*squ, scale)
    # Tail <= (a/b)^(2 terms+1)/((2 terms+1)*(1-(a/b)^2)).
    upper += ceil_div(9*zu, 8*(2*terms+1))
    return 2*lower, 2*upper


def log_dyadic(numer, denom_power, bits=160):
    binary_exp = numer.bit_length() - 1
    base = 1 << binary_exp
    e = binary_exp - denom_power
    low, high = log_atanh(numer - base, numer + base, bits)
    log2_low, log2_high = log_atanh(1, 3, bits)
    if e < 0:
        return low + e*log2_high, high + e*log2_low
    return low + e*log2_low, high + e*log2_high


def decimal_bound(value, places, upper):
    scale = 10**places
    n = value.numerator * scale
    units = ceil_div(n, value.denominator) if upper else n // value.denominator
    sign = "-" if units < 0 else ""
    whole, frac = divmod(abs(units), scale)
    return f"{sign}{whole}.{frac:0{places}d}"


def as_scientific(value, digits, upper):
    if value == 0:
        return "0"
    exponent = floor((value.numerator.bit_length() - value.denominator.bit_length())*log10(2))
    factor = Fraction(10)**exponent
    while value < factor:
        exponent -= 1
        factor /= 10
    while value >= 10*factor:
        exponent += 1
        factor *= 10
    return f"{decimal_bound(value/factor, digits-1, upper)}e{exponent}"


def selfcheck():
    for row in ([2**24, 0, 1, 2**24], [1], [3, 7, 0, 4, 2]):
        expected = [sum(row[a] * row[k-a] for a in range(k+1)) for k in range(len(row))]
        assert square_coefficients(row, 8) == expected
    # Compare the entire untruncated rational law, computed by iterating ordered input pairs.
    D = 25
    p = Fraction(1, 5) + Fraction(1, D)
    law = {0: 1-p, 2: p}
    for height in range(1, 6):
        nxt = {}
        for k, pk in law.items():
            for l, pl in law.items():
                out = max(k+l-1, 0)
                nxt[out] = nxt.get(out, 0) + pk*pl
        law = nxt
        exact_mean = sum(k*w for k, w in law.items())
        low, high, bits = free_energy_interval(D, height, 70)
        assert Fraction(low, 1 << bits) <= max(0, exact_mean - 1)/2**height
        assert Fraction(high, 1 << bits) >= exact_mean/2**height
        assert Fraction(high, 1 << bits) - exact_mean/2**height < Fraction(1, 2**56)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--D", type=int, nargs="+", default=[100, 400, 1600, 6400])
    parser.add_argument("--bits", type=int, help="Override the default 2*height+96 fractional bits")
    parser.add_argument("--height", type=int, help="Override the default 3*sqrt(D)+32")
    parser.add_argument("--hex", action="store_true")
    parser.add_argument("--gmp", action="store_true",
                        help="Use the optional GMP library bindings already in 17-H6-check.")
    args = parser.parse_args()
    selfcheck()
    gmp = None
    if args.gmp:
        helper = Path(__file__).resolve().parents[1] / "17-H6-check" / "certificate_binary.py"
        gmp = runpy.run_path(str(helper))["PackedSquare"](1, None)
        if not gmp.gmp:
            parser.error("Optional GMP library is unavailable. Omit --gmp to use Python integers.")
        probe = [1, 17, 49, 0, 31]
        assert square_coefficients(probe, 4, gmp) == square_coefficients(probe, 4)
    for D in args.D:
        root = isqrt(D)
        if root**2 != D or D <= 1:
            parser.error("D must be a perfect square greater than one.")
        height = args.height or 3*root + 32
        bits = args.bits or 2*height + 96
        if height < 1 or bits < 1:
            parser.error("height and precision must be positive.")
        t0 = perf_counter()
        low, high, denpow = free_energy_interval(D, height, bits, gmp)
        total = perf_counter() - t0
        lower = Fraction(low, 1 << denpow)
        upper = Fraction(high, 1 << denpow)
        low_log = (decimal_bound(Fraction(log_dyadic(low, denpow)[0], root*(1 << 160)), 12, False)
                   if low else "-infinity")
        high_log = decimal_bound(Fraction(log_dyadic(high, denpow)[1], root*(1 << 160)), 12, True)
        print(f"D={D}, height={height}, precision={bits} bits, elapsed={total:.3f}s")
        print(f"  F in [{as_scientific(lower, 12, False)}, {as_scientific(upper, 12, True)}]")
        print(f"  log(F)/sqrt(D) in [{low_log}, {high_log}]", flush=True)
        if args.hex:
            print(f"  exact dyadic numerators {low:#x} {high:#x}, divisor 2^{denpow}")
    if gmp is not None:
        gmp.close()


if __name__ == "__main__":
    main()

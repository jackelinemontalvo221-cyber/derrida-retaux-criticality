"""Binary variance amplitude, with rational and outward dyadic certificates."""

from fractions import Fraction
from pathlib import Path
import argparse
import runpy

project = Path(__file__).resolve().parents[1]
helpers = runpy.run_path(str(project / "59-H47-check" / "verify.py"))
ceil_div = helpers["ceil_div"]
square = helpers["square_coefficients"]
decimal_bound = helpers["decimal_bound"]


def dyadic_pair(value, scale):
    scaled = value * scale
    return (scaled.numerator // scaled.denominator,
            ceil_div(scaled.numerator, scaled.denominator))


def moments(denom, height, bits, gmp=None):
    scale = 1 << bits
    p = Fraction(1, 5) + Fraction(1, denom)
    atoms = {0: 1-p, 2: p}
    bounds = [dyadic_pair(atoms.get(k, Fraction(0)), scale) for k in range(height)]
    low, high = map(list, zip(*bounds))
    ml, mu = dyadic_pair(2*p, scale)
    vl, vu = dyadic_pair(4*p*(1-p), scale)
    slot = ceil_div(2*bits + height.bit_length() + 2, 8)
    for i in range(height):
        zl, zu = low[0]**2 // scale, ceil_div(high[0]**2, scale)
        # V' = 2 V - z(4 E[X]-1+z), with z=P(X=0)^2 and both factors >=0.
        dl, du = max(0, 4*ml-scale+zl), max(0, 4*mu-scale+zu)
        vl = max(0, 2*vl-ceil_div(zu*du, scale))
        vu = 2*vu-zl*dl//scale
        ml, mu = 2*ml-scale+zl, 2*mu-scale+zu
        if i+1 < height:
            a, b = square(low, slot, gmp), square(high, slot, gmp)
            a[1] += a[0]
            b[1] += b[0]
            low = [x//scale for x in a[1:]]
            high = [min(scale, ceil_div(x, scale)) for x in b[1:]]
    return tuple(Fraction(x, scale) for x in (ml, mu, vl, vu))


def selfcheck():
    p = Fraction(21, 100)
    law = {0: 1-p, 2: p}
    for h in range(1, 6):
        nxt = {}
        for k, pk in law.items():
            for l, pl in law.items():
                out = max(k+l-1, 0)
                nxt[out] = nxt.get(out, 0)+pk*pl
        law = nxt
        mean = sum(k*pk for k, pk in law.items())
        variance = sum((k-mean)**2*pk for k, pk in law.items())
        ml, mu, vl, vu = moments(100, h, 120)
        assert ml <= mean <= mu and vl <= variance <= vu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--D", type=int, nargs="+", default=[100, 400, 1600, 6400])
    parser.add_argument("--gmp", action="store_true")
    args = parser.parse_args()
    selfcheck()
    gmp = None
    if args.gmp:
        cls = runpy.run_path(str(project / "17-H6-check" / "certificate_binary.py"))["PackedSquare"]
        gmp = cls(1, None)
        if not gmp.gmp:
            parser.error("GMP is unavailable, omit --gmp.")
    from math import isqrt
    for D in args.D:
        if D < 2:
            parser.error("D must be at least 2.")
        h = (27*isqrt(D))//10+55
        ml, mu, vl, vu = moments(D, h, h+140, gmp)
        assert ml > 5
        lower = (vl/mu)*(1-4/(ml-1))
        upper = vu/(ml-1)
        print(f"D={D} H={h} A in [{decimal_bound(lower,10,False)}, "
              f"{decimal_bound(upper,10,True)}]", flush=True)

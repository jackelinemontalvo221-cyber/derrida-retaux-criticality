"""Exact finite binary tail bounds for the intermediate-generation criterion in H55."""
from fractions import Fraction
from itertools import product
from math import ceil, floor
from pathlib import Path
import argparse
import runpy

project = Path(__file__).resolve().parents[1]
base = runpy.run_path(str(project / "59-H47-check" / "verify.py"))
centers = runpy.run_path(str(project / "64-H50-check" / "verify.py"))
ceil_div = base["ceil_div"]


def scales(N):
    ln_lo, ln_hi = centers["log_rational"](Fraction(N))
    L = ceil(ln_lo**2)
    assert L == ceil(ln_hi**2)
    a, b = centers["atan_inverse"](5), centers["atan_inverse"](239)
    pi_lo, pi_hi = 16*a[0]-4*b[1], 16*a[1]-4*b[0]
    hit = floor(Fraction(4*N, 5) * pi_lo)
    assert hit == floor(Fraction(4*N, 5) * pi_hi)
    return hit - L, L


def tail_interval(N, height, K, bits, gmp):
    Q = 1 << bits
    p = Fraction(1,5) + Fraction(1,N*N)
    masses = {0:1-p, 2:p}
    size = height + K + 1
    low = [floor(Q*masses.get(j,0)) for j in range(size)]
    high = [ceil(Q*masses.get(j,0)) for j in range(size)]
    slot = ceil_div(2*bits + size.bit_length()+2,8)
    for i in range(height):
        a = base["square_coefficients"](low,slot,gmp)
        b = base["square_coefficients"](high,slot,gmp)
        a[1] += a[0]
        b[1] += b[0]
        low = [v//Q for v in a[1:]]
        high = [min(Q, ceil_div(v,Q)) for v in b[1:]]
    assert len(low) == K+1
    return Fraction(max(0,Q-sum(high)),Q), Fraction(min(Q,Q-sum(low)),Q)


def root(vals):
    while len(vals)>1:
        vals = [max(0,a+b-1) for a,b in zip(vals[::2],vals[1::2])]
    return vals[0]


def exact_check():
    N, height = 10, 3
    p = Fraction(1,5) + Fraction(1,N*N)
    for K in (1,3,5):
        q = Fraction(0)
        for v in product((0,2),repeat=2**height):
            if root(v)>K:
                c = sum(v)//2
                q += p**c * (1-p)**(len(v)-c)
        lo,hi = tail_interval(N,height,K,100,None)
        assert lo<=q<=hi


def check(N,gmp):
    i,L = scales(N)
    K = 5*L
    low, high = tail_interval(N,i,K,i+K+110,gmp)
    scaled = (low*(1<<K), high*(1<<K))
    mean_upper = (i+K+3)*high/(1-high)
    exponent = ((mean_upper.denominator // mean_upper.numerator).bit_length()-1) if mean_upper else 10**10
    assert mean_upper <= Fraction(1,1<<(2*L))
    dv = base["decimal_bound"]
    print(f"N={N}, i={i}, L={L}, K={K}, T(K) in "
          f"[{dv(scaled[0],9,False)}, {dv(scaled[1],9,True)}], "
          f"E[(X_i-K)^+] <= 2^-{exponent} <= 2^-{2*L}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("N",type=int,nargs="*",default=[20,40,80,160])
    parser.add_argument("--gmp",action="store_true")
    args = parser.parse_args()
    exact_check()
    gmp = None
    if args.gmp:
        factory = runpy.run_path(str(project / "17-H6-check" / "certificate_binary.py"))["PackedSquare"]
        gmp = factory(1,None)
        if not gmp.gmp:
            raise RuntimeError("The optional GMP backend is unavailable.")
    for N in args.N:
        if N<10:
            parser.error("N must be at least 10.")
        check(N,gmp)

"""Binary root crossover: enclose the true probabilities and first two moments."""
import argparse
import json
import runpy
from fractions import Fraction as Q
from math import ceil, floor, isqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ref = runpy.run_path(str(ROOT / "59-H47-check" / "verify.py"))
archive = json.loads((ROOT / "59-H47-check" / "intervals.json").read_text(encoding="utf-8"))
ceil_div = ref["ceil_div"]
LOG2 = tuple(Q(x, 1 << 160) for x in ref["log_atanh"](1, 3))


def display(bounds):
    return [ref["decimal_bound"](x, 9, upper) for upper, x in enumerate(bounds)]


def log_rational(x):
    al, ah = ref["log_dyadic"](x.numerator, 0)
    bl, bh = ref["log_dyadic"](x.denominator, 0)
    return Q(al-bh, 1 << 160), Q(ah-bl, 1 << 160)


def atan_inverse(q, terms=32):
    z = Q(1, q)
    a = sum((-1)**i*z**(2*i+1)/(2*i+1) for i in range(terms))
    b = a + (-1)**terms*z**(2*terms+1)/(2*terms+1)
    return min(a,b), max(a,b)


def residuals():
    a, b = atan_inverse(5), atan_inverse(239)
    pi_low, pi_high = 16*a[0]-4*b[1], 16*a[1]-4*b[0]
    rows = {}
    previous = None
    for D, _, _, _, _, flo, fhi, _, _ in archive["rows"]:
        N = isqrt(D)
        assert N*N == D
        L = -log_rational(Q(fhi))[1]/LOG2[1]
        U = -log_rational(Q(flo))[0]/LOG2[0]
        rl, ru = L-Q(4*N,5)*pi_high, U-Q(4*N,5)*pi_low
        entry = {"N": N, "t_F": display((L,U)), "R": display((rl,ru))}
        if previous is not None:
            nl, pl, pu = previous
            assert N == 2*nl and rl > pu
            entry["slope_ln_N"] = display(((rl-pu)/LOG2[1],(ru-pl)/LOG2[0]))
        rows[D] = entry,(L,U)
        previous = N,rl,ru
    return rows


def fixed(value, scale):
    return floor(value*scale), ceil(value*scale)


def path(D, height, bits, gmp=None, source=None):
    scale = 1 << bits
    if source is None:
        p = Q(1,5) + Q(1,D)
        atoms = {0: 1-p, 2: p}
    else:
        atoms = source
    assert all(x >= 0 for x in atoms.values()) and sum(atoms.values()) == 1
    lo, hi = map(list, zip(*(fixed(atoms.get(k,0),scale) for k in range(height+1))))
    ml, mu = fixed(sum(k*v for k,v in atoms.items()), scale)
    sl, su = fixed(sum(k*k*v for k,v in atoms.items()), scale)
    slot = ceil_div(2*bits+(height+1).bit_length()+2, 8)
    for n in range(height+1):
        zl, zu = lo[0], hi[0]
        vl = max(0, sl-ceil_div(mu*mu,scale))
        vu = su-ml*ml//scale
        yield {"q": (scale-zu,scale-zl), "EX": (ml,mu), "EX2": (sl,su), "Var": (vl,vu)}
        if n == height:
            break
        # Squaring (S-1)_+ with S=X+X' costs a correction -P(S=0).
        sl = max(0, 2*sl+2*ml*ml//scale-4*mu+scale-ceil_div(zu*zu,scale))
        su = 2*su+ceil_div(2*mu*mu,scale)-4*ml+scale-zl*zl//scale
        ml, mu = max(0,2*ml-scale+zl*zl//scale), 2*mu-scale+ceil_div(zu*zu,scale)
        low = ref["square_coefficients"](lo,slot,gmp)
        high = ref["square_coefficients"](hi,slot,gmp)
        low[1] += low[0]
        high[1] += high[0]
        lo = [v//scale for v in low[1:]]
        hi = [min(scale,ceil_div(v,scale)) for v in high[1:]]


def first_hit(rows, field, threshold, start, scale):
    for n in range(start,len(rows)):
        lo,hi = rows[n][field]
        if lo > threshold*scale:
            return n
        if hi > threshold*scale:
            raise ArithmeticError(f"Increase precision; undecided threshold at {n}")
    raise ArithmeticError(f"Increase height; missing {field}>{threshold}")


def selected(D, time_bounds, gmp):
    L,U = time_bounds
    n0 = floor(L)
    assert n0 == floor(U)
    N = isqrt(D)
    height = n0+3*N.bit_length()+12
    bits = height+110
    scale = 1 << bits
    rows = list(path(D,height,bits,gmp))
    hits = {"first_q_gt_half": first_hit(rows,"q",Q(1,2),0,scale),
            "first_EX_gt_2": first_hit(rows,"EX",Q(2),0,scale)}
    for name,x in [("q_quarter",Q(1,4)),("q_three_quarters",Q(3,4))]:
        hits["first_"+name+"_from_N"] = first_hit(rows,"q",x,N,scale)
    wanted = {n0-1,n0,n0+1,*hits.values()}
    return {"height": height, "fractional_bits": bits, "thresholds": hits,
            "threshold_offsets_from_t_F": {k:display((n-U,n-L)) for k,n in hits.items()},
            "root": {n:{k:display((Q(lo,scale),Q(hi,scale))) for k,(lo,hi) in rows[n].items()}
                     for n in sorted(wanted)}}


def selfcheck(gmp):
    D = 100
    p = Q(1,5)+Q(1,D)
    law = {0:1-p,2:p}
    scale = 1 << 80
    for row in path(D,5,80,gmp):
        mean = sum(k*t for k,t in law.items())
        second = sum(k*k*t for k,t in law.items())
        exact = {"q":1-law[0], "EX":mean, "EX2":second, "Var":second-mean**2}
        for name,v in exact.items():
            lo,hi = row[name]
            assert lo <= v*scale <= hi
        nxt = {}
        for a,x in law.items():
            for b,y in law.items():
                k = max(0,a+b-1)
                nxt[k] = nxt.get(k,0)+x*y
        law = nxt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--D",type=int,nargs="+",default=[100,400,1600,6400,25600])
    parser.add_argument("--gmp",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    gmp = None
    if args.gmp:
        gmp = runpy.run_path(str(ROOT/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not gmp.gmp:
            parser.error("optional GMP backend unavailable")
    selfcheck(gmp)
    diagnostics = residuals()
    result = {"initial_law":"P(X0=2)=1/5+1/D, P(X0=0)=4/5-1/D",
              "times":"N=sqrt(D), t_F=log_2(1/F), R=t_F-(4*pi/5)N. Slopes are differences of R per natural log N.",
              "intervals":"Rounded outwards throughout; thresholds checked at every prior generation in their stated range.",
              "free_energy_residual":{D:r[0] for D,r in diagnostics.items()}, "observables":{}}
    for D in args.D:
        if D not in diagnostics:
            parser.error(f"no H47 enclosure for D={D}")
        row = selected(D,diagnostics[D][1],gmp)
        result["observables"][D] = row
        print(f"D={D}, {row['thresholds']}, t_F={diagnostics[D][0]['t_F']}",flush=True)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

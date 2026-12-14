"""Enclose the infinite tail of the critical moment clock and the physical limit."""
import argparse
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "exit-runtime"))
from flint import arb, ctx


def ball(x):
    q = Q(x)
    return arb(q.numerator) / q.denominator


def read(path):
    return json.loads(path.read_bytes())


def between(lo, hi):
    return arb(lo).union(arb(hi))


def decimal_bracket(x, places=13):
    scale = 10**places
    lo = int((x*scale).lower().floor().unique_fmpz())
    hi = int((x*scale).upper().ceil().unique_fmpz())
    def show(v):
        a, b = divmod(abs(v), scale)
        return f"{'-' if v < 0 else ''}{a}.{b:0{places}d}"
    return [show(lo), show(hi)]


def rounding_check(bracket):
    left, right = map(Q, bracket)
    def rounded(q, places):
        shifted = q*10**places + Q(1, 2)
        return shifted.numerator//shifted.denominator
    digits = 0
    while 10**digits*(right-left) <= 1:
        digits += 1
    valid = [p for p in range(digits+1) if rounded(left,p)==rounded(right,p)]
    p = max(valid)
    value = rounded(left,p)
    prefix, suffix = divmod(abs(value), 10**p)
    return {"decimal_places":p,
            "value":f"{'-' if value<0 else ''}{prefix}.{suffix:0{p}d}",
            "next_rounded_integers":[rounded(left,p+1),rounded(right,p+1)]}


def enclose(n, signed_convolutions=False):
    ctx.prec = 210
    row = read(HERE / f"critical-moments-{n}.json")
    def finite(pair):
        return between(*pair)/row["scale"]
    g, _, x, f3, f4 = map(finite, row["f"][:5])
    start = finite(row["a"])
    j = f3 + 3*x
    clock = j/(6*x)+(f4-7*x)/(8*j)+(j*x/g**2).log()/4
    clock -= 7*start/32 + 51*start**2/256
    integral = arb(2).exp()*arb(2).expint(1)
    normalize = ball("11/8") + integral/4 - ball("3/2").log()/4
    base = clock - arb(n)/2 + normalize

    profile_name = "tail-sharp" if signed_convolutions else "tail-shape"
    shape = read(HERE / f"{profile_name}-{n}.json")
    z = ball(shape["uniform_z"])
    A = start.upper()
    a = between(0, A)
    # Z^+ <= (1-.456a)Z + force*a² on the invariant ball Z<=z.
    y = ball(".65")+z
    force = (ball(shape["force"]) if signed_convolutions else
             (102*y**2+30*y+12)/(1-ball(".504")*ball(".0021"))**2)
    power_cap = z.max(force*A/ball(".203")).upper()
    # Z_i <= power_cap * sqrt(a_i/a_n) and Z_i <= z.
    h = -ball("3/8") + arb(0, 2*z/3+ball("5/8")*A)
    q = -ball("1/4") + arb(0, 2*(1+A)*z/3+ball("1.13")*A)
    site = -ball("5/8") + arb(0, z)
    mass = 1+a*(h-1)
    den = 1+a*(-1+(2-a)*h+q)
    gamma = 1-a**2/(2-2*a+a**2)
    step = gamma*(ball("1/2")+site*a)
    b = (-1-q+a*(1-h+h**2))/den
    u = (1-a)**2/(2*mass)
    d = (-1-h+a)/(2*mass)
    v = 1-a/2
    c = u-b+a*u*b
    abden = (1-a*u)*(1+a*b)
    def log_remainder(arg):
        return between(ball("1/3"), (1/(3*(1-arg))).upper())
    cubic = -b**3/(1+a*b)+c/abden+(u-2)*(u*b+(u-b)*c)/abden
    cubic += -1+a/4+2*v**3*log_remainder(a*v)-u**3*log_remainder(a*u)
    cubic += d*(-b-2+(u+ball("1/2"))/2)
    cubic += 7*gamma*site/8-7*a/(16*(2-2*a+a**2))
    cubic += 51*step*(2-a*step)/64

    slope = 1-h+h**2 + ball("3/4")*(-1+(2-a)*h+q)
    # |b+3/4| <= sqcap * sqrt(a_i/a_n), including the lattice sum error.
    sqcap = (2*(1+A)*power_cap/3 + (ball("1.13")+abs(slope))*A)/den.lower()
    square_over_a = between(0, (sqcap**2/start).upper())
    weight = start**2/(4*step*(2-a*step))
    tail = weight*(square_over_a+cubic)
    if n >= 32768:
        prefix = "tail-sharp-squared" if signed_convolutions else "tail-squared"
        projected = read(HERE/f"{prefix}-{n}.json")["whole_squared_drift"]
        tail = tail.intersection(weight*cubic + between(0, ball(projected)))
    critical = base+tail
    log_n = arb(n).log()
    raw = 1/start-arb(n)/2+3*log_n/4
    first_order = (raw-(9*log_n/8+ball("47/32"))/n)/(1-ball("3/2")/n)
    exit_name = "exit-80.json" if signed_convolutions else "exit-60.json"
    k = between(*map(ball,read(HERE/exit_name)["decimal_enclosure"]))
    d0 = between(*map(ball,read(HERE.parent/"80-H66-check"/"samples-origin.json")["d0"]))
    physical = ball("11/8")-k/2-2*critical-arb(2).exp()*ball("5/4").log()/2-d0
    bracket = decimal_bracket(physical)
    return {"generation":n, "shape_certificate":f"{profile_name}-{n}.json",
            "exit_certificate":exit_name,
            "uniform_shape":shape["uniform_z"],
            "sqrt_profile_bound":decimal_bracket(power_cap),
            "moment_clock_before_tail":decimal_bracket(base),
            "critical_tail":decimal_bracket(tail),
            "critical_constant":decimal_bracket(critical),
            "raw_mean_tail":decimal_bracket(critical-raw),
            "H31_estimator_error":decimal_bracket(critical-first_order),
            "R_infinity":bracket, "rounding":rounding_check(bracket)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation",type=int)
    parser.add_argument("--signed",action="store_true")
    args = parser.parse_args()
    result = enclose(args.generation,args.signed)
    name = "clock-tight" if args.signed else "clock"
    (HERE/f"{name}-{args.generation}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))

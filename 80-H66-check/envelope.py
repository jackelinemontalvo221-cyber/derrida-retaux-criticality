"""Enclose continuous extrema with the H60 convex secant constraints on six nodes."""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import cache
from pathlib import Path
import json
import math
import runpy


ROOT = Path(__file__).resolve().parent.parent
old = runpy.run_path(str(ROOT / "59-H47-check" / "verify.py"))
BITS = 128
DEN = 1 << BITS


@dataclass(frozen=True)
class Bounds:
    low: Q
    high: Q

    def __add__(self, other):
        return Bounds(self.low + other.low, self.high + other.high)

    def __sub__(self, other):
        return Bounds(self.low - other.high, self.high - other.low)

    def __mul__(self, other):
        values = [a*b for a in (self.low, self.high) for b in (other.low, other.high)]
        return Bounds(min(values), max(values))

    def inv(self):
        assert self.low * self.high > 0
        return Bounds(1/self.high, 1/self.low)

    def __truediv__(self, other):
        return self * other.inv()


def point(v):
    return Bounds(Q(v), Q(v))


def ln_bound(q, upper):
    a = old["log_dyadic"](q.numerator, 0, BITS)
    b = old["log_dyadic"](q.denominator, 0, BITS)
    return Q(a[upper] - b[not upper], DEN)


def log_box(box):
    return Bounds(ln_bound(box.low, False), ln_bound(box.high, True))


LOG2 = log_box(point(2))


def sqrt_box(x):
    lo = math.isqrt((x.low*DEN**2).__floor__())
    hi = math.isqrt((x.high*DEN**2).__floor__())+1
    return Bounds(Q(lo,DEN),Q(hi,DEN))


@cache
def weight(x):
    # Compute the bounded 64th root with six outward dyadic square roots.
    n = 64*x
    assert n.denominator==1
    v = point(Q(2)**-int(n))
    for _ in range(6):
        v = sqrt_box(v)
    return v


def nodes():
    a=json.loads((ROOT/"78-H64-check"/"intervals.json").read_text())[-1]
    b=json.loads((ROOT/"79-H65-check"/"intervals.json").read_text())[-1]
    assert a["M"]==b["M"]==2048
    raw={k.split(",")[1]:v for k,v in a["Gamma(b)-Gamma(a)"].items() if k.startswith("0,")}
    raw.update({t:b[f"Gamma({t})"] for t in ("9/64","41/64")})
    raw["0"]=["0","0"]
    return {Q(t):Bounds(*map(Q,v)) for t,v in raw.items()}


def secant(a,b,data):
    # H(x)=h-m*2^(-x), the line through the two H-values in the convexity variable.
    ha=point(a)-data[a%1]
    hb=point(b)-data[b%1]
    m=(hb-ha)/(weight(a)-weight(b))
    assert m.low>0
    return ha+m*weight(a),m


def enclosure():
    data=nodes()
    grid=sorted(data)
    extended=[grid[-1]-1]+grid+[Q(1),grid[1]+1]
    lows,highs=[],[]
    for p,a,b,n in zip(extended,extended[1:],extended[2:],extended[3:]):
        # Chord upper-bounds the convex H. Its opposite bounds Gamma from below.
        h,m=secant(a,b,data)
        w=(m*LOG2).inv()
        low=point(0)-log_box(w)/LOG2-h+m*w
        lows.append(low.low)
        # Two outside secants lower-bound H. Each gives a convex function of x
        # above Gamma, and their minimum is maximized at an endpoint or intersection.
        hl,ml=secant(p,a,data)
        hr,mr=secant(b,n,data)
        w=(hr-hl)/(mr-ml)
        candidates=[data[a%1].high,data[b%1].high]
        if w.high>=weight(b).low and w.low<=weight(a).high:
            candidates.append((point(0)-log_box(w)/LOG2-hl+ml*w).high)
        highs.append(max(candidates))

    def format_pair(lo,hi):
        return [old["decimal_bound"](lo,22,False),old["decimal_bound"](hi,22,True)]
    return {
        "minGamma":format_pair(min(lows),min(v.high for v in data.values())),
        "maxGamma":format_pair(max(v.low for v in data.values()), max(highs)),
    }


if __name__=="__main__":
    print(json.dumps(enclosure(),indent=2))

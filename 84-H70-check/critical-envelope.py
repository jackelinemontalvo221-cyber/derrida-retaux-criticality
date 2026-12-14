"""Tighten H6's explicit four-power norm using rational upper rounding."""
import json
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent


def up(x):
    unit = 10**12
    return Q(-(-x.numerator*unit//x.denominator),unit)


def run():
    result = json.loads((HERE/"critical-moments-1000.json").read_bytes())
    lo,hi = [Q(v,result["scale"]) for v in result["a"]]
    y = up(Q("0.001277330441")/lo)
    initial = y
    maximum = (y,1000)
    for n in range(1000,12000):
        a_hi = 1/(1/hi+Q(".496")*(n-1000))
        a_lo = 1/(1/lo+Q(".505")*(n-1000))
        h = Q(".56")-(Q(".456")-(103*y+31)*a_hi)*y
        y = up(y+(a_hi/(1-Q(".504")*a_hi) if h>=0 else a_lo)*h)
        maximum=max(maximum,(y,n+1))
    bound=Q("1.34")
    assert y<=maximum[0]<=bound
    assert Q(".56")-(Q(".456")-(103*bound+31)*a_hi)*bound < 0
    # Centered profile residual, with the uniform shape estimate just verified.
    z = Q("2.02")
    profile={}
    for n in range(1000,32768):
        a_hi = 1/(1/hi+Q(".496")*(n-1000))
        a_lo = 1/(1/lo+Q(".505")*(n-1000))
        z=up((1-Q(".456")*a_lo)*z+281*a_hi**2)
        if n+1 in (8192,16384,32768):
            assert 281*a_hi <= Q(".456")*z
            profile[str(n+1)]=str(z)
    init = json.loads((HERE/"tail-initial.json").read_bytes())
    z = Q(init["normalized_shape_error"])
    narrow={}
    for n in range(1000,32768):
        a_hi = 1/(1/hi+Q(".496")*(n-1000))
        a_lo = 1/(1/lo+Q(".505")*(n-1000))
        y_now=min(bound,Q(".65")+z)
        c=(102*y_now**2+30*y_now+50)/(1-Q(".504")*a_hi)**2
        z=up((1-Q(".456")*a_lo)*z+c*a_hi**2)
        if n+1 in (8192,16384,32768):
            y_next=min(bound,Q(".65")+z)
            c_next=(102*y_next**2+30*y_next+50)/(1-Q(".504")*a_hi)**2
            assert c_next*a_hi<=Q(".456")*z
            narrow[str(n+1)]=str(z)
    data=dict(initial=str(initial),max_finite=str(maximum[0]),
              at=maximum[1],last=str(y),forever_bound=str(bound),
              centered_forever_bounds=profile,centered_certified_start=narrow)
    (HERE/"critical-envelope.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(data)


if __name__ == "__main__":
    run()

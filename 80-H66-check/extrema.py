"""Real interpolation with a Cauchy remainder, followed by a global extremum test."""
from fractions import Fraction as Q
from functools import cache
from math import factorial, isqrt, prod
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
H61 = runpy.run_path(str(HERE.parent / "75-H61-check" / "sign.py"))
outward = H61["outward"]
def read(name):
    return json.loads((HERE / name).read_bytes())

S = Q(8123, 8)
DREF = Q("6.9219669747001871")
COEFF = list(map(Q, read("samples-fit.json")["coefficients"]))
C, A, B, D, F = COEFF
PREC = 10**43
def rounded(q):
    return Q((q*PREC).__floor__(), PREC)

# Alternating arctangent series and positive atanh series, with rational tails.
def atan(x):
    return sum((-1)**k*x**(2*k+1)/(2*k+1) for k in range(40))
PI = rounded(16*atan(Q(1,5)) - 4*atan(Q(1,239)))
LN2 = rounded(2*sum(Q(1,(2*k+1)*3**(2*k+1)) for k in range(52)))
assert 16*Q(1,5)**81+4*Q(1,239)**81 < Q(1,PREC)
assert 3*Q(1,3)**105 < Q(1,PREC)

def trig(x):
    t = rounded(2*PI*(x-round(x)))
    term = Q(1)
    co, si = term, Q(0)
    for n in range(1, 101):
        term = rounded(term*t/n)
        if n%4==0: co += term
        if n%4==1: si += term
        if n%4==2: co -= term
        if n%4==3: si -= term
    return co, si

def model(x):
    co, si = trig(x)
    h = C+A*co+B*si+D*(2*co*co-1)+2*F*si*co
    w = rounded(-LN2*(x+h))
    assert abs(w)<1 and abs(x)<Q(3,4)
    term = value = Q(1)
    for k in range(1, 64):
        term = rounded(term*w/k)
        value += term
    return value

def residual(row, proxy_error):
    a,b = map(Q,row["r_minus_M"])
    assert b-a < Q(1,10**28)
    f = model((a+b)/2-DREF)
    if "proxy" in row:
        lo,hi = map(Q,row["proxy"])
    else:
        lo,hi = map(Q,row["scaled_F"])
        lo -= proxy_error
    # Includes all Taylor rounding/truncation and the physical-coordinate width.
    return max(abs(lo-f),abs(hi-f)) + Q(1,10**26)

@cache
def denom_weights(xs):
    return tuple(prod(abs(a-b) for b in xs if a!=b) for a in xs)

def cover(lo,hi,xs,ys,radius,norm,sub=4):
    """Pointwise bound of the interpolant and real divided-difference remainder."""
    weights = denom_weights(xs)
    bound = Q(0)
    for j in range(sub):
        a = lo+(hi-lo)*j/sub
        b = lo+(hi-lo)*(j+1)/sub
        dist = [max(abs(a-x),abs(b-x)) for x in xs]
        v = prod(dist)
        # Model is holomorphic on the same disk and has modulus <4 there.
        err = (norm+4)*v/radius**len(xs)
        err += sum(ys[x]*v/(dist[i]*weights[i]) for i,x in enumerate(xs))
        bound = max(bound,err)
    return bound

def clock_error(m):
    r = Q(45,44)
    E = 128*10**10*r**9/(8*m**8)+r**2/(10**29*m)
    tail = Q(80,2**(m//10))
    return Q(3,2)*(E+tail/(Q(1,2)-tail))

def comparison_error(m, residual_bound, trunc):
    # G and the model exceed 0.49; d+E<d(1) for all chart endpoints.
    return clock_error(m) + Q(150,49)*(residual_bound+trunc)

def global_bound():
    disks=read("analytic-disk-certificate.json")
    assert len(disks)==16
    for i,d in enumerate(disks):
        assert (Q(d["start"]),Q(d["end"]))==(S+Q(i,16),S+Q(i+1,16))
        assert d["norm_millionths_upper"] < 163*10**6
    loss=Q(max(d["error_times_1e28_upper"] for d in disks),10**28)
    base = {}
    for file in ("samples1024.json","samples128-odd.json"):
        for row in read(file)["rows"].values():
            base[Q(row["s"])]=row
    xs = sorted(base)
    assert xs==[S+Q(i,128) for i in range(129)]
    assert Q(base[xs[-1]]["r_minus_M"][0])-Q(base[xs[0]]["r_minus_M"][1])>1
    assert Q(base[xs[-1]]["r_minus_M"][1]) < Q("7.8")
    edges = {Q(r["s"]):r for r in read("samples-edges.json")["rows"].values()}
    ys = {x:residual(r,loss) for x,r in (base|edges).items()}
    rad=Q(7,32)
    value=Q(0)
    for i in range(16,112):
        stencil=tuple(xs[i-11:i+13])
        value=max(value,cover(xs[i],xs[i+1],stencil,ys,rad,163))
    for a,b in [(xs[0],xs[16]),(xs[112],xs[-1])]:
        stencil=tuple(sorted([a,b]+[x for x in edges if a<x<b]))
        assert len(stencil)==24
        for u,v in zip(stencil,stencil[1:]):
            value=max(value,cover(u,v,stencil,ys,rad,163,8))
    return comparison_error(1024,value,loss)

def local_bounds():
    rows=read("envelope-local2048.json")["rows"]
    bounds={}
    for panel in read("analytic-local-certificate.json"):
        phase=panel["j"]
        data={Q(r["s"]):r for r in rows.values() if r["phase"]==phase and r["index"]>=0}
        xs=tuple(sorted(data))
        assert len(xs)==19 and (xs[0],xs[-1])==(Q(panel["start"]),Q(panel["end"]))
        assert Q(panel["radius"])>=Q(1,8) and panel["norm_millionths_upper"]<162*10**6
        loss=Q(panel["error_times_1e28_upper"],10**28)
        ys={x:residual(r,loss) for x,r in data.items()}
        e=max(cover(a,b,xs,ys,Q(1,8),162,8) for a,b in zip(xs,xs[1:]))
        start=Q(data[xs[0]]["r_minus_M"][1])-DREF
        end=Q(data[xs[-1]]["r_minus_M"][0])-DREF
        assert end+DREF<Q("7.8")
        bounds[phase]=(start,end,comparison_error(2048,e,loss))
    return bounds

def sqrt_bounds(z):
    n=isqrt(int(z*PREC**2))
    return Q(n,PREC),Q(n+1,PREC)

def calculate():
    eta=global_bound()
    local=local_bounds()
    d0lo,d0hi=map(Q,read("samples-origin.json")["d0"])
    amp_lo,amp_hi=sqrt_bounds(A*A+B*B)
    harm=sqrt_bounds(D*D+F*F)[1]
    assert A<0 and B<0
    peak_lo,peak_hi=Q(".64047374"),Q(".64047378")
    def derivative(x):
        co,si=trig(x)
        return -A*si+B*co
    assert derivative(peak_lo)>Q(1,10**26) and derivative(peak_hi)<-Q(1,10**26)
    global_dist=sqrt_bounds((eta+harm)/(4*amp_lo))[1]
    assert global_dist<Q(1,250)
    assert 2*Q(314,100)**2-(2*Q(22,7))**4*global_dist**2/24 > 19
    assert abs(C)+amp_hi+harm+eta < Q(1,10**8)
    # The second harmonic equals this expression at both first-harmonic extrema.
    hstar=(D*(A*A-B*B)+2*F*A*B)/(A*A+B*B)
    shift=(16*harm)**2/(32*amp_lo)
    output={"global_model_error_upper":outward([0,eta],24)[1],
            "global_location_radius":outward([0,global_dist],9)[1]}
    value_bounds={}
    for phase,is_max in [("9/64",False),("41/64",True)]:
        start,end,epsilon=local[phase]
        a,b=peak_lo,peak_hi
        if not is_max:
            a-=Q(1,2)
            b-=Q(1,2)
        assert start < a-global_dist and b+global_dist < end
        # On the certified small window 1-cos(2 pi t) >= 19 t².
        loc=(16*harm+sqrt_bounds((16*harm)**2+152*amp_hi*epsilon)[1])/(38*amp_lo)
        if is_max:
            low,high=C+amp_lo+hstar-epsilon,C+amp_hi+hstar+shift+epsilon
            label="max"
        else:
            low,high=C-amp_hi+hstar-shift-epsilon,C-amp_lo+hstar+epsilon
            label="min"
        value_bounds[label]=low,high
        # theta(d) = (d-dref) + (Gamma(theta(d)) - (d0-dref)).
        output[label]={"Gamma":outward([low+d0lo-DREF,high+d0hi-DREF],23),
                       "phase":outward([a-loc+low,b+loc+high],9),
                       "local_model_error_upper":outward([0,epsilon],24)[1]}
        # At an old sampled phase, x differs from theta by less than 1e-8.
        sample=Q(phase)
        tlo,thi=sample-Q(1,10**8)-b, sample+Q(1,10**8)-a
        assert 0<tlo<thi<global_dist
        gap=19*amp_lo*tlo**2-16*harm*thi-2*epsilon
        assert gap>0
        output[label]["gain_over_sample_lower"]=outward([gap,gap],23)[0]
    lo,hi=value_bounds["min"]
    L,U=value_bounds["max"]
    output["oscillation"]=outward([L-hi,U-lo],23)
    return output

if __name__=="__main__":
    result=calculate()
    print(json.dumps(result,indent=2))
    (HERE/"extrema.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

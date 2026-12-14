"""Certify the intermediate generation and the unbounded tail of the binary DR law."""
import argparse
import json
import math
import runpy
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
base = runpy.run_path(str(ROOT / "64-H50-check" / "verify.py"))
ref = base["ref"]
ceil_div = ref["ceil_div"]
square = ref["square_coefficients"]
lograt = base["log_rational"]


def exp_negative(x):
    """Rational enclosure of exp(-x), 0 <= x <= 40, from an alternating series."""
    z = x / 64
    assert 0 <= z <= 1
    term = Q(1)
    total = term
    for j in range(1, 29):
        term *= -z / j
        total += term
    low = total + term * (-z / 29)
    return low**64, total**64


def down_up(x, y, places=10):
    return [ref["decimal_bound"](x, places, False), ref["decimal_bound"](y, places, True)]


def comp_interval(gens, maxk, bits, p, gmp):
    """A dependency triangle for the actual law; G=E[(3/2)^X] tracks the full tail."""
    scale = 1 << bits
    aset = {0: 1-p, 2: p}
    width = gens + maxk + 1
    lo, hi = map(list, zip(*(base["fixed"](aset.get(k, 0),scale) for k in range(width))))
    gl, gu = base["fixed"](1-p+(Q(3,2)**2)*p,scale)
    ml, mu = base["fixed"](2*p,scale)
    slot = ceil_div(2*bits+width.bit_length()+2,8)
    for j in range(gens):
        rl, ru = lo[0], hi[0]
        gl, gu = max(scale, (2*gl*gl+rl*rl)//(3*scale)), ceil_div(2*gu*gu+ru*ru,3*scale)
        ml, mu = max(0,2*ml-scale+rl*rl//scale), 2*mu-scale+ceil_div(ru*ru,scale)
        left = square(lo,slot,gmp)
        right = square(hi,slot,gmp)
        left[1] += left[0]
        right[1] += right[0]
        lo = [v//scale for v in left[1:]]
        hi = [min(scale,ceil_div(v,scale)) for v in right[1:]]
    return lo, hi, (gl,gu), (ml,mu)


def inner_g(x):
    """A numerical shape diagnostic, with the two integration constants fixed as in (51.14)."""
    from numpy.polynomial.legendre import leggauss
    beta = math.exp(2)-3
    nodes, weights = leggauss(48)
    vals = []
    for t, wt in zip(nodes, weights):
        w = (1+t)/2
        a = 2*(1-w)
        # integral_0^x (x-v)exp(-av)dv; use its power series close to zero.
        if abs(a*x) < .01:
            integral = (x*x/2)*(1-a*x/3+(a*x)**2/12-(a*x)**3/60+(a*x)**4/360)
        else:
            integral = (a*x+math.expm1(-a*x))/a**2
        vals.append(wt/2*w**4*math.exp(a)*integral)
    return (5-beta)*x-4*sum(vals)


def case(n, gmp, archive):
    a, b = base["atan_inverse"](5),base["atan_inverse"](239)
    pi_lo, pi_hi = 16*a[0]-4*b[1],16*a[1]-4*b[0]
    loglo, loghi = lograt(Q(n))
    L = math.ceil(loghi**2)
    assert L == math.ceil(loglo**2)
    tstar_n = math.floor(Q(4*n,5)*pi_lo)
    assert tstar_n == math.floor(Q(4*n,5)*pi_hi)
    i = tstar_n-L
    K, M = 5*L, 20*L
    bits = i+M+150
    scale = 1 << bits
    tic = perf_counter()
    lo,hi,(gl,gu),(ml,mu) = comp_interval(i,M,bits,Q(1,5)+Q(1,n**2),gmp)
    assert gu < 2*scale
    # Positive terms through M; E[(X-K)1{X>M}] is at most
    # (M-K+2) G (2/3)^M by a geometric sum.
    tail_lo = Q(sum((j-K)*lo[j] for j in range(K+1,M+1)),scale)
    tail_hi = Q(sum((j-K)*hi[j] for j in range(K+1,M+1)),scale)
    tail_hi += (M-K+2)*Q(gu,scale)*Q(2,3)**M
    assert tail_lo > 0
    # Independent check using E X - E(X wedge K).
    cl = Q(ml-K*scale+sum((K-j)*lo[j] for j in range(K)),scale)
    cu = Q(mu-K*scale+sum((K-j)*hi[j] for j in range(K)),scale)
    assert max(tail_lo, cl) <= min(tail_hi, cu)
    assert tail_hi < Q(1,4**L)
    tfl, tfu = archive[n**2][1]
    r = float((tfl+tfu)/2)-i
    checks = {}
    beta = math.exp(2)-3
    qpair = None
    for k in [0,L//2,L,2*L,5*L,10*L,20*L]:
        pl = Q(max(0,scale-sum(hi[:k+1]))<<k,scale)
        pu = Q((scale-sum(lo[:k+1]))<<k,scale)
        assert 0 < pl <= pu
        if k==0:
            qpair = pl,pu
        z = Q(k,L)
        elo,ehi = exp_negative(2*z)
        rlo,rhi = Q(L**2,4)*pl*elo,Q(L**2,4)*pu*ehi
        llo,lhi = L*(1-rhi)/(1+z),L*(1-rlo)/(1+z)
        coeff = [x/y for x in [llo,lhi] for y in [loglo,loghi]]
        # Finite-r diagnostic using an independently certified center; only these displayed fields use floating point.
        x = k/r
        measured = math.log(float((pl+pu)/2)*r*r/4)-2*x
        gap = (r*measured-beta*(1+x)*math.log(r)-inner_g(x)-4)/(1+x)
        checks[k] = {"z":str(z),"tilted_tail":down_up(pl,pu),
                     "ratio_to_4exp2z_over_L2":down_up(rlo,rhi),
                     "linear_coefficient_readout":down_up(min(coeff),max(coeff)),
                     "effective_phase_diagnostic_float":gap}
    log2=base["LOG2"]
    logtail = [v/w for v in [lograt(tail_lo)[0],lograt(tail_hi)[1]] for w in log2]
    rf_meas = 2/math.sqrt(float(sum(qpair)/2))
    return {"N":n,"L":L,"i":i,"K":K,"M":M,"bits":bits,"G_3_over_2":down_up(Q(gl,scale),Q(gu,scale),14),
        "log2_E_excess":down_up(min(logtail),max(logtail),8),
        "true_free_energy_center_minus_i":down_up(tfl-i,tfu-i),
        "radius_from_survival_float":rf_meas,"sec":round(perf_counter()-tic,2),"probes":checks}


def selfcheck(gmp):
    p=Q(21,100)
    law={0:1-p,2:p}
    for h in range(5):
        scale=1<<135
        lo,hi,gg,mm=comp_interval(h,20,135,p,gmp)
        for j in range(len(lo)):
            assert lo[j] <= scale*law.get(j,0) <= hi[j]
        assert gg[0] <= scale*sum(Q(3,2)**k*v for k,v in law.items()) <= gg[1]
        assert mm[0] <= scale*sum(k*v for k,v in law.items()) <= mm[1]
        nextlaw={}
        for a,x in law.items():
            for b,y in law.items():
                k=max(0,a+b-1)
                nextlaw[k]=nextlaw.get(k,0)+x*y
        law=nextlaw


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes",nargs="*",type=int,default=[80,160,320,640])
    parser.add_argument("--gmp",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    backend=None
    if args.gmp:
        backend=runpy.run_path(str(ROOT/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not backend.gmp:
            parser.error("GMP library unavailable; omit --gmp.")
    selfcheck(backend)
    archive=base["residuals"]()
    out={"meaning":"Interval fields have outward endpoints. Phase diagnostic and radius_from_survival are floating point shape comparisons. log is natural except fields labelled log2.","rows":[]}
    for n in args.sizes:
        if n**2 not in archive: parser.error("No independent free-energy interval for the selected N")
        row=case(n,backend,archive)
        out["rows"].append(row)
        print(n,row["i"],row["L"],row["G_3_over_2"],row["log2_E_excess"],flush=True)
        if args.output:
            args.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")

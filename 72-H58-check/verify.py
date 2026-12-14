"""Outward certificates for a prescribed fractional part of log2(1/F).

Floating point is used to find candidate parameter endpoints only. The final
checks use rational N, positive exact polynomial squares, a certified mean
identity, and monotonicity in p. Run from any directory; --gmp is optional.
"""
import argparse
import json
import math
import runpy
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
base = runpy.run_path(str(ROOT / "59-H47-check" / "verify.py"))
h50 = runpy.run_path(str(ROOT / "64-H50-check" / "verify.py"))
ceil_div = base["ceil_div"]
CUT = 96
OFFSETS = (-2, 0, 2)


def floating_readout(N, M):
    """Phase finder only. Reconstruct the zero atom from positive mass up to M."""
    p = .2 + 1/N**2
    cap = M + 180
    # An intermediate geometric tilt preserves the small coefficients of the
    # long pre-transition cone without overflow at the crossover itself.
    tilt = 1.5
    weights = np.power(tilt,-np.arange(cap+2,dtype=float))
    row = np.array([1-p, 0., p*tilt**2])
    for i in range(M):
        square = np.convolve(row, row)
        pos = square[2:cap-i+1]/tilt
        row = np.r_[1. - np.dot(pos,weights[1:1+len(pos)]), pos]
    row *= weights[:len(row)]
    mean = float(np.dot(np.arange(len(row)), row))
    fscaled = mean-1
    for j in range(40):
        fscaled += 2.**(-1-j)*row[0]**2
        square = np.convolve(row[:41-j], row[:41-j])
        square[1] += square[0]
        row = square[1:41-j]
        if j == 38:
            break
    return fscaled


def predictor(M, phase):
    target = 2.**(-float(phase))
    N = M/(4*math.pi/5)
    for _ in range(4):
        N = (M+float(phase) - (math.exp(2)/2)*math.log(N)+4)/(4*math.pi/5)
    # Inverse-secant on the log scale; keep a positive floor for exploratory guesses.
    def deficit(x):
        return -math.log2(max(1.e-9, floating_readout(x,M))/target)
    y = deficit(N)
    prev, yprev = N, y
    N -= y/(4*math.pi/5)
    for _ in range(12):
        y = deficit(N)
        if abs(y)<2e-12 or N==prev:
            break
        step = (N-prev)*y/(y-yprev) if y!=yprev else y/(4*math.pi/5)
        prev, yprev, N = N, y, N-step
    return N


def dyadic(x, bits):
    return (x.numerator << bits)//x.denominator


def certificate(N, M, gmp, cut=CUT, extra=80, offsets=OFFSETS):
    """Round a single array downward; bound its cone-restricted mass deficit."""
    height = M+extra
    width = max(M+max(offsets)+cut+1, height+1)
    bits = height+110
    scale = 1 << bits
    p = Q(1,5)+1/N**2
    row = [dyadic(1-p,bits),0,dyadic(p,bits)]
    ml = dyadic(2*p,bits)
    mu = ml+1
    deficit = 2
    slot = (2*bits+width.bit_length()+9)//8
    selected = {}
    for n in range(height+1):
        if n-M in offsets:
            prefix = 0
            tails = []
            for k in range(cut+1):
                prefix += row[k] if k<len(row) else 0
                tails.append([Q(max(0,scale-prefix-deficit),scale),Q(scale-prefix,scale)])
            selected[n-M] = {"tails":tails,"mean":[Q(ml,scale),Q(mu,scale)]}
        if n==height:
            break
        rlo = row[0]
        rhi = min(scale,rlo+deficit)
        ml = max(0,2*ml-scale+(rlo*rlo)//scale)
        mu = 2*mu-scale+ceil_div(rhi*rhi,scale)
        # Within the next cone errors in the two independent child laws cost
        # <=2 times the preceding cone's l1 deficit. Rounding costs <= width.
        nxtlen = min(width-n-1,2*len(row)-2)
        # square_coefficients returns the first len(input) coefficients.
        padded = row+[0]*max(0,nxtlen+1-len(row))
        co = base["square_coefficients"](padded,slot,gmp)
        co[1] += co[0]
        row = [v//scale for v in co[1:1+nxtlen]]
        deficit = 2*deficit+nxtlen
    scaled = [Q(ml-scale,scale<<extra),Q(mu,scale<<extra)]
    return scaled,selected


def fixed(x, upper, places=13):
    return base["decimal_bound"](x,places,upper)


def interval(a, places=13):
    return [fixed(a[0],False,places),fixed(a[1],True,places)]


def param(N):
    return Q(1,5) + 1/N**2


def constant_intervals():
    p5,p239 = h50["atan_inverse"](5), h50["atan_inverse"](239)
    t=(Q(4,5)*(16*p5[0]-4*p239[1]), Q(4,5)*(16*p5[1]-4*p239[0]))
    # exp(2) from its positive Taylor series, bounding the residual by its
    # first term times a geometric series with ratio 2/(terms+2).
    terms=48
    partial=sum(Q(2**j,math.factorial(j)) for j in range(terms+1))
    rem=Q(2**(terms+1),math.factorial(terms+1))/(1-Q(2,terms+2))
    return t,(partial/2,(partial+rem)/2)


def residual(M, phase, nl, nu):
    t,c = constant_intervals()
    al = h50["log_rational"](nl)[0]
    ah = h50["log_rational"](nu)[1]
    return [M+phase-t[1]*nu-c[1]*ah,M+phase-t[0]*nl-c[0]*al]


def compare_scaled(x,phase):
    if x <= 0:
        return -1
    return x**phase.denominator * 2**phase.numerator - 1


def shape(M, phase, gmp):
    guess = predictor(M,phase)
    center = Q(round(guess*2**46),2**46)
    for ebits in (35,32,29,26,23,20):
        nl,nu=center-Q(1,2**ebits),center+Q(1,2**ebits)
        a,high_law=certificate(nl,M,gmp)
        b,low_law=certificate(nu,M,gmp)
        if compare_scaled(a[0],phase)>0 and compare_scaled(b[1],phase)<0:
            break
    else:
        raise ArithmeticError((M,phase,"failed to bracket exact phase",guess))
    # A rational secant candidate improves speed. Every new endpoint is
    # checked by exact integer powers; a candidate alone has no force.
    with localcontext() as context:
        context.prec=65
        tar=Q(Decimal(2)**(-Decimal(phase.numerator)/Decimal(phase.denominator)))
    left_value,right_value=sum(a)/2,sum(b)/2
    trial=nl+(nu-nl)*(left_value-tar)/(left_value-right_value)
    center=Q(round(trial*2**80),2**80)
    for fine_bits in (62,56,49):
        nnl,nnu=center-Q(1,2**fine_bits),center+Q(1,2**fine_bits)
        if not (nl < nnl < nnu < nu):
            continue
        aa,higher=certificate(nnl,M,gmp)
        bb,lower=certificate(nnu,M,gmp)
        if compare_scaled(aa[0],phase)>0 and compare_scaled(bb[1],phase)<0:
            nl,nu,a,b,high_law,low_law=nnl,nnu,aa,bb,higher,lower
            break
    rows={}
    for h in OFFSETS:
        lo,hi=low_law[h],high_law[h]
        rows[str(h)]={"mean":interval([lo["mean"][0],hi["mean"][1]]),
            "tails":[interval([x[0],y[1]]) for x,y in zip(lo["tails"],hi["tails"])]}
    return {"M":M,"theta":str(phase),"N_exact_bracket":[str(nl),str(nu)],
            "p_exact_bracket":[str(param(nu)),str(param(nl))],
            "scaled_F_at_N_low":interval(a,22),"scaled_F_at_N_high":interval(b,22),
            "residual":interval(residual(M,phase,nl,nu),20),"shape":rows}


def check(gmp):
    p=Q(21,100)
    law={0:1-p,2:p}
    m=3
    bounds,stat=certificate(Q(10),m,gmp,cut=5,extra=3,offsets=(0,))
    for n in range(m+4):
        if n==m:
            for k,(lo,hi) in enumerate(stat[0]["tails"]):
                assert lo<=sum(p for j,p in law.items() if j>k)<=hi
        if n==m+3:
            mu=sum(j*p for j,p in law.items())
            assert bounds[0]<=(mu-1)/8 and bounds[1]>=mu/8
            break
        nxt={}
        for i,x in law.items():
            for j,y in law.items():
                k=max(0,i+j-1)
                nxt[k]=nxt.get(k,0)+x*y
        law=nxt


def replay(source, gmp, sizes):
    """Verify a stored certificate with its exact N endpoints, without a predictor."""
    rows=json.loads(source.read_text(encoding="utf-8"))["rows"]
    for saved in rows:
        M=saved["M"]
        if sizes is not None and M not in sizes:
            continue
        phase=Q(saved["theta"])
        nl,nu=map(Q,saved["N_exact_bracket"])
        assert list(map(Q,saved["p_exact_bracket"]))==[param(nu),param(nl)]
        a,hi=certificate(nl,M,gmp)
        b,lo=certificate(nu,M,gmp)
        assert compare_scaled(a[0],phase)>0 and compare_scaled(b[1],phase)<0
        for name,v in [("scaled_F_at_N_low",a),("scaled_F_at_N_high",b),
                       ("residual",residual(M,phase,nl,nu))]:
            low,high=map(Q,saved[name])
            assert low<=v[0]<=v[1]<=high
        for h in OFFSETS:
            obs=saved["shape"][str(h)]
            x,y=map(Q,obs["mean"])
            assert x<=lo[h]["mean"][0]<=hi[h]["mean"][1]<=y
            for j,v in enumerate(obs["tails"]):
                x,y=map(Q,v)
                assert x<=lo[h]["tails"][j][0]<=hi[h]["tails"][j][1]<=y
        print("verified",M,phase,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--M",nargs="+",type=int)
    parser.add_argument("--theta",nargs="+",type=Q,default=list(map(Q,["0","1/4","1/2","3/4"])))
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out",type=Path)
    action.add_argument("--replay",type=Path)
    parser.add_argument("--gmp",action="store_true")
    args=parser.parse_args()
    gmp=None
    if args.gmp:
        gmp=runpy.run_path(str(ROOT/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not gmp.gmp:
            parser.error("GMP unavailable; omit --gmp")
    check(gmp)
    if args.replay:
        replay(args.replay,gmp,args.M)
        if gmp is not None:
            gmp.close()
        return
    result={"method":"Two rational N endpoints bracket the prescribed true phase by an exact integer-power comparison of free-energy bounds. All displayed intervals are outward rounded. shape[h].tails[k] encloses P(X_(M+h)>k) for every exact root in the bracket.","rows":[]}
    for m in args.M or [40,80,160,320,640]:
        if m<10: parser.error("--M must be at least 10")
        for ph in args.theta:
            if not 0<=ph<1: parser.error("theta must be in [0,1)")
            row=shape(m,ph,gmp)
            result["rows"].append(row)
            args.out.write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf-8")
            print(m,ph,row["shape"]["0"]["tails"][0],row["residual"],flush=True)
    if gmp is not None:
        gmp.close()


if __name__=="__main__":
    main()


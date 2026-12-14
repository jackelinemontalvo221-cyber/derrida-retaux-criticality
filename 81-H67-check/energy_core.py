"""Holomorphic energy of the true orbit on a fixed natural-radius disk.

Propagate a perturbation of the real trial law on the shrinking spatial cone.
A separate total variation estimate controls the true complex law outside
this cone and closes the infinite future via a weighted absolute moment.
"""
from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE.parent/"80-H66-check"/"analytic_integer.py"))
high = base["api"]["high"]
Product, ceilq = base["Product"], base["ceilq"]
up = high["cdiv"]

def grid_rows(left, right, m, k0, jmax):
    """Tilted atom envelope on a full cone and the left trial's cap atom."""
    engine = runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
    bits = m+k0+110
    unit = 1<<bits
    size = m+k0+2
    slot = up(2*bits+size.bit_length()+2,8)
    states=[]
    for s in (left,right):
        r,h,_,_=high["exact_initial"](s,m,unit)
        states.append([(r+[0]*size)[:size],sum(b-a for a,b in zip(r,h))])
    for n in range(m+jmax+1):
        r,_=states[0]
        h,err=states[1]
        cdf_delta=0
        bound=[]
        for i,(a,b) in enumerate(zip(r,h)):
            u=min(unit,cdf_delta+b+err)
            assert u>=0
            bound.append(up(u<<(i+144),unit))
            cdf_delta+=b-a
        K=m+k0-n
        cap=up((unit-sum(r[:K]))<<(K+144),unit)
        yield bound,cap
        if n<m+jmax:
            for state in states:
                a,e=state
                b=high["h"]["OLD"]["square_coefficients"](a,slot,engine)
                b[1]+=b[0]
                nxt=[v>>bits for v in b[1:]]
                state[:]=[nxt,2*e+len(nxt)]
    engine.close()

def horner_up(values,a,b):
    v=0
    for x in reversed(values):
        v=x+up(a*v,b)
    return v

def coarse(x):  # Fixed-denominator majorant; precision below clipping floor is unnecessary.
    return Q(ceilq(x*2**180),2**180)

def panel(phase, radius, cap=160, *, endpoints=None):
    m=2048; J=8; cut=120
    assert 0 < radius <= Q(1,8)
    S=1<<144
    if endpoints is None:
        rec=next(v for v in json.loads((HERE.parent/"80-H66-check"/"analytic-local-certificate.json").read_text()) if v["j"]==phase)
        endpoints=rec["start"],rec["end"]
    left,right=map(Q,endpoints)
    assert 2000 < left <= right
    # 8.12*radius is the true perturbation, and the center trial error
    # is below 9e-15 in the units of W from H61 and H67's derivative bound.
    assert Q(812,100)*radius+Q(9,10**15) < Q(83,10)*radius
    coeff=Q(83,10)*radius/left**3
    power=S
    v=[]
    for i in range(m+cap+2):
        assert i<11*m//10
        v.append(ceilq(coeff*(1+i/left)*power))
        power=up(power*left.numerator,left.numerator-2*left.denominator)
    prod=Product()
    d=e=Q(400,2**cap)
    max_d=max_e=Q(0)
    correction=Q(0)
    atoms=None
    for n,(r,pcap) in enumerate(grid_rows(left,right,m,cap,J)):
        K=m+cap-n
        prev=[0]+v[:-1]
        if n<=m:
            # The real reference is a probability measure, including its cap.
            b=1+2*Q(horner_up(v[:K],1,2),S)
            if n<m:
                tilted=[a+x+2*y for a,x,y in zip(r[:K],v[:K],prev)]
                tilted.append(pcap+2*v[K-1])
                two=Q(sum(tilted),S)
                three_half=Q(horner_up(tilted,3,4),S)
                # Both 2^(-Knext) and (3/2)^(-Knext) bound the ordinary
                # tail; (y-Knext)^+ costs at most twice the latter moments.
                nK=K-1
                f=min(two**2*Q(1,2**nK),three_half**2*Q(2,3)**nK)
                scaled=f*2**(m-n)
                d=coarse((b+d/2**(m-n+1))*d+scaled)
                e=coarse(e+scaled)
                max_d=max(max_d,d)
                max_e=max(max_e,e)
                if d>10 or e>10:
                    raise ArithmeticError(("tail leakage",phase,n,float(d),float(e),float(scaled)))
            else:
                total=b+d
                # |E X_M| <= cap times capped complex TV plus the uncapped excess.
                mean=cap*b+e
                if total>2:
                    raise ArithmeticError(("transition TV",phase,float(total)))
        if m-22<=n<=m:
            count=m+J+cut-n
            env=[up(a+x+2*y,1<<i) for i,(a,x,y) in enumerate(zip(r[:count],v,prev))]
            atoms=env if atoms is None else [min(a,b) for a,b in zip(atoms,env)]
        if m<=n<m+J:
            correction+=Q(atoms[0]**2,(S*S)<<(n-m+1))
        if n==m+J:
            # Defective mass is unnecessary; the true TV norm satisfies
            # ||mu_(j+1)|| <= ||mu_j||^2 by the positive transition map.
            norm=Q(horner_up(atoms[:cut],1,2),S)+total**(2**J)/2**cut
            assert norm<Q(1,2),(float(norm),float(total))
            break
        if atoms is not None:
            raw=prod.low(atoms,atoms);raw[1]+=raw[0]
            atoms=[up(x,S) for x in raw[1:]]
        if n<m:
            pv=prod.low(r[:len(v)],v);vv=prod.low(v,v)
            v=[up(2*p+2*x+y,2*S) for p,x,y in zip(pv[1:],vv,vv[1:])]
    prod.close()
    energy=mean+1+correction+Q(1,2**J)
    outward=lambda x,n: str(ceilq(x*10**n))+"e-"+str(n)
    return {"phase":phase,"s_interval":[str(left),str(right)],"radius":str(radius),
        "transition_TV_upper":outward(total,9),"terminal_negative_norm_upper":outward(norm,12),
        "mean_upper":outward(mean,6),"energy_upper":outward(energy,6),
        "scaled_TV_leak_upper":outward(max_d,32),"scaled_mean_leak_upper":outward(max_e,32)}

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["9/64","41/64"])
    p.add_argument("--radius",type=Q,default=Q(1,64))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    res=panel(a.phase,a.radius)
    a.out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print(json.dumps(res,indent=2))

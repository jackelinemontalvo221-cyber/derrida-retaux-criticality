"""Independently bound every finite convolution from both sides and replay phase signs."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
from math import factorial
import hashlib
import json
import runpy

HERE=Path(__file__).resolve().parent
h=runpy.run_path(str(HERE/"high.py"))
BASE=h["h"]["OLD"]
cdiv=BASE["ceil_div"]

def scalar_audit():
    from decimal import Decimal
    # Independent positive Taylor and atanh sums check rational bounds on e²
    # and log of representative exact radii; these bound the Decimal outputs.
    scale=1<<140
    y=Q(2)
    lo=sum(y**j/factorial(j) for j in range(150))
    hi=lo+y**150/factorial(150)/(1-y/151)
    a,b=h["elm"](y,"exp",scale)
    assert a/ Q(scale)<=lo<=hi<=b/Q(scale)
    s=Q(1017,1)
    la,lb=BASE["log_dyadic"](s.numerator,0,190)
    a,b=h["elm"](s,"ln",scale)
    assert a/Q(scale)<=la/Q(1<<190)<=lb/Q(1<<190)<=b/Q(scale)
    # Coefficient-based positivity and radius derivatives on the whole cone.
    z=Q(9,8); A=[]; B=[]
    for poly in h["coefficients"]:
        A.append(sum(abs(a)*z**i for i,a in enumerate(poly)))
        B.append(sum(i*abs(a)*z**(i-1) for i,a in enumerate(poly) if i))
    A[1]=Q(10);B[1]=Q(4)
    assert sum(A[i]/800**i for i in range(1,9))<Q(12514,10**6)
    assert sum((i*A[i]+z*B[i])/800**i for i in range(1,9))<Q(18168,10**6)
    assert sum(B[i]/800**i for i in range(1,9))<Q(5015,10**6)

def bounds(s,m,engine,extra=62):
    height=m+extra
    # Different depth and binary precision than the archived certificate.
    bits=height+96
    unit=1<<bits
    lower,upper,ml,mu=h["exact_initial"](s,m,unit)
    if len(lower)<height+1:
        pad=[0]*(height+1-len(lower));lower+=pad;upper+=pad
    lower,upper=lower[:height+1],upper[:height+1]
    slot=cdiv(2*bits+(height+1).bit_length()+2,8)
    for n in range(height):
        ml=2*ml-unit+lower[0]**2//unit
        mu=2*mu-unit+cdiv(upper[0]**2,unit)
        if n+1<height:
            lw=BASE["square_coefficients"](lower,slot,engine)
            up=BASE["square_coefficients"](upper,slot,engine)
            lw[1]+=lw[0];up[1]+=up[0]
            lower=[c//unit for c in lw[1:]]
            upper=[min(unit,cdiv(c,unit)) for c in up[1:]]
    return (Q(ml-unit,unit<<extra),Q(mu,unit<<extra))

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gmp',action='store_true')
    p.add_argument('--resume',action='store_true',help='reuse previously completed rows at identical rational endpoints')
    a=p.parse_args(); scalar_audit()
    res=json.loads(a.input.read_text(encoding="utf8"))
    assert res["profile_sha256"]==hashlib.sha256(h["profile"].read_bytes()).hexdigest()
    engine=None
    if a.gmp:
        engine=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not engine.gmp:p.error('GMP missing')
    prior=json.loads(a.out.read_text(encoding='utf8')) if a.resume and a.out.exists() else []
    out=[]
    for row in res['rows']:
        s0,s1=map(Q,row["s_lo_hi"]); m=row["M"]; t=Q(row["phase"])
        old=next((v for v in prior if v['M']==m and v['phase']==str(t) and v['s_lo_hi']==row['s_lo_hi']),None)
        if old is not None:
            out.append(old)
            continue
        a0=bounds(s0,m,engine); a1=bounds(s1,m,engine)
        assert 0<a0[0] and 0<a1[0] and a0[0]**t.denominator*2**t.numerator>1>a1[1]**t.denominator*2**t.numerator
        for j,(new,old) in enumerate(((a0,"scaled_F_at_s_low"),(a1,"scaled_F_at_s_high"))):
            lo,hi=map(Q,row[old]); assert max(lo,new[0])<=min(hi,new[1])
        out.append({"M":m,"phase":str(t),"s_lo_hi":row["s_lo_hi"],"scaled_F_at_s_low":h["h"]["show"](a0,21),"scaled_F_at_s_high":h["h"]["show"](a1,21)})
        a.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
        print("independent positive squares",m,t,flush=True)
    if engine:engine.close()

if __name__=="__main__":main()


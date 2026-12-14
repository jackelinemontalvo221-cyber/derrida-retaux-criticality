"""Outward energies for a finite high-order inner tail. Input coordinate s, time r=s+c log s."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
from decimal import Decimal,localcontext
import hashlib
import json
import math
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent
h=runpy.run_path(str(HERE/"inner.py"))
profile=HERE.parent/"76-H62-check"/"profile8.json"
coefficients=[[Q(x) for x in row] for row in json.loads(profile.read_text(encoding="utf-8"))["coefficients"]]
add,sub,mul,rat=h["add"],h["sub"],h["mul"],h["rat"]
rounded,elm,integrals=h["rounded"],h["elementary"],h["integrals"]
cdiv=h["cdiv"]
coeff=lambda s: (math.exp(2)-3)/2*math.log(s)

def exact_initial(s,m,scale,*,tilted_tails=False):
    S=scale<<32
    K=11*m//10
    assert 1<Q(K,s)<=Q(9,8)
    sph=[1/s**j for j in range(len(coefficients))]
    P=[]
    for j in range(max(map(len,coefficients))):
        coef=sum(row[j]*sph[i] for i,row in enumerate(coefficients) if i!=1 and j<len(row))
        P.append(rounded(coef,S))
    # All arguments of the two integrated Taylor sums are in [-1/4,2].
    t=Q(1)
    count=0
    while count<5 or 2*t*S>=1:
        count+=1
        t*=Q(2,count+5)
    aa,bb=integrals(Q(2),S,count)
    beta=sub(elm(2,"exp",S),(3*S,3*S))
    slope=sub((5*S,5*S),beta)
    fac=elm(2/s,"exp",S)
    power=(S,S)
    tails=[]
    previous_tilt=None
    for k in range(K):
        z=Q(k,s); w=1-z
        val=(0,0)
        for cj in reversed(P): val=add(rat(val,z),cj)
        _,bz=integrals(2*w,S,count)
        g=sub(rat(slope,z),rat(sub(add(rat(aa,z),rat(bz,w*w)),bb),Q(4,5)))
        val=add(val,rat(add((4*S,4*S),g),1/s))
        val=rat(mul(power,val,S),4/s**2)
        assert val[0]>0
        if previous_tilt is None:
            assert val[1]<S
        else:
            assert 2*previous_tilt[0]>val[1]
        previous_tilt=val
        den=1<<32 if tilted_tails else 1<<(k+32)
        tails.append((val[0]//den,cdiv(val[1],den)))
        power=mul(power,fac,S)
    if tilted_tails:
        return tails
    at=[sub(prev,current) for prev,current in zip([(scale,scale)]+tails,tails+[(0,0)])]
    assert min(b for _,b in at)>=0
    # The tilted comparisons above prove ordinary-tail monotonicity even where
    # division by 2**k rounds the lower mass endpoint down to zero.
    low=[max(0,a) for a,b in at]
    up=[b for a,b in at]
    return low,up,sum(a for a,b in tails),sum(b for a,b in tails)

def bound(s,m,engine):
    height=m+56
    bits=height+80
    scale=1<<bits
    row,upper,lo,hi=exact_initial(s,m,scale)
    error=sum(b-a for a,b in zip(row,upper))
    if len(row)<height+1:row+=[0]*(height+1-len(row))
    row=row[:height+1]
    slot=cdiv(2*bits+(height+1).bit_length()+2,8)
    for n in range(height):
        rlo=row[0];rhi=min(scale,rlo+error)
        lo=max(0,2*lo-scale+rlo*rlo//scale)
        hi=2*hi-scale+cdiv(rhi*rhi,scale)
        if n+1<height:
            sq=h["OLD"]["square_coefficients"](row,slot,engine)
            sq[1]+=sq[0]
            row=[v//scale for v in sq[1:]]
            error=2*error+len(row)
    return (Q(lo-scale,scale<<56),Q(hi,scale<<56))

def float_read(s,m):
    cap=11*m//10
    k=np.arange(cap,dtype=float)
    z=k/s
    u=[0.]*max(map(len,coefficients))
    for j,row in enumerate(coefficients):
        for i,a in enumerate(row):
            u[i]+=float(a)*s**(-j)
    T=4/s**2*np.exp(2*z)*np.polynomial.polynomial.polyval(z,u)
    phi=np.r_[1-T[0],2*T[:-1]-T[1:],2*T[-1]]
    tilt=1.5
    row=phi*np.power(tilt/2,np.arange(len(phi),dtype=float))
    weights=np.power(tilt,-np.arange(cap+1,dtype=float))
    for n in range(m):
        sq=np.convolve(row,row)
        pos=sq[2:cap-n+1]/tilt
        row=np.r_[1.-np.dot(pos,weights[1:len(pos)+1]),pos]
    row*=weights[:len(row)]
    val=np.dot(np.arange(len(row)),row)-1.
    for j in range(39):
        val+=2.**(-j-1)*row[0]**2
        sq=np.convolve(row[:41-j],row[:41-j])
        sq[1]+=sq[0]
        row=sq[1:41-j]
    return float(val)

def predict(m,t):
    s=m+7-coeff(m)
    prev=None
    for it in range(14):
        val=-math.log2(max(1.e-12,float_read(s,m)))-float(t)
        if abs(val)<2e-12:break
        step=(s-prev)*val/(val-old) if prev is not None and val!=old else val
        prev,old=s,val
        s-=min(2.,max(-2.,step))
    return s

def real_time(s):
    scale=1<<140
    c=rat(sub(elm(2,"exp",scale),(3*scale,3*scale)),Q(1,2))
    a,b=mul(c,elm(s,"ln",scale),scale)
    return s+Q(a,scale),s+Q(b,scale)

def certify(m,t,engine):
    est=predict(m,t)
    mid=Q(round(est*2**42),2**42)
    for p in [34,30,26,22]:
        l,r=mid-Q(1,2**p),mid+Q(1,2**p)
        fl,fr=bound(l,m,engine),bound(r,m,engine)
        if fl[0]>0 and fr[1]>0 and fl[0]**t.denominator*2**t.numerator>1>fr[1]**t.denominator*2**t.numerator: break
    else: raise ArithmeticError((m,t,est))
    # Outward width 2^-33 already suffices to resolve a 6e-9 sign.
    return {"M":m,"phase":str(t),"s_lo_hi":[str(l),str(r)],
        "r_minus_M":h["show"]((real_time(l)[0]-m,real_time(r)[1]-m),19),
        "scaled_F_at_s_low":h["show"](fl,20),"scaled_F_at_s_high":h["show"](fr,20)}

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--M",nargs="+",type=int,required=True)
    p.add_argument("--phase",nargs="+",type=Q,default=[Q(0),Q(1,2)])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--gmp",action="store_true")
    a=p.parse_args()
    eng=None
    if a.gmp:
        eng=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not eng.gmp:p.error("GMP unavailable")
    if a.replay:
        res=json.loads(a.out.read_text(encoding='utf-8'))
        assert res["profile_sha256"]==hashlib.sha256(profile.read_bytes()).hexdigest()
        for row in res["rows"]:
            m=row["M"]; phase=Q(row["phase"])
            if m not in a.M:continue
            l,r=map(Q,row["s_lo_hi"])
            lo,hi=bound(l,m,eng),bound(r,m,eng)
            assert h["show"](lo,20)==row["scaled_F_at_s_low"] and h["show"](hi,20)==row["scaled_F_at_s_high"]
            print("replayed",m,phase,flush=True)
        return
    res={"profile_sha256":hashlib.sha256(profile.read_bytes()).hexdigest(),"rows":[]}
    for m in a.M:
        for phase in a.phase:
            row=certify(m,phase,eng);res["rows"].append(row)
            a.out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
            print(m,phase,row["r_minus_M"],flush=True)
    if eng:eng.close()

if __name__=="__main__":main()


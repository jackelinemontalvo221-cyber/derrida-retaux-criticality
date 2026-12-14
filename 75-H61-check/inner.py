"""Outward calibrations of the H51 binary inner energy at a prescribed true phase."""
import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as Q
from math import ceil, exp, factorial, log, log2
from pathlib import Path
import json
import runpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = runpy.run_path(str(ROOT / "59-H47-check" / "verify.py"))
cdiv = OLD["ceil_div"]

def rounded(a, scale):
    return (a.numerator*scale//a.denominator,cdiv(a.numerator*scale,a.denominator))

def add(a,b): return (a[0]+b[0],a[1]+b[1])
def sub(a,b): return (a[0]-b[1],a[1]-b[0])
def rat(a,q):
    q=Q(q)
    lo,hi=sorted((a[0]*q.numerator,a[1]*q.numerator))
    return (lo//q.denominator,cdiv(hi,q.denominator))

def mul(a,b,scale):
    vals=[x*y for x in a for y in b]
    return (min(vals)//scale,cdiv(max(vals),scale))

def elementary(q, name, scale):
    """Decimal.exp and Decimal.ln are correctly rounded by libmpdec."""
    q=Q(q)
    values=[]
    for upward in (False,True):
        with localcontext() as ctx:
            ctx.prec=ceil(scale.bit_length()*.302)+18
            ctx.rounding=ROUND_CEILING if upward else ROUND_FLOOR
            arg=Decimal(q.numerator)/Decimal(q.denominator)
            value=getattr(arg,name)()
            ext=value.next_plus() if upward else value.next_minus()
            values.append(rounded(Q(ext),scale)[upward])
    return tuple(values)

def terms(scale):
    # term_j = 120 * 16^j / (j+5)!.  From the first omitted term the
    # remaining absolute tail is at most twice that term.
    t=Q(1)
    j=0
    while j<32 or 2*t*scale>=1:
        j+=1
        t*=Q(16,j+5)
    return j

def integrals(x,scale,count):
    assert abs(x)<=16
    n,d=x.numerator,x.denominator
    lo=hi=scale
    a0=a1=b0=b1=0
    for j in range(count):
        u=j+1
        m=u*(j+2)
        a0+=lo//u
        a1+=cdiv(hi,u)
        b0+=lo//m
        b1+=cdiv(hi,m)
        a,b=(lo,hi) if n>=0 else (hi,lo)
        lo=a*n//(d*(j+6))
        hi=cdiv(b*n,d*(j+6))
    return (a0-1,a1+1),(b0-1,b1+1)

def true_atoms(r,cap,bits):
    scale=1<<bits
    S=scale<<32
    assert r>=24 and Q(cap,r)<=8
    jmax=terms(S)
    a,b=integrals(Q(2),S,jmax)
    beta=sub(elementary(Q(2),"exp",S),(3*S,3*S))
    logfac=mul(beta,elementary(r,"ln",S),S)
    slope=sub((5*S,5*S),beta)
    step=elementary(2/r,"exp",S)
    power=(S,S)
    lower=[0]
    uppers=[0]
    for k in range(1,cap+1):
        z=k/r
        v=1-z
        _,bz=integrals(2*v,S,jmax)
        integ=sub(add(rat(a,z),rat(bz,v*v)),b)
        g=sub(rat(slope,z),rat(integ,Q(4,5)))
        corr=add((S,S),rat(add(rat(logfac,1+z),g),1/r))
        assert corr[0]>0
        power=mul(power,step,S)
        atom=mul(power,corr,S)
        norm=(1<<(32+k))*r.numerator**2
        coeff=4*r.denominator**2
        lower.append(atom[0]*coeff//norm)
        uppers.append(cdiv(atom[1]*coeff,norm))
    lower[0]=scale-sum(uppers)
    uppers[0]=scale-sum(lower[1:])
    assert lower[0]>=0
    return lower,uppers

def floating_r(r,m):
    cap=m+130
    k=np.arange(1,cap+1,dtype=float)
    z=k/r
    v=1-z
    u=2*v
    a=b=0.
    barray=np.zeros(len(k))
    t=1.
    vterm=np.ones(len(k))
    for j in range(44):
        a+=t/(j+1)
        b+=t/((j+1)*(j+2))
        barray+=vterm/((j+1)*(j+2))
        t*=2/(j+6)
        vterm*=u/(j+6)
    beta=exp(2)-3
    g=(5-beta)*z-.8*(z*a+v*v*barray-b)
    atoms=4/r**2*np.exp(2*z)*(1+(beta*(1+z)*log(r)+g)/r)
    tilt=1.5
    pos=np.power(tilt/2,k)*atoms
    weights=np.power(tilt,-np.arange(cap+1,dtype=float))
    row=np.r_[1.-np.dot(pos,weights[1:]),pos]
    for j in range(m):
        sq=np.convolve(row,row)
        pos=sq[2:cap-j+1]/tilt
        row=np.r_[1.-np.dot(pos,weights[1:len(pos)+1]),pos]
    row*=weights[:len(row)]
    mean=np.dot(np.arange(len(row)),row)
    val=mean-1.
    for j in range(39):
        val+=2.**(-j-1)*row[0]**2
        sq=np.convolve(row[:41-j],row[:41-j])
        sq[1]+=sq[0]
        row=sq[1:41-j]
    return float(val)

def predict(m,t):
    r=m+float(t)
    prev=None
    for _ in range(22):
        val = -log2(max(1e-12,floating_r(r,m)))-float(t)
        if abs(val)<1e-12: break
        dx=val*(r-prev)/(val-old) if prev is not None and val!=old else val
        prev,old=r,val
        r-=min(10,max(-10,dx))
    return r

def bound(r,m,gmp):
    height=m+67
    bits=height+105
    scale=1<<bits
    cap=m+150
    row,upper=true_atoms(r,cap,bits)
    ml=sum(k*p for k,p in enumerate(row))
    mh=sum(k*p for k,p in enumerate(upper))
    deficit=sum(y-x for x,y in zip(row,upper))
    width=height+1
    row=row[:width]
    slot=cdiv(2*bits+width.bit_length()+2,8)
    for j in range(height):
        low=row[0]
        high=min(low+deficit,scale)
        ml=max(0,2*ml-scale+(low*low)//scale)
        mh=2*mh-scale+cdiv(high*high,scale)
        if j+1<height:
            sq=OLD["square_coefficients"](row,slot,gmp)
            sq[1]+=sq[0]
            row=[x//scale for x in sq[1:]]
            deficit=2*deficit+len(row)
    # cap=M+150, cap/r<=8. For all j on support of H51, A_r(j)<=4 exp(2j/r).
    # Dropped first moment times 2^M <= 4 exp(16) (2cap+4) 2^-150.
    excess=Q(4*(1<<24)*(2*cap+4),1<<150)
    return Q(ml-scale,scale<<67),Q(mh,scale<<67)+excess

def show(a,n=19):
    return [OLD["decimal_bound"](x,n,j==1) for j,x in enumerate(a)]

def cmp(x,t): return x>0 and x**t.denominator*2**t.numerator>1
def certify(m,t,gmp):
    est=predict(m,t)
    mid=Q(round(est*2**48),2**48)
    for prec in (37,32,27):
        l,h=mid-Q(1,2**prec),mid+Q(1,2**prec)
        f,g=bound(l,m,gmp),bound(h,m,gmp)
        if cmp(f[0],t) and not cmp(g[1],t) and g[1]**t.denominator*2**t.numerator<1: break
    else: raise ArithmeticError((m,t,est,f,g))
    with localcontext() as ctx:
        ctx.prec=65
        target=Q(Decimal(2)**(-Decimal(t.numerator)/Decimal(t.denominator)))
    left,right=sum(f)/2,sum(g)/2
    mid2=Q(round((l+(h-l)*(left-target)/(left-right))*2**78),2**78)
    for prec in (57,51,46):
        a,b=mid2-Q(1,2**prec),mid2+Q(1,2**prec)
        if not l<a<b<h: continue
        fa,gb=bound(a,m,gmp),bound(b,m,gmp)
        if cmp(fa[0],t) and gb[1]>0 and gb[1]**t.denominator*2**t.numerator<1:
            l,h,f,g=a,b,fa,gb
            break
    return {"M":m,"phase":str(t),"r":[str(l),str(h)],"r_minus_M":show((l-m,h-m)),
            "energy_at_r_low":show(f,23),"energy_at_r_high":show(g,23)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--M",type=int,nargs="+",required=True)
    parser.add_argument("--phases",nargs="+",type=Q,default=[Q(0),Q(1,2)])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--gmp",action="store_true")
    args=parser.parse_args()
    gmp=None
    if args.gmp:
        gmp=runpy.run_path(str(ROOT/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not gmp.gmp: parser.error("GMP unavailable")
    data={"method":"Direct finite inner law, outward bounds on both target free energy parameter endpoints","rows":[]}
    for m in args.M:
        for t in args.phases:
            if not (0<=t<1 and m>=40): parser.error("Require 0<=phase<1, M>=40")
            row=certify(m,t,gmp)
            data["rows"].append(row)
            args.out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
            print(m,t,row["r_minus_M"],flush=True)
    if gmp: gmp.close()

if __name__=="__main__":
    main()


"""Independent local optimization by exact Bernstein subdivision on each M=2048 patch."""
from fractions import Fraction as Q
from pathlib import Path
from math import comb, prod
import json
import runpy


HERE=Path(__file__).resolve().parent
op=runpy.run_path(str(HERE/"envelope.py"))
box,point=op["Bounds"],op["point"]
log2=op["LOG2"]
exp_bounds=runpy.run_path(str(HERE.parent/"75-H61-check"/"check_inputs.py"))["exp_bounds"]
old=op["old"]


def exp_box(z):
    def bounds(x):
        if x<0: return bounds(-x).inv()
        return box(*exp_bounds(x,1<<135))
    return box(bounds(z.low).low,bounds(z.high).high)


def product_poly(roots):
    coef=[Q(1)]
    for root in roots:
        new=[Q(0)]*(len(coef)+1)
        for i,c in enumerate(coef):
            new[i]-=c*root
            new[i+1]+=c
        coef=new
    return coef


def split(B):
    left=[];right=[]
    while B:
        left.append(B[0]);right.append(B[-1])
        B=[(a+b)/2 for a,b in zip(B,B[1:])]
    return left,list(reversed(right))


def local(phase,rows,cert):
    one=Q(1)
    g=[rows[f"{phase}:{i}"] for i in range(19)]
    center=Q(g[0]["center"])
    assert all(Q(x["center"])==center for x in g)
    start,end=map(Q,(cert["start"],cert["end"]))
    assert start==center-Q(1,64) and end==center+Q(1,64)
    ts=[(Q(x["s"])-start)/(end-start) for x in g]
    dc=box(*map(Q,g[9]["r_minus_M"]))
    assert Q(g[9]["s"])==center and min(ts)==0 and max(ts)==1
    values=[];radii=[]
    for row in g:
        d=box(*map(Q,row["r_minus_M"]))
        W=box(*map(Q,row["proxy"]))*exp_box((d-dc)*log2)
        val=Q(round((W.low+W.high)*(1<<139)),1<<140)
        values.append(val)
        radii.append(max(val-W.low,W.high-val))
    denom=[]
    coef=[Q(0)]*len(g)
    for i,(x,v) in enumerate(zip(ts,values)):
        other=ts[:i]+ts[i+1:]
        de=prod(x-y for y in other)
        denom.append(de)
        for k,c in enumerate(product_poly(other)):coef[k]+=v*c/de

    assert Q(cert["radius"])==Q(1,8) and cert["norm_millionths_upper"]<162*10**6
    assert cert["error_times_1e28_upper"]<2*10**4
    # modulus of 2^(d(z)-dc) < 2 on all disks since |s-center|<=1/64+1/8
    # and |log(z/center)|<=|z-center|/(center-|z-center|), c<9/4, center>2000.
    assert Q(9,64)+Q(9,4)*Q(9,64)/(center-Q(9,64))<1
    rem=Q(0)
    for j in range(128):
        a,b=Q(j,128),Q(j+1,128)
        dist=[max(abs(a-x),abs(b-x)) for x in ts]
        w=prod(dist)
        analytic=324*((end-start)/Q(1,8))**19*w
        data=w*sum(rad/(d*abs(de)) for rad,d,de in zip(radii,dist,denom))
        rem=max(rem,analytic+data)
    degree=len(coef)-1
    bern=[sum(coef[k]*comb(i,k)/comb(degree,k) for k in range(i+1)) for i in range(degree+1)]
    # Dyadic rounding of Bernstein control points costs at most this much everywhere.
    bits=156
    bern=[Q(round(b*2**bits),2**bits) for b in bern]
    rem+=Q(1,2**(bits+1))
    assert min(bern)-rem>0 and max(bern)+rem<2
    boxes=[(Q(0),Q(1),bern)]
    greatest=phase=="9/64"
    e=Q(991,10**18)
    for _ in range(9):
        inc=max(max(B[0],B[-1]) for a,b,B in boxes) if greatest else min(min(B[0],B[-1]) for a,b,B in boxes)
        keep=[]
        for a,b,B in boxes:
            if greatest and max(B)+2*rem+4*e<inc:continue
            if not greatest and min(B)-2*rem-4*e>inc:continue
            left,right=split(B);mid=(a+b)/2
            keep.extend([(a,mid,left),(mid,b,right)])
        boxes=keep

    if greatest:
        W=box(max(max(B[0],B[-1]) for _,_,B in boxes)-rem,max(max(B) for _,_,B in boxes)+rem)
    else:
        W=box(min(min(B) for _,_,B in boxes)-rem,min(min(B[0],B[-1]) for _,_,B in boxes)+rem)
    assert 0<W.low<W.high<2
    f=point(0)-op["log_box"](W)/log2+box(-e,e)
    d0row=json.loads((HERE.parent/"75-H61-check"/"high-2048-tight.json").read_bytes())["rows"][0]
    assert d0row["phase"]=="0"
    E=128*10**10*Q(45,44)**9/Q(8*2048**8)+Q(45,44)**2/Q(10**29*2048)
    loss=Q(80,2**204)
    rad=box(*map(Q,d0row["r_minus_M"]))
    L=Q(d0row["scaled_F_at_s_low"][0]);U=Q(d0row["scaled_F_at_s_high"][1])+loss
    d0=box(rad.low-E+(L-1)/L,rad.high+E-(1-U))
    value=f-dc+d0
    # On any extremizer true theta(d) = [theta(d)-d+dc]+[d-dc].
    t=box(min(a for a,b,B in boxes),max(b for a,b,B in boxes))
    s=point(start)+point(end-start)*t
    beta=exp_box(point(2))-point(3)
    d=s+beta*op["log_box"](s)/point(2)-point(2048)
    position=f+d-dc
    def pretty(q):
        return [old["decimal_bound"](q.low,22,False),old["decimal_bound"](q.high,22,True)]
    return {"value":pretty(value),"phase_window":pretty(position),
            "unnormalized_value":pretty(f-dc),"proxy_error_upper":old["decimal_bound"](rem,29,True)}


if __name__=="__main__":
    rows=json.loads((HERE/"envelope-local2048.json").read_bytes())["rows"]
    result={r["j"]:local(r["j"],rows,r) for r in json.loads((HERE/"analytic-local-certificate.json").read_bytes())}
    print(json.dumps(result,indent=2))
    (HERE/"envelope-local-extrema.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

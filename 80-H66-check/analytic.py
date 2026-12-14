"""Positive majorants for complex s-disks about every real trial radius in an interval."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import json, math, runpy
import numpy as np

HERE = Path(__file__).resolve().parent
high = runpy.run_path(str(HERE.parent/"75-H61-check"/"high.py"))
square = high["h"]["OLD"]["square_coefficients"]
up = high["cdiv"]


def rounded_upper(x, bits):
    if not x:
        return 0.
    y=math.nextafter(float(F(x,1<<bits) if bits>=0 else x<<-bits),math.inf)
    a,b=y.as_integer_ratio()
    assert (a<<max(0,bits))>=(x*b<<max(0,-bits))
    return y


def seed_check():
    # On |z|<=9/8, Re z>=0, the integral for g'' gives |g''|<32/5,
    # |g'(0)|<1. The segment from 0 to z lies in the same right half disk.
    z=F(9,8)
    h=F(1,1000)
    up1=4+z+F(16,5)*z**2
    up1_deriv=1+F(32,5)*z
    norms=[sum(abs(c)*3**j for j,c in enumerate(row)) for row in high['coefficients']]
    # A unit Cauchy circle for derivatives stays in |z|<3.
    tail=sum(norms[i]*h**i for i in range(2,len(norms)))
    poly=1+h*up1+tail
    h_deriv=h*up1+sum(i*norms[i]*h**i for i in range(2,len(norms)))
    z_deriv=h*up1_deriv+tail
    assert 4*(2*poly+h_deriv+z*z_deriv) < F(83,10)

def prepare(m,k,late,left,right):
    engine=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
    bits=m+k+110
    unit=1<<bits
    order=m+k+2
    slot=up(2*bits+order.bit_length()+2,8)
    states=[]
    for s in (left,right):
        row,upper,ml,mu=high["exact_initial"](s,m,unit)
        err=sum(b-a for a,b in zip(row,upper))
        row=(row+[0]*order)[:order]
        states.append([row,err,ml,mu])
    kernels=np.zeros((m+late,order))
    tails={}
    for n in range(m+late+1):
        lo,unknown,_,mu=states[0]
        hi,missing,_,_=states[1]
        if n<m+late:
            # CDF_right(i) - CDF_left(i-1), using global l1 rounding errors.
            delta=0
            vals=[]
            for j,(x,y) in enumerate(zip(lo,hi)):
                num=min(unit,max(0,delta+y+missing))
                vals.append(rounded_upper(num,bits-j))
                delta+=y-x
            kernels[n,:len(vals)]=vals
        if n==m:
            # E[(X-k)+]=E X-k+sum_{i<k}(k-i) p_i. Largest at left endpoint.
            exc=max(0,mu-k*unit+sum((k-i)*lo[i] for i in range(k))+k*unknown)
            tails['excess_at_M']=rounded_upper(exc,bits)
        if n==m+late:
            # E[2^-X] <= finite sum plus 2^-q for all omitted values.
            q=min(120,len(hi))
            small=up(sum(hi[i]<<(q-i) for i in range(q)),1<<q)+missing+up(unit,1<<q)
            tails['two_negative_moment']=rounded_upper(2*small,bits)
            break
        for state in states:
            row,err,ml,mu=state
            rhi=min(unit,row[0]+err)
            ml=max(0,2*ml-unit+row[0]**2//unit)
            mu=2*mu-unit+up(rhi*rhi,unit)
            sq=square(row,slot,engine)
            sq[1]+=sq[0]
            row=[x>>bits for x in sq[1:]]
            state[:]=[row,2*err+len(row),ml,mu]
    engine.close()
    return kernels,tails


def bound(kernel,tails,m,k,late,left,radius):
    seed_check()
    assert 11*m//10/(left-radius)<9/8 and left-radius>1000 and radius<=1.
    assert kernel.shape[1]<=2000
    # The factor 1+2^-36 bounds accumulated floating rounding in each
    # positive sum (fewer than 2000 positive products), also initial powers.
    ulp=1+2**-36
    s=left-radius
    z=np.arange(kernel.shape[1],dtype=float)/s
    v=8.3*radius/s**3*(1+z)*np.cumprod(np.r_[1.,np.full(len(z)-1,1/(1-2/s))])*ulp
    v[11*m//10:]=0.
    mean_error=None
    pzero=[]
    atom_bound=None
    for n in range(m+late):
        # A separate positive, ordinary-atom majorant retains the small
        # probabilities near zero at the last few generations.
        if n>=m-22:
            ncoeff=m+late-n+1
            powers=np.exp2(-np.arange(ncoeff,dtype=float))
            env=kernel[n,:ncoeff]*powers
            tails_v=v[:ncoeff]*powers
            new=(env+tails_v+np.r_[0.,tails_v[:-1]])*ulp+1e-290
            atom_bound=new if atom_bound is None else np.minimum(atom_bound,new)
        if n==m:
            mean_error=float(np.dot(v[:k],np.exp2(-np.arange(k,dtype=float))))*ulp
        if n>=m:pzero.append(float(atom_bound[0]))
        if atom_bound is not None:
            C=np.convolve(atom_bound,atom_bound)[:len(atom_bound)]
            C[1]+=C[0]
            atom_bound=C[1:]*ulp+1e-290
        if np.max(v)>1e145:
            if n<m:return {'radius':radius,'overflow_at':n}
            v=np.full(len(v)-1,np.inf)
            continue
        lin=np.convolve(kernel[n,:len(v)],v)[:len(v)]
        sq=np.convolve(v,v)[:len(v)]
        v=(lin[1:]+sq[:-1]+sq[1:]*.5)*ulp+1e-290
    # Analytic proxy scaled as 2^M F: E(X_M capped)-1 + sum 2^(-j-1) p0_j^2.
    # Use |p0| <= min(1,kernel[j,0]) + v0, true on each disk.
    if not all(math.isfinite(e) and e<1e148 for e in pzero):
        return {'radius':radius,'overflow_at':m+late}
    correction=sum(2**(-j-1)*e**2 for j,e in enumerate(pzero))
    norm=(k+1+mean_error+correction)*ulp
    moment=tails['two_negative_moment']
    remainder=(tails['excess_at_M']+2**(-late)*moment**2/4)*ulp
    return dict(radius=radius,norm=norm,mean_error=mean_error,pzero=pzero,uniform_error=remainder)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--left',type=F,default=F(8123,8));p.add_argument('--right',type=F,default=F(8131,8))
    p.add_argument('--M',type=int,default=1024);p.add_argument('--cap',type=int,default=160)
    p.add_argument('--late',type=int,default=7)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path)
    p.add_argument('--radii',nargs='+',type=float,default=[.0625,.125,.1875,.25,.375,.5,.75,1.])
    a=p.parse_args()
    if a.cache and a.cache.exists():
        saved=np.load(a.cache)
        assert str(saved['configuration'])==str((a.M,a.cap,a.late,a.left,a.right))
        rows=saved['rows'];tail=json.loads(str(saved['tail']))
    else:
        rows,tail=prepare(a.M,a.cap,a.late,a.left,a.right)
        if a.cache:np.savez_compressed(a.cache,rows=rows,tail=json.dumps(tail),configuration=str((a.M,a.cap,a.late,a.left,a.right)))
    assert tail['two_negative_moment']<1
    result={'M':a.M,'left':str(a.left),'right':str(a.right),'k':a.cap,'late':a.late,'stopping_errors':tail,
            'disks':[bound(rows,tail,a.M,a.cap,a.late,float(a.left),r) for r in a.radii]}
    a.out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

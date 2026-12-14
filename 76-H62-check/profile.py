"""Finite Taylor computations for binary DR inner profiles. Coefficients in z about 0.
Uses truncated spatial polynomials and arbitrary precision. The numerical output
is diagnostic; the analytic coefficient functions and residual theorem are in H62.
"""
import argparse
from math import comb, factorial
from pathlib import Path
import json
from decimal import Decimal as D, getcontext
from fractions import Fraction

def bernoulli(k):
    a=[Fraction(0)]*(k+1)
    for m in range(k+1):
        a[m]=Fraction(1,m+1)
        for j in range(m,0,-1): a[j-1]=j*(a[j-1]-a[j])
    return D(a[0].numerator)/D(a[0].denominator)


def fmt(x,digits):
    return format(x, f".{digits}g")

def calc(order,degree,prec):
    getcontext().prec=prec
    z0=D(0)
    def add(a,b):
        return [(a[i] if i<len(a) else z0)+(b[i] if i<len(b) else z0) for i in range(max(len(a),len(b)))]
    def scale(a,c):
        return [v*c for v in a]
    def mul(a,b,n):
        out=[z0]*(min(len(a)+len(b)-1,n+1))
        for i,v in enumerate(a):
            if i>=len(out): break
            for j,w in enumerate(b[:len(out)-i]):
                out[i+j]+=v*w
        return out
    def shift(a,delta):
        return [sum((a[i]*comb(i,d)*delta**(i-d) for i in range(d,len(a))),z0) for d in range(len(a))]
    def deriv(a,k=1):
        return [v*(factorial(i)//factorial(i-k)) for i,v in enumerate(a) if i>=k] or [z0]
    def prim(a):
        return [z0]+[v/(i+1) for i,v in enumerate(a)]
    def multiseries(a,b,n):
        return (mul(a,b,n)+[z0]*(n+1))[:n+1]
    def powser(a,p,n):
        v=[D(1)]+[z0]*n
        for _ in range(p):
            v=multiseries(v,a,n)
        return v
    def conv(p,v,t):
        if t==0:
            a=[z0]*min(len(p)+len(v),degree+1)
            for i,pi in enumerate(p):
                for j,vj in enumerate(v[:max(0,len(a)-i-1)]):
                    a[1+i+j]+=pi*vj/((i+j+1)*comb(i+j,j))
            return a
        if t==1: return scale(add(scale(p,v[0]),scale(v,p[0])),D('.5'))
        if t%2: return [z0]
        a=[z0]
        for l in range(t):
            b=t-1-l; v1=deriv(p,l); v2=deriv(v,b)
            a=add(a,scale(add(scale(v1,v2[0]),scale(v2,-v1[0])),comb(t-1,l)*(-1)**b))
        return scale(a,bernoulli(t)/factorial(t))
    c=(D(2).exp()-3)/2
    q=[D(1),D(-1)]
    for n in range(2,order+3):
        v=[z0]+q[1:]; logq=z0
        term=[D(1)]
        for j in range(1,n):
            term=multiseries(term,v,n-1); logq+=(-1)**(j-1)*term[n-1]/j
        q.append(-c*logq)
    inv=[D(1)]
    for n in range(1,len(q)):
        inv.append(-sum(q[i]*inv[n-i] for i in range(1,n+1)))
    ex=[D(2)**i/factorial(i) for i in range(order+3)]
    def shifted_coeff(a,d):
        return scale(deriv(a,d),D(1)/factorial(d))
    def exp_shift_coeff(a,d):
        res=[z0]
        for e in range(d+1):
            res=add(res,scale(shifted_coeff(a,e),ex[d-e]))
        return res
    def raw(P,n):
        C=[[z0] for _ in range(n)]
        for i,a in enumerate(P):
            for j,b in enumerate(P):
                for t in range(n-i-j):
                    C[i+j+t]=add(C[i+j+t],conv(a,b,t))
        rhs=[z0]
        for i,a in enumerate(P):
            rhs=add(rhs,exp_shift_coeff(a,n-i))
        rhs=add(rhs,scale(C[n-1],4))
        for i,a in enumerate(C):
            rhs=add(rhs,scale(exp_shift_coeff(a,n-1-i),-2))
        # Target q^{-2}e^{2z(1/q-1)} sum_i(h/q)^i P_i(z/q).
        target=[z0]*(degree+1)
        for i,a in enumerate(P):
            m=n-i
            powers=[powser([z0]+inv[1:],l,m) for l in range(m+1)]
            scale_power=powser(inv,i+2,m)
            for j,aj in enumerate(a):
                for l in range(min(m,degree-j)+1):
                    cf=sum(scale_power[b]*powers[l][m-b] for b in range(m+1))
                    target[j+l]+=aj*ex[l]*cf
                scale_power=multiseries(scale_power,inv,m)
        return add(rhs,scale(target,-1))[:degree+1]
    def evalat(a,z):
        return sum((aj*D(z)**j for j,aj in enumerate(a)),z0)
    gx1=[-96*D(-2)**i/factorial(i+5) for i in range(degree-1)]
    u1=prim(prim(shift(gx1,-1)));u1[0]=D(4);u1[1]=5-2*c
    P=[[D(1)],u1]
    for l in range(2,order+1):
        H=scale(raw(P,l+1),-1)
        vtarget=shift(deriv(H,2),1)
        v=[];prev=z0
        for j in range(degree-1):
            prev=(-(vtarget[j] if j<len(vtarget) else z0)-2*prev)/(j+l+4)
            v.append(prev)
        vb=shift(v,-1)
        u=prim(prim(vb))
        u[0]=(vb[0]-(l+1)*H[0]-H[1])/((l-1)*(l+2))
        u[1]=l*u[0]+H[0]
        P.append(u)
    checks={}
    for m in range(1,order+2):
        a=raw(P[:min(len(P),m)],m)
        B=D('1.15')
        checks[str(m)]=fmt(sum(abs(c)*B**j for j,c in enumerate(a)),9)
    return {'order':order,'spatial_degree':degree,'digits':prec,'basis':'ascending monomials in z=k/s, r=s+((e^2-3)/2)log s','coefficients':[[fmt(a,47) for a in p] for p in P],'polynomial_residual_1.15':checks,
            'u_at_0_1':[[fmt(p[0],18),fmt(evalat(p,1),18)] for p in P]}

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--order',type=int,default=6)
    cli.add_argument('--degree',type=int,default=36)
    cli.add_argument('--prec',type=int,default=68)
    cli.add_argument('--out',type=Path)
    a=cli.parse_args()
    if not 2<=a.order<=a.degree-2: cli.error('require 2 <= order <= degree-2')
    result=calc(a.order,a.degree,a.prec)
    if a.out: a.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result['u_at_0_1'],result['polynomial_residual_1.15'])


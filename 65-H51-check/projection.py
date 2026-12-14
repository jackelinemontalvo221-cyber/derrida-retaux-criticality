"""Evaluate the three-time projection of the analytically forced ODE on binary data."""
import json
from pathlib import Path
import numpy as np

v = 25/16
d = 1
m = 2


def A(t):
    return 4*v/(d*np.sin(t*np.sqrt(v))**2)


def b(t):
    return 2*np.sqrt(v)/np.tan(t*np.sqrt(v))


def J(t):
    return (1-t*b(t)/2)/v


def green(t,s):
    return (b(s)*J(t)-J(s)*b(t))/2


def predicted_projection(t1,t2,t3,order):
    x,w = np.polynomial.legendre.leggauss(order)
    def integrate(lo,hi,fn):
        t = (hi-lo)*x/2+(lo+hi)/2
        return (hi-lo)/2*float(w@fn(t))
    def source(t):
        s = t[:,None]*(1+x[None,:])/2
        v0 = -d*(m+1)/(12*A(t))*(t/2)*((A(s)**3*np.exp(-(t[:,None]-s)*b(s)))@w)
        return v0+(m+1)*b(t)*A(t)/2
    w1 = green(t3,t2)/green(t3,t1)
    w3 = green(t2,t1)/green(t3,t1)
    x1 = integrate(t1,t2,lambda u:(green(t2,u)-w3*green(t3,u))*source(u))
    x2 = integrate(t2,t3,lambda u:-w3*green(t3,u)*source(u))
    return w1,w3,x1+x2


if __name__=="__main__":
    rows=json.loads(Path(__file__).with_name("minima.json").read_text(encoding="utf-8"))
    for points in ((0.5,1,1.5),(1,1.5,2),(1.5,1.75,2)):
        a,b0,c=points
        w1,w3,target=predicted_projection(*points,128)
        comp=predicted_projection(*points,80)[2]
        assert abs(target-comp)<1e-8
        print(points,"target",target,"weights",w1,w3)
        for row in rows:
            by_t=row["outer_probes"]
            obs=lambda t:by_t[f"{t:.5f}"]["N_times_relative_error"]
            print(row["N"],obs(b0)-w1*obs(a)-w3*obs(c))

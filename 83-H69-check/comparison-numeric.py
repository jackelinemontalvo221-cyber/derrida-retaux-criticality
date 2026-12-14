"""Floating cross-check of C_mu and C_out using existing critical data and the ODE."""
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def critical_data():
    rows = {}
    for p in sorted(HERE.parent.glob("02-*/results/dd2*.npz")):
        data = np.load(p)
        values = []
        for n in (500, 1000, 2000, 3000, 6000):
            mu = data["mu1"][n]/(data["eps"][n]+data["q"][n])
            # Solve (H31.1) to its first ordinary correction for c=1/4.
            c = (mu-n/2+.75*math.log(n)-(1.125*math.log(n)+1.46875)/n)/(1-1.5/n)
            values.append([n,float(c),float(data["delta"][n])])
        rows[p.name] = values
    return rows


def universal_constant(order, cutoff):
    # Scale tau=sqrt(v)*t; this routine uses v=1 and zero entrance constant.
    x, weights = leggauss(order)
    def integrate(fun, lo, hi):
        ts = (lo+hi)/2+x*((hi-lo)/2)
        return float((hi-lo)/2*np.dot(weights,fun(ts)))
    pi, beta = math.pi, math.exp(2)-3
    a = pi/2
    def forcing(t):
        if t<=a:
            # w=t/s in the source integral. Map [1,infinity) to [0,1).
            def source(v):
                w = 1/(1-v)
                h = t/w
                return w**6*(h/np.sin(h))**6*np.exp(-2*(w-1)*h/np.tan(h))
            val = integrate(source,0,1)
            h = t
            return (-4*(math.sin(h)/h)**2*val
                    +12*(h/math.sin(h))**2*(h/math.tan(h)))/h**3
        h = pi-t
        # w=(pi-t)/(pi-s), with h/w strictly between h and pi.
        def source(w):
            y=h/w
            return w**4*(y/np.sin(y))**6*np.exp(2*(1-w)*y/np.tan(y))
        val = integrate(source,h/pi,1)
        return (-4*(math.sin(h)/h)**2*val-12*(h/math.sin(h))**2*h/math.tan(h))/h**3
    def y(t):
        return 1+(pi-t)/math.tan(t)
    def bp(t):
        return -2/math.sin(t)**2
    def b(t):
        return 2/math.tan(t)
    def corrected_left(t):
        return y(t)*(forcing(t)-1.5*(2*bp(t)/t-b(t)/t**2))
    def corrected_right(t):
        return y(t)*forcing(t)+beta/(pi-t)
    # For P=(3/2)b log(t), near 0, H-LP=-(11/15)t+O(t^3).
    left = -11*pi*cutoff/15+integrate(np.vectorize(corrected_left),cutoff,a)
    # The right-hand integrand is O(pi-t). Its unused integral is O(cutoff^2).
    right = integrate(np.vectorize(corrected_right),a,pi-cutoff)
    p = 1.5*b(a)*math.log(a)
    dp = 1.5*(bp(a)*math.log(a)+b(a)/a)
    dy = -1/math.tan(a)-(pi-a)/math.sin(a)**2
    return -p*dy+dp*y(a)+left+right-beta*math.log(pi-a)+beta/3


def compare():
    data = critical_data()
    values = []
    for order in (64, 72, 96, 112, 128):
        raw = [universal_constant(order, h) for h in (.032, .016, .008)]
        # Leading cutoff error is quadratic (analytic endpoint remainders).
        ext = [(4*right-left)/3 for left,right in zip(raw,raw[1:])]
        values.append({"order":order,"cutoffs":[.032,.016,.008],
                       "integrals":raw,"extrapolations":ext})
    c_mu = 1.62465
    root_v = 1.25
    beta = math.exp(2)-3
    c_in = 2.75-4*c_mu
    # Homogeneous b has opposite residues at the two ends.
    universal = float(np.median([row["extrapolations"][1] for row in values]))
    c_out = universal-c_in+(3+beta)*math.log(root_v)
    d0 = 6.921966974700187
    return {"method":"floating cross-check only","critical_data":data,
            "universal_unit_scale":values,"K_estimate":universal,
            "C_mu_estimate":c_mu, "C_in":c_in,"C_out":c_out,
            "R_limit_estimate":-c_out/2-d0}


if __name__ == "__main__":
    result=compare()
    (HERE/"comparison-numeric.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k!='critical_data'},indent=2))

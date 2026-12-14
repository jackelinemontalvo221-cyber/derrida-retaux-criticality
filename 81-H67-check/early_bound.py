"""Rational bounds for the complex seed at an integer depth u >= 2048."""
import json
from fractions import Fraction as Q
from pathlib import Path


def compute():
    here = Path(__file__).resolve().parent
    profile = json.loads((here.parent/"76-H62-check"/"profile8.json").read_bytes())
    norms = [sum(abs(Q(a))*3**k for k,a in enumerate(row))
             for row in profile["coefficients"]]
    h, Z, b = Q(1,2000), Q(9,8), Q(1,100)
    cmax = Q(9,4)
    E = 128*10**10*Q(45,44)**9/(8*2048**8)+Q(45,44)**2/(10**29*2048)
    assert E<Q(1,10**15)
    u1 = 4+Z+Q(16,5)*Z**2
    u1z = 1+Q(32,5)*Z
    tail = sum(norms[i]*h**i for i in range(2,9))
    p = h*u1+tail
    ph = h*u1+sum(i*norms[i]*h**i for i in range(2,9))
    pz = h*u1z+tail
    dmin = 4*(2*(1-p)-ph-Z*pz)/(1+cmax*h)
    dmax = 4*(2*(1+p)+ph+Z*pz)
    # The reference weight changes by at most exp(7*h*(b+E)).
    y=7*h*(b+E)
    low,high=Q(79,10),Q(809,100)
    assert dmin*(1-y)*(1-2*E/b)>low
    assert dmax/(1-y)*(1+2*E/b)<high
    # In a convolution of total index n=k or k+1, 1+i/s and
    # 1+(n-i)/s have maximal product at the midpoint.
    factors = (1+Z**2/(4*(1+Z)))*(1+h/2)**2
    # Factor for comparing exp(2n/s) to exp(2k/s') where s'<s.
    shifts = 1+Q(1,2)/(1-2*h)
    qconst = (high**2/low)*(Z+2*h)*factors*shifts*Q(45,44)**2
    assert qconst<19
    radius=Q(1,8)
    gain=1/(1-19*(b+2*radius)/2048)
    assert gain<Q(1003,1000) and high*gain<Q(812,100)
    alpha=1/(2*(1-2*h))
    ordinary_sum=1/(1-alpha)+h*alpha/(1-alpha)**2
    seed=Q(812,100)*radius
    assert 2*seed*ordinary_sum*Q(45,44)**3<5
    # exp(2Z)<16 and floor(1.1u)<(11/10)u.
    assert 3*seed*Q(11,10)*(1+Z)*16*Q(45,44)**3/2048**2<1
    assert 5*Q(1,2*2048**2)+Q(1,2**2048)<Q(1,2)
    assert Q(720,2**204)<1
    return {"M_min":2048,"cone":"floor(11u/10)","secant_step":str(b),
            "secant_weight_factors":[str(low),str(high)],
            "one_step_bilinear_constant":19,"disk_radius":str(radius),
            "complex_seed_factor":"8.12","scaled_total_variation_constant":720,
            "scaled_analytic_mean_deficit_constant":180}


if __name__=="__main__":
    print(json.dumps(compute(),indent=2))

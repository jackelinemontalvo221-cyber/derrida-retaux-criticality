"""Independent moment arithmetic and finite-generation diagnostics for H31."""

from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from math import comb, factorial
from pathlib import Path


def mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i + j] += x * y
    return out


def derivative(p):
    return [i * p[i] for i in range(1, len(p))]


def against(p, moments):
    return sum(x * moments[i] for i, x in enumerate(p) if x)


def convolution_moments(p, q):
    return [sum(comb(k, j) * p[j] * q[k-j] for j in range(k+1))
            for k in range(4)]


def check_integrals(m, special_integral):
    c = F(m+1, 12*(m-1))
    z3 = [F(1), F(3, 2), F(3, 4), F(1, 8)]
    moments = [-3*c/2, -c, -4*c*special_integral, c*(-12+24*special_integral)]
    f0, f1, f2, f3 = -5*c/2, 19*c/4, -21*c/2, 109*c/4
    a0 = -(1+15*c)/2
    p = [F(1, 2), -(F(3, 4)+3*c/2)]
    q = [F(1, 2), 0, -F(1, 8)]
    h = [c-6*c*c, c/4+3*c*c]
    wp, wq = mul(z3, p), mul(z3, q)
    exponential = [factorial(i) for i in range(5)]
    geom = (a0*against(z3, moments) - wp[0]*f0 - against(derivative(wp), moments)
            - wq[0]*f1 + wq[1]*f0 + against(derivative(derivative(wq)), moments)
            + against(mul(z3, h), exponential))
    ef = convolution_moments(exponential, moments)
    eef = convolution_moments(exponential, ef)
    hstar = [x-2*y+z for x,y,z in zip(moments, ef, eef)]
    fh = convolution_moments(moments, hstar)
    mixed = against(z3, [9*c*x-3*c*y+z/2 for x,y,z in zip(ef, eef, fh)])
    edge0 = geom+mixed
    defect0 = a0*f0+p[0]*f1+q[0]*f2+h[0]
    defect1 = (a0*f1+p[1]*f1+p[0]*f2+q[0]*f3+h[1]-h[0]
               +9*c*f0+f0*f0/2)
    edge1 = -defect0-2*edge0+f2/2
    edge2 = -defect1+F(5,2)*defect0+5*edge0+f3
    assert (edge0, edge1, edge2) == (
        (37*c-51*c*c)/8, -111*c/8, (377*c+425*c*c)/8)
    for phase in [F(0), F(7,13), -F(2,3)]:
        mean_step = edge0+f0-c+c/(2*(m-1))
        mean_constant = 18*c*c-6*c*phase-4*mean_step+3*c/2
        q4 = edge0+(f1-f0)/(m-1)
        q4_constant = -16*mean_constant+48*phase**2-48*f0*phase+16*q4
        constant = (280+47*(48*c)-60*(-16*phase+8*f0)+20*q4_constant
                    -9*(-648*c*c-288*c*phase)+2*(432*c*c))
        assert constant == (960*phase**2+(960+6912*c)*phase
                            +280+4416*c+8496*c*c)
        intrinsic = (constant+192*mean_constant-960*phase**2
                     -320*(3+18*c)*phase)/64
        assert intrinsic == F(35,8)+63*c+F(909,4)*c*c


def archive_diagnostics(path, m):
    import numpy as np

    getcontext().prec = 55
    d, c = D(m-1), D(m+1)/(12*(m-1))
    with np.load(path, allow_pickle=False) as archive:
        q, eps, mu1 = (archive[key] for key in ("q", "eps", "mu1"))

    def prob(n):
        return D.from_float(float(q[n]))

    def zero(n):
        return 1-prob(n)

    def one(n):
        return (zero(n+1)-zero(n)**m)/zero(n)**(m-1)

    def two(n):
        return (one(n+1)-d/2*zero(n)**(m-2)*one(n)**2)/zero(n)**(m-1)

    def three(n):
        r, u = zero(n), one(n)
        return (two(n+1)-d*r**(m-2)*u*two(n)
                -d*(m-2)/6*r**(m-3)*u**3)/r**(m-1)

    for n in (400, 800, 1600):
        b = D.from_float(float(eps[n]))+prob(n)
        a = b/D.from_float(float(mu1[n]))
        diff = (three(n)-2*(1-a)*two(n)+(1-a)**2*one(n))/b
        first = (one(n)/b-a+5*c*a*a/2)/a**3
        second = (diff+21*c*a**4/2)/a**5
        curvature = (d*d*(prob(n+2)-2*prob(n+1)+prob(n))
                     -D(3)*a**4/2+(3+18*c)*a**5)/a**6
        print(f"m={m} n={n}: {first:.6f} {second:.6f} {curvature:.6f}")


if __name__ == "__main__":
    # The special integral cancels identically from the returned coefficients.
    for branching in range(2, 42):
        for symbolic_value in (F(0), F(1), F(5,17)):
            check_integrals(branching, symbolic_value)
    print("Exact moment and curvature checks passed.")
    results = Path(__file__).resolve().parents[1] / "02-数值实验" / "results"
    archive_diagnostics(results / "dd2_n6000_cK40.npz", 2)
    archive_diagnostics(results / "tp3_n10000_cK20.npz", 3)

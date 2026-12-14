"""Independent Euler--Maclaurin/Laplace evaluation of the sixth-source integral."""

from fractions import Fraction as Q
from math import comb, factorial
from pathlib import Path
from runpy import run_path


class Jet:
    """Exact rational series with a-degree <= 5, t-degree <= 7."""

    def __init__(self, values):
        if isinstance(values, Jet):
            self.terms = values.terms
        elif isinstance(values, dict):
            self.terms = {k: Q(v) for k, v in values.items() if v}
        else:
            self.terms = {(0, 0): Q(values)} if values else {}

    def __add__(self, other):
        result = self.terms.copy()
        for key, value in Jet(other).terms.items():
            result[key] = result.get(key, 0) + value
        return Jet(result)

    __radd__ = __add__

    def __neg__(self):
        return Jet({k: -v for k, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-Jet(other))

    def __rsub__(self, other):
        return Jet(other) + (-self)

    def __mul__(self, other):
        result = {}
        for (i, j), v in self.terms.items():
            for (k, l), w in Jet(other).terms.items():
                if i+k <= 5 and j+l <= 7:
                    key = i+k, j+l
                    result[key] = result.get(key, 0) + v*w
        return Jet(result)

    __rmul__ = __mul__

    def __pow__(self, exponent):
        result = Jet(1)
        for _ in range(exponent):
            result = result * self
        return result

    def inverse(self):
        constant = self.terms[0,0]
        error = 1-self*(1/constant)
        result = term = Jet(1)
        for _ in range(12):
            term = term * error
            if not term.terms:
                break
            result += term
        return result*(1/constant)

    def __truediv__(self, other):
        return self*Jet(other).inverse()

    def __rtruediv__(self, other):
        return Jet(other)*self.inverse()


def numerator_moments(m, profile_moments, derivatives):
    """Transform the exact one-step defect. The leading t^2 is removed last."""
    depth = len(profile_moments)
    a, t = Jet({(1,0): 1}), Jet({(0,1): 1})
    x = a/(m-1-a)
    raw = [comb(m,j)*x**(j-1) for j in range(1,min(m,6)+1)]
    weights = [r/sum(raw) for r in raw]
    arity = sum(j*w for j,w in enumerate(weights, 1))
    first = a + sum(row[0]*a**j for j,row in enumerate(derivatives, 2))
    den = 1 - first*weights[0]
    rho = den/(arity-a)
    zinv = 1-a*t
    geom = 1/(1-t)
    log_z_over_a = sum(a**j*t**(j+1)/Q(j+1) for j in range(6))

    def transformed(ratio):
        s, sigma = a*ratio, log_z_over_a/ratio
        result = Jet(0)
        for i, (row, edge) in enumerate(zip(profile_moments, derivatives), 2):
            integral = sum(v*sigma**j/factorial(j) for j,v in enumerate(row))
            result += s**(i-1)*integral + s**i*edge[0]/2
            if i+1 <= 5:
                result -= s**(i+1)*(edge[1]+sigma*edge[0])/12
            if i+3 <= 5:
                third = sum(comb(3,j)*sigma**j*edge[3-j] for j in range(4))
                result += s**(i+3)*third/720
        return result

    old, new = transformed(Jet(1)), transformed(rho)
    p = geom + (1-geom)**2*old/zinv
    prob_step = zinv*sum(w*p**j for j,w in enumerate(weights,1))-weights[0]*first
    residual = zinv*(rho-t)**2*(prob_step/den-rho/(rho-t)) - t**2*new
    leading = depth+2
    assert all(i >= leading and k >= 2 for (i,k) in residual.terms)
    return [factorial(k)*residual.terms.get((leading,k+2),0) for k in range(6)]


def weight_integral(moments, order):
    return sum(Q(comb(order,j),2**j)*moments[j] for j in range(order+1))


def propagated_moments(source, edge, resonance, free):
    # (1+y/2)F'+(resonance+1)F/2 = -source.
    result = []
    for j, moment in enumerate(source):
        rhs = 2*((j*result[-1] if j else edge)-moment)
        if j == resonance:
            assert rhs == 0
            result.append(free)
        else:
            result.append(rhs/(resonance-j))
    return result


def sixth_integral(m, free):
    c = Q(m+1, 12*(m-1))
    f = [-5*c/2, 19*c/4, -21*c/2, 109*c/4]
    # f is forced by +c exp(-y); g, h are forced by -S4, -S5.
    fm = propagated_moments([-c*factorial(j) for j in range(6)], f[0], 2, free[0])
    s4 = numerator_moments(m, [fm], [f])
    g = [weight_integral(s4,3), -69*c/8]
    assert g[0] == (37*c-51*c*c)/8
    gm = propagated_moments(s4, g[0], 3, free[1])
    s5 = numerator_moments(m, [fm,gm], [f,g])
    h0 = weight_integral(s5,4)
    assert h0 == -291*c/80+147*c*c/16-837*c**3/40
    # From H34: h'(0) = -S5(0) - 5 h(0)/2.
    h = [h0, -(437*c/480-1365*c*c/32+6423*c**3/80) - 5*h0/2]
    hm = propagated_moments(s5, h0, 4, free[2])
    s6 = numerator_moments(m,[fm,gm,hm],[f,g,h])
    return weight_integral(s6,5)


if __name__ == "__main__":
    fourth_boundary = run_path(str(Path(__file__).with_name("moment.py")))["fourth_boundary"]
    # Set u=1/(m-1). Give (u, f2, g3, h4) the weights (1,1,2,3).
    # At a-degree i, coefficients of any transformed profile have weight <= i.
    # For j>=2 the normalized raw arity weight has the factors
    # a^(j-1) prod_{k=0}^{j-2}(1-ku) / (j! (1-au)^(j-1)), so the weight
    # is strictly less than i. The same strict gap holds for first, 1-zinv,
    # and rho-1. In the equality-weight part the two old/new transformed
    # profiles therefore coincide and the defect cancels. Its [a^i] has
    # weight <= i-1. This bounds the s4, s5, s6 moments by 2, 3, 4 in
    # turn and justifies the initial bound for every profile by induction.
    # A polynomial with weighted degree <=4 is uniquely specified on the
    # lower set below, by triangular interpolation in the tensor Newton basis.
    nodes = 0
    for i in range(5):
        m = i+2
        value = fourth_boundary(Q(m+1,12*(m-1)))
        for j in range(5-i):
            for k in range((4-i-j)//2+1):
                for l in range((4-i-j-2*k)//3+1):
                    assert sixth_integral(m, (Q(j), Q(k), Q(l))) == value
                    nodes += 1
    print(f"Verified the weight-four polynomial identity on all {nodes} Newton nodes.")
    for m in (2,3,4,5,8):
        value = fourth_boundary(Q(m+1,12*(m-1)))
        for free in [(Q(0),Q(0),Q(0)), (Q(-7,13),Q(17,4),Q(9,5))]:
            assert sixth_integral(m,free) == value
        print(f"m={m}: integral of (1+y/2)^5 S6(y) = {value}")

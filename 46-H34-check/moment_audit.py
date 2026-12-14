"""Compatibility of the conditional tilted moment recursion through order a**4."""

from fractions import Fraction as Q
from math import factorial, prod


A_ORDER = 4
T_ORDER = 6


class Polynomial:
    """Small exact coefficient ring Q[c,alpha,beta,h], with no degree cutoff."""

    zero_degree = (0, 0, 0, 0)

    def __init__(self, terms):
        if isinstance(terms, Polynomial):
            self.terms = terms.terms
        elif isinstance(terms, dict):
            self.terms = {k: Q(v) for k,v in terms.items() if v}
        else:
            self.terms = {self.zero_degree: Q(terms)} if terms else {}

    @classmethod
    def variable(cls, i):
        return cls({tuple(int(j==i) for j in range(4)): Q(1)})

    def __bool__(self):
        return bool(self.terms)

    def __eq__(self, other):
        return self.terms == Polynomial(other).terms

    def __add__(self, other):
        out = self.terms.copy()
        for k,v in Polynomial(other).terms.items():
            out[k] = out.get(k, 0)+v
        return Polynomial(out)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial({k:-v for k,v in self.terms.items()})

    def __sub__(self, other):
        return self + (-Polynomial(other))

    def __rsub__(self, other):
        return (-self)+other

    def __mul__(self, other):
        out = {}
        for k, v in self.terms.items():
            for j, w in Polynomial(other).terms.items():
                key = tuple(r+s for r,s in zip(k,j))
                out[key] = out.get(key,0)+v*w
        return Polynomial(out)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return self*Q(1,scalar)

    def __repr__(self):
        return repr(self.terms)


def add(*terms):
    result = {}
    for term in terms:
        for key, value in term.items():
            result[key] = result.get(key, 0) + value
    return {k: v for k, v in result.items() if v}


def scale(term, factor):
    return {k: v*factor for k, v in term.items() if v*factor}


def mul(x, y):
    result = {}
    for (i, r), coeff in x.items():
        for (j, t), value in y.items():
            if i+j <= A_ORDER and r+t <= T_ORDER:
                key = i+j, r+t
                result[key] = result.get(key, 0) + coeff*value
    return {k: v for k, v in result.items() if v}


ONE = {(0, 0): Q(1)}
A = {(1, 0): Q(1)}


def power(x, n):
    if n < 0:
        assert x.get((0, 0), 0) == 1 and all(t == 0 for i, t in x)
        u = add(ONE, scale(x, -1))
        inverse = ONE
        for _ in range(A_ORDER):
            inverse = add(ONE, mul(u, inverse))
        return power(inverse, -n)
    result = ONE
    for _ in range(n):
        result = mul(result, x)
    return result


def residual(reciprocal_d, first, moments):
    u = reciprocal_d
    # w_j / w_1 = [prod_{h=0}^{j-2}(1-h/d)/j!] [a/(1-a/d)]^(j-1).
    arity_ratios = [
        scale(power(mul(A, power(add(ONE, scale(A, -u)), -1)), j-1),
              Q(1, factorial(j))*prod(1-h*u for h in range(j-1)))
        for j in range(1, A_ORDER+2)
    ]
    w1 = power(add(*arity_ratios), -1)
    weights = [mul(v, w1) for v in arity_ratios]
    mean_arity = add(*(scale(weight, j) for j, weight in enumerate(weights, 1)))
    denominator = add(ONE, scale(mul(w1, first), -1))
    b_over_a = mul(denominator, power(add(mean_arity, scale(A, -1)), -1))
    # P(b, t*a/b) for P(a,t)=sum p_k exp(a t k).
    clock_powers = {e: power(b_over_a, e) for e in range(-T_ORDER, A_ORDER+1)}
    future = add(*(mul({(j, k): v}, clock_powers[j-k]) for (j, k), v in moments.items()))
    numerator = add(*(mul(weight, power(moments, j)) for j, weight in enumerate(weights, 1)))
    translate = {(i, i): Q((-1)**i, factorial(i)) for i in range(A_ORDER+1)}
    return add(mul(translate, numerator), scale(mul(w1, first), -1),
               scale(mul(denominator, future), -1))


def compatibility(reciprocal_d, h0, free_1=0, free_2=0):
    c = (1+2*reciprocal_d)/12
    first = {(1, 0): Q(1), (2, 0): -5*c/2, (3, 0): (37*c-51*c*c)/8,
             (4, 0): h0}
    moments = {(0, k): Q(1) for k in range(T_ORDER+1)}
    for j in (1, 2, 3):
        source = residual(reciprocal_d, first, moments)
        # chi(t)=(1-t)^2 exp(2t) turns the shape operator into a diagonal one.
        exp2 = {(0,k): Q(2**k,factorial(k)) for k in range(T_ORDER+1)}
        chi = mul({(0,0): Q(1), (0,1): Q(-2), (0,2): Q(1)}, exp2)
        projected = sum(chi.get((0,k), 0)*source.get((j+1,j+3-k), 0)
                        for k in range(j+4))
        for k in range(T_ORDER+1):
            constant = source.get((j+1, k), 0) + sum(
                moments.get((j, k-r), 0) for r in range(2, k+1))
            if k != j+3:
                moments[j, k] = -Q(2, j+3-k)*constant
            else:
                assert constant == projected
                if j == 3:
                    return constant
                assert constant == 0, (j,k,constant)
                moments[j, k] = (free_1, free_2)[j-1]
            if k < 2:
                assert moments[j, k] == 0


def moment_value(u, free_1=0, free_2=0):
    c0 = compatibility(u, Q(0), free_1, free_2)
    slope = compatibility(u, Q(1), free_1, free_2) - c0
    return -c0/slope, slope


if __name__ == "__main__":
    c, alpha, beta, h = (Polynomial.variable(i) for i in range(4))
    # This identity checks ALL branching numbers and both unconstrained moments.
    actual = compatibility((12*c-1)/2, h, alpha, beta)
    expected_h = -291*c/80 + 147*c*c/16 - 837*c*c*c/40
    assert actual == -Q(2,3)*(h-expected_h), actual
    print("Exact identity in Q[c,alpha,beta,h] verified; alpha and beta cancel.")
    print("h(0) = -291c/80 + 147c^2/16 - 837c^3/40.")
    for d, expected in [(1, Q(-339,512)), (2,Q(-43,96)), (3,Q(-5309,13824))]:
        assert moment_value(Q(1,d), Q(17,11), Q(-7,9)) == (expected, -Q(2,3))
    print("Binary, ternary and quaternary rational checks passed.")

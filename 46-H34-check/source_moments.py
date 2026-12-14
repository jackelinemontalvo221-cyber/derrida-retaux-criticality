"""Exact fifth-source moment calculation from the one-step generating function."""

from fractions import Fraction as Q
from math import comb, factorial


A_ORDER = 6


class Jet:
    """A rational jet with coefficient indices (a,t); t order is six."""

    def __init__(self, values):
        if isinstance(values, Jet):
            self.terms = values.terms
        elif isinstance(values, dict):
            self.terms = {k: v for k, v in values.items() if v}
        else:
            self.terms = {(0, 0): Q(values)} if values else {}

    def __add__(self, other):
        result = self.terms.copy()
        for k, v in Jet(other).terms.items():
            result[k] = result.get(k, 0) + v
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
        for (i, j), x in self.terms.items():
            for (k, l), y in Jet(other).terms.items():
                if i+k <= A_ORDER and j+l <= 6:
                    index = (i+k, j+l)
                    result[index] = result.get(index, 0) + x*y
        return Jet(result)

    __rmul__ = __mul__

    def __pow__(self, exponent):
        result = Jet(1)
        for _ in range(exponent):
            result = result*self
        return result

    def inverse(self):
        constant = self.terms[(0, 0)]
        residual = 1 - self*(1/constant)
        term, total = Jet(1), Jet(1)
        for _ in range(A_ORDER+6):
            term = term*residual
            if not term.terms:
                break
            total += term
        return total*(1/constant)

    def __truediv__(self, other):
        return self*Jet(other).inverse()

    def __rtruediv__(self, other):
        return Jet(other)*self.inverse()


def moment_convolution(f, g):
    return [sum(comb(k, j)*f[j]*g[k-j] for j in range(k+1)) for k in range(5)]


def input_moments(c, free_f2, free_g3):
    """ODE moment recurrences. Two resonant moments can be kept as free scalars."""
    f0, f1 = -5*c/2, 19*c/4
    g0, g1 = (37*c-51*c*c)/8, -69*c/8
    fm = [-3*c/2, -c, free_f2]
    for k in (3, 4):
        fm.append((2*c*factorial(k) + 2*k*fm[k-1])/(2-k))

    def fd(k):
        return -k*fm[k-1] if k else -f0

    def fdd(k):
        if k == 0:
            return -f1
        if k == 1:
            return f0
        return k*(k-1)*fm[k-2]

    exp = [Q(factorial(j)) for j in range(5)]
    ef = moment_convolution(exp, fm)
    eef = moment_convolution(exp, ef)
    h = [x-2*y+z for x, y, z in zip(fm, ef, eef)]
    fh = moment_convolution(fm, h)
    dm = []
    for k in range(5):
        dg = (-(1+15*c)*fm[k]/2 + fd(k)/2 - (Q(3,4)+3*c/2)*fd(k+1)
              + fdd(k)/2 - fdd(k+2)/8 + (c-6*c*c)*factorial(k)
              + (c/4+3*c*c)*factorial(k+1))
        dm.append(dg + 9*c*ef[k] - 3*c*eef[k] + fh[k]/2)

    gm = [(2*g0-2*dm[0])/3]
    for k in (1, 2):
        gm.append((2*k*gm[k-1]-2*dm[k])/(3-k))
    assert 3*gm[2] == dm[3]
    gm.extend([free_g3, 2*dm[4]-8*free_g3])
    return f0, f1, g0, g1, fm, gm


def fifth_source_edge(m, free_f2=Q(0), free_g3=Q(0)):
    """Apply the exact projected recursion and integrate (1+y/2)^4 D_5(y)."""
    d = m-1
    c = Q(m+1, 12*d)
    f0, f1, g0, g1, fm, gm = input_moments(c, free_f2, free_g3)
    a, t = Jet({(1, 0): Q(1)}), Jet({(0, 1): Q(1)})
    x = a/(d-a)
    coeff = [comb(m, j)*x**(j-1) for j in range(1, min(m, 5)+1)]
    denom = sum(coeff)
    weights = [vj/denom for vj in coeff]
    mean = sum(j*wj for j, wj in enumerate(weights, 1))
    first = a+f0*a**2+g0*a**3
    D = 1-weights[0]*first
    ratio = D/(mean-a)
    zinv, V = 1-a*t, 1/(1-t)
    logz_over_a = sum(a**i*t**(i+1)/Q(i+1) for i in range(5))

    def grid_mgf(scale_ratio):
        s = a*scale_ratio
        sigma = logz_over_a/scale_ratio
        F = sum(x*sigma**j/factorial(j) for j, x in enumerate(fm))
        G = sum(x*sigma**j/factorial(j) for j, x in enumerate(gm))
        return (s*F + s**2*(G+f0/2) + s**3*(g0/2-(f1+sigma*f0)/12)
                - s**4*(g1+sigma*g0)/12)

    ja, jb = grid_mgf(Jet(1)), grid_mgf(ratio)
    point_pgf = V+(1-V)**2*ja/zinv
    next_pgf = sum(wj*point_pgf**j for j, wj in enumerate(weights, 1))
    # Keep t^2 as a common factor and divide only after extracting coefficients.
    diff = (zinv*(ratio-t)**2/D
            * (zinv*next_pgf-weights[0]*first-D*ratio/(ratio-t))-t**2*jb)
    assert not any(i < 4 for i, k in diff.terms)
    assert not any(k < 2 for i, k in diff.terms)
    moments = [factorial(j)*diff.terms.get((4,j+2), 0) for j in range(5)]
    return sum(comb(4,j)*mj/2**j for j, mj in enumerate(moments))


def profile_jets(m):
    """Return derivatives f(0) through f''''(0), g(0) through g'''(0)."""
    c = Q(m+1, 12*(m-1))
    # Lists store derivatives, not Taylor coefficients.
    f = [-5*c/2]
    for j in range(4):
        f.append(c*(-1)**j - (j+3)*f[-1]/2)
    e = [Q((-1)**j) for j in range(5)]

    def conv(u, v):
        return [sum((u[h]*v[j-1-h] for h in range(j)), Q(0)) for j in range(3)]

    ef = conv(e, f)
    eef = conv(e, ef)
    h = [F-2*E+EE for F,E,EE in zip(f,ef,eef)]
    fh = conv(f,h)
    g = [(37*c-51*c*c)/8]
    for j in range(3):
        dg = (-(1+15*c)*f[j]/2 + f[j+1]/2 -(Q(3,4)+3*c/2)*j*f[j]
              + f[j+2]/2 - Q(j*(j-1),8)*f[j]
              +(c-6*c*c)*e[j]+(c/4+3*c*c)*j*e[j-1])
        dv = 9*c*ef[j]-3*c*eef[j]+fh[j]/2
        g.append(-(2+Q(j,2))*g[-1]-dg-dv)
    return f, g


def source_at_origin(m):
    """Independent evaluation of D_5(0), D_5'(0) using cells 1 through 3."""
    d = m-1
    f, g = profile_jets(m)
    a = Jet({(1,0): Q(1)})
    x = a/(d-a)
    coeff = [comb(m,j)*x**(j-1) for j in range(1,min(m,7)+1)]
    weights = [v/sum(coeff) for v in coeff] + [Jet(0)]*2
    mean = sum(j*w for j,w in enumerate(weights,1))

    def cells(scale):
        data = []
        for k in (1,2,3):
            y = scale*(k-1)
            Taylor_f = sum(u*y**j/factorial(j) for j,u in enumerate(f))
            Taylor_g = sum(u*y**j/factorial(j) for j,u in enumerate(g))
            data.append(scale**2*Taylor_f + scale**3*Taylor_g)
        return data

    K1,K2,K3 = cells(a)
    p1 = a+K1
    p2 = a*(1-a)+K2-2*a*K1
    p3 = a*(1-a)**2 + K3-2*a*K2 + (3*a**2-2*a)*K1
    w1,w2,w3 = weights[:3]
    D = 1-w1*p1
    b = a*D/(mean-a)
    target1,target2,_ = cells(b)
    first = (w1*p2+w2*p1**2)/D-b
    second = (w1*p3+2*w2*p1*p2+w3*p1**3)/D-b*(1-b)+2*b*first
    defect1, defect2 = first-target1, second-target2
    assert all(i >= 5 for i,j in defect1.terms)
    delta = defect2-defect1
    assert all(i >= 6 for i,j in delta.terms)
    return defect1.terms[5,0],delta.terms[6,0]


if __name__ == "__main__":
    # The a^4 coefficient has weighted degree <=4 in r=1/(m-1),
    # ∫ y²f, ∫ y³g (weights 1,1,2). The 5 x 5 x 3 grid proves the identity.
    checks = 0
    for m in range(2, 7):
        c = Q(m+1, 12*(m-1))
        predicted = -291*c/80 + 147*c**2/16 - 837*c**3/40
        for f2 in map(Q, (-2, -1, 0, 1, 2)):
            for g3 in map(Q, (-1, 0, 1)):
                assert fifth_source_edge(m, f2, g3) == predicted
                checks += 1
        print(f"m={m}: h(0)={predicted}")
    print(f"Fifth-source identity certified at all {checks} interpolation nodes.")
    for m in range(2, 9):
        c = Q(m+1, 12*(m-1))
        value = 437*c/480 - 1365*c**2/32 + 6423*c**3/80
        slope = -317*c/240 + 109*c**2 - 14871*c**3/80
        assert source_at_origin(m) == (value, slope)
    print("Independent cell 1 and cell 2 source values certified at seven nodes.")

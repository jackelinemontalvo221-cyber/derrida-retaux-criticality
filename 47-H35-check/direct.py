"""Check eighth order by the original zero-probability updates at two steps.

The 15 sample arities below certify a polynomial identity. Put u = 1/(m-1).
For fixed k the coefficient [a^i]p_k has u-degree at most i-1: this holds
for p_1 and is preserved by the cell recursion since the nonconstant
coefficients [a^i](w_j/w_1) have degree at most i-1. The geometric sum for
sigma adds at most i powers of u, as Delta^i kills this coefficient.
Consequently [a^i]sigma has degree at most 2i-1. The reciprocal of the mass
denominator 1-u*a+u*a*sigma has coefficient degrees at most 2i, giving
degree at most 2i-2 for [a^i]q and [a^i]A(k).

Binomial terms in r^(m-1) are polynomial in u because q is divisible by
u^2, and binom(1/u,j) has degree at infinity -1 for j>=1. The same applies
at the next step because 1-r1 is divisible by u. All nonconstant
coefficients in r1, the next A(1), and r2 thus still have u-degree at most
2i-2 (use r^(m-2)=r^(m-1)/r). The raw eighth curvature coefficient has
degree at most 14, so comparison of it to u^2*D8 at 15 arities suffices.
The clock and raw survival bounds at orders 5 and 6 are smaller. The free
edge coefficients first occur with a^5, a^6 and a^7, so dependence is
jointly affine through order eight. The four probes below fix this affine
polynomial coefficient by coefficient.
"""

from fractions import Fraction as Q
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from math import comb
from pathlib import Path
from runpy import run_path


# H34's truncated rational-series arithmetic; no change to the original module.
spec = spec_from_file_location("direct_jet", Path(__file__).resolve().parents[1]
                               / "46-H34-check" / "source_moments.py")
series = module_from_spec(spec)
spec.loader.exec_module(series)
series.A_ORDER = 8
Jet = series.Jet


def direct_constants(m, edge, edge_six=0, edge_seven=0):
    """Return b4, Q6 and D8 from the first nine conditional tilted lattice cells."""
    d = m - 1
    c = Q(m+1, 12*d)
    a = Jet({(1,0): Q(1)})
    first = (a - 5*c*a**2/2 + (37*c-51*c**2)*a**3/8
             + (-291*c/80+147*c**2/16-837*c**3/40)*a**4
             + edge*a**5 + edge_six*a**6 + edge_seven*a**7)
    # w_j/w_1 has order j-1, so arities above 9 do not enter in this series.
    x = a/(d-a)
    relative = [None]+[Q(comb(m,j),m)*x**(j-1) for j in range(1,min(9,m)+1)]
    w1 = 1/sum(relative[1:])
    mean_arity = w1*sum(j*term for j,term in enumerate(relative[1:],1))
    den = 1-w1*first
    scale_ratio = den/(mean_arity-a)
    new_a = a*scale_ratio
    new_powers = [new_a**j for j in range(9)]
    cells = [None,first]

    @cache
    def convolution(count, total):
        if count == 1:
            return cells[total]
        return sum(cells[j]*convolution(count-1,total-j)
                   for j in range(1,total-count+2))

    # From D p_k(b) = [z^(k+1)] W(p_a(z)); isolate the single positive input.
    for k in range(1,9):
        next_cell = sum(value*new_powers[j] for (j,_),value in cells[k].terms.items())
        lower_cells = sum(relative[j]*convolution(j,k+1)
                          for j in range(2,min(k+1,m)+1))
        cells.append((den/w1)*next_cell-lower_cells)

    # [a^j]p_k has degree <= j-1 in k-1. Its geometric weighted sum can
    # therefore be evaluated exactly from the finite differences at cell 1.
    diffs = cells[1:]
    sigma = Jet(0)
    for order in range(9):
        assert all(j >= order+1 for term in diffs for (j,_) in term.terms)
        sigma += diffs[0]/d**(order+1)
        diffs = [right-left for left,right in zip(diffs,diffs[1:])]

    mass = a/(d-a+a*sigma)
    q = mass*sigma
    r = 1-q
    a1, a2 = mass*cells[1], mass*cells[2]
    r1 = r**m+r**d*a1
    new_a1 = r**d*a2+Q(d,2)*r**(m-2)*a1**2
    r2 = r1**m+r1**d*new_a1
    curvature = d**2*(-r2+2*r1-r)
    survival = d**2*q
    coeffs = curvature.terms
    assert not any(j < 4 for j,_ in coeffs)
    assert coeffs[4,0] == Q(3,2)
    assert coeffs[5,0] == -3-18*c
    assert coeffs[6,0] == Q(35,8)+63*c+Q(909,4)*c**2
    assert coeffs[7,0] == -Q(45,8)-2031*c/16-936*c**2-10341*c**3/2
    return (1/scale_ratio).terms[5,0], survival.terms[6,0], coeffs[8,0]


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    scalar = run_path(str(folder / "clock.py"))["intrinsic"]
    boundary = run_path(str(folder / "moment.py"))["fourth_boundary"]
    for m in (*range(2,16),60):
        c = Q(m+1,12*(m-1))
        values = direct_constants(m,Q(0))
        slopes = tuple(v-u for u,v in zip(values,direct_constants(m,Q(1))))
        assert slopes == (1,1,Q(41,2))
        assert values == scalar(c,Q(0))
        assert direct_constants(m,Q(0),Q(1),Q(0)) == values
        assert direct_constants(m,Q(0),Q(0),Q(1)) == values
        edge = boundary(c)
        actual = direct_constants(m,edge)
        assert actual == scalar(c,edge)
        print(f"m={m}: b4={actual[0]}, Q6={actual[1]}, D8={actual[2]}")

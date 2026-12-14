"""Exact finite checks for the sixth-order tail transfer in H32 (standard library)."""

from fractions import Fraction as F
from itertools import product


def discrete_tail_weights():
    # Compare the original three sums with the reordered weight n*k**4.
    checks = 0
    for n in range(1, 33):
        for k in range(n, 3*n + 4):
            original = (n**5 + 4*n**4*(k-n+1)
                        + 12*n*sum(j*j*(k-j+1) for j in range(n, k+1)))
            discrepancy = original - n*k**4
            exact_error = n*(4*k**3 + 5*k*k + (6*n*n-2*n+2)*k
                             - 6*n**3 + 9*n*n - 2*n)
            assert discrepancy == exact_error
            assert 0 <= discrepancy <= 26*n*k**3
            checks += 1
    # Thus for |A(k)| <= k**-6 the sum of absolute errors is at most
    # 26*n*(n**-3 + integral_n^infinity x**-3 dx) <= 39/n.
    return checks


def polynomial_product(p, q):
    coeffs = [0]*(len(p)+len(q)-1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            coeffs[i+j] += x*y
    return coeffs


def frequency_multiplier():
    # After deleting the common factor 16, the macroscale multiplier is
    # 1/(5-s) + 4/((5-s)(4-s)) + 12/((5-s)(4-s)(1-s)).
    # Equality of these polynomials proves equality at every s=i*frequency.
    original = polynomial_product([4, -1], [1, -1])
    original[0] += 4+12
    original[1] -= 4
    reduced = polynomial_product([5, -1], [4, -1])
    assert original == reduced
    # A constant local tail has lattice multiplier 4, added to the three tails.
    assert 4 + 16*F(1, 5) + 64*F(1, 20) + 192*F(1, 20) == 20


def binary_alternating_tail(last, eta):
    # Normalization uses both the ordinary probabilities and tilted masses.
    t = {k: (1 + eta*(-1)**k)/k**6 for k in range(2, last+1)}
    h = sum((k-1+(-1)**k)*x for k, x in t.items())
    b = 1/(h/2 + sum((k-1+F(1, 2**k))*x for k, x in t.items()))
    tilted = {1: b*h, **{k: b*x for k, x in t.items()}}
    p0 = sum((k-1)*x for k, x in tilted.items())
    assert 0 < p0 < 1
    assert p0 + sum(x/2**k for k, x in tilted.items()) == 1
    assert sum(k*x for k, x in tilted.items()) == p0 + sum(tilted.values())
    assert p0 + sum((-1)**k*x for k, x in tilted.items()) == 0
    # Test the resulting finite signed polynomial E_1 = U_1^2 * Phi_0.
    b0 = sum(tilted.values())
    a0 = b0 / (p0+b0)
    x = a0 / (1-a0)
    w1 = 2/(2+x)
    mean_arity = (2+2*x)/(2+x)
    next_a = a0*(1-w1*tilted[1]/b0)/(mean_arity-a0)
    phi = [p0]+[tilted[k] for k in range(1, last+1)]
    u1 = [1, -(1-next_a)]
    e1 = polynomial_product(polynomial_product(u1, u1), phi)
    assert sum((-1)**j*x for j, x in enumerate(e1)) == 0


def ordinary_step(law, m):
    out = [F(1)]
    for _ in range(m):
        out = polynomial_product(out, law)
    return [out[0]+out[1], *out[2:]]


def one_large_leaf(m):
    # Finite-tree exact check independent of any asymptotic assumption.
    n = 16
    spike = F(1, 5*m**n)
    law = [F(2, 3)-spike, F(1, 3)] + [F(0)]*(n-2) + [spike]
    siblings = [F(1)]
    for depth in (1, 2):
        tilted = [p*m**j for j, p in enumerate(law)]
        for _ in range(m-1):
            siblings = polynomial_product(siblings, tilted)
        law = ordinary_step(law, m)
        for t in range(7):
            target = n+t-depth
            actual = m**target * law[target]
            predicted = m**n * spike * siblings[t]
            assert actual == predicted


if __name__ == "__main__":
    count = discrete_tail_weights()
    frequency_multiplier()
    for last, eta in product((8, 13, 25, 32), (F(1, 3), F(2, 3))):
        binary_alternating_tail(last, eta)
    for branching in (2, 3):
        one_large_leaf(branching)
    print(f"Passed {count} discrete weights and a polynomial multiplier identity,")
    print("the dense-tail normalization 20, eight binary Fourier-zero examples,")
    print("and 28 exact first/second-generation large-leaf coefficients.")

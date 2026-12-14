"""Fifth-order moment compatibility in Q[c,alpha,beta,gamma,T]."""

from fractions import Fraction as Q
from importlib.util import module_from_spec, spec_from_file_location
from math import factorial
from pathlib import Path


path = Path(__file__).resolve().parents[1] / "46-H34-check" / "moment_audit.py"
spec = spec_from_file_location("h34_core_for_h35", path)
core = module_from_spec(spec)
spec.loader.exec_module(core)
core.A_ORDER = 5
core.T_ORDER = 7
Poly = core.Polynomial
Poly.zero_degree = (0,) * 5


def fourth_compatibility(c, boundary, free):
    """Project each triangular system at its zero diagonal, k=j+3."""
    coefficients = (1, -5*c/2, (37*c-51*c*c)/8,
                    -291*c/80+147*c*c/16-837*c*c*c/40, boundary)
    first = {(i, 0): value for i, value in enumerate(coefficients, 1)}
    moments = {(0, k): Q(1) for k in range(8)}
    chi = core.mul({(0, 0): 1, (0, 1): -2, (0, 2): 1},
                   {(0, k): Q(2**k, factorial(k)) for k in range(8)})
    for j in range(1, 5):
        source = core.residual(6*c-Q(1,2), first, moments)
        for k in range(8):
            residual = source.get((j+1, k), 0) + sum(
                moments.get((j, k-r), 0) for r in range(2, k+1))
            if k != j+3:
                moments[j,k] = -Q(2, j+3-k)*residual
                continue
            projection = sum(chi.get((0, r), 0)*source.get((j+1, k-r), 0)
                             for r in range(k+1))
            assert residual == projection
            if j == 4:
                return residual
            assert residual == 0
            moments[j,k] = free[j-1]


def fourth_boundary(c):
    return 87*c/32 - 63*c*c/160 + 111*c*c*c/4 - 6291*c*c*c*c/80


if __name__ == "__main__":
    c, alpha, beta, gamma, boundary = (
        Poly({tuple(int(i == j) for i in range(5)): Q(1)}) for j in range(5))
    res = fourth_compatibility(c, boundary, (alpha, beta, gamma))
    assert res == -Q(4,15)*(boundary-fourth_boundary(c))
    print("Exact identity in Q[c,alpha,beta,gamma,T] passed; all free moments cancel.")
    for m in (2, 3, 4, 8):
        value_c = Q(m+1, 12*(m-1))
        value = fourth_boundary(value_c)
        free = (Q(-3,17), Q(9,13), Q(-7,3))
        assert fourth_compatibility(value_c, value, free) == 0
        assert fourth_compatibility(value_c, value+1, free) == -Q(4,15)
        print(f"m={m}: fourth boundary = {value}")

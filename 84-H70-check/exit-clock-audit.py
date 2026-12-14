"""Independent exact polynomial check of the cubic clock formula in H70."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "exit-runtime"))
from flint import fmpq, fmpq_mpoly_ctx


def verify():
    a, b, d = fmpq_mpoly_ctx.get(("a", "b", "d")).gens()
    half = fmpq(1, 2)
    u = half + a*d
    v = 1 - a*half
    B = (1-a*u)*(1+a*b)
    c = u-b+a*u*b
    # Multiply 4(Delta S - 1/2) by B. Both cubic log remainders
    # and the increment of -51 a^2/256 cancel from the two sides.
    # From -7 a/32 retain the constant 7/16 in 7t/8. The other
    # two terms are exactly 7a gamma s/8 - 7a^2/(16(2-2a+a^2)).
    direct = (1-a)**2 + B * (
        (1+a*b)-2+2*a*v+a**2*v**2-a*u-half*(a*u)**2+fmpq(7,16)*a**2
    )
    regular = -1+a/4+d*(-b-2+(u+half)/2)
    middle = -b**3*(1-a*u)+c+(u-2)*(u*b+(u-b)*c)
    expanded = a**2*B*((b+fmpq(3,4))**2+a*regular)+a**3*middle
    assert (direct-expanded).is_zero()


if __name__ == "__main__":
    verify()
    print("The numerator vanishes identically over Q[a,b,d].")

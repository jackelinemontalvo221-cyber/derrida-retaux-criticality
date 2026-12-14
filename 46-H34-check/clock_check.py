"""Exact checks of the third clock correction and the seventh curvature coefficient."""

from fractions import Fraction as F
from math import comb, factorial
from pathlib import Path
from runpy import run_path


# Shared truncated two-variable series in 1/n and log(n), including n -> n+1.
_previous = run_path(str(Path(__file__).resolve().parents[1] / "45-H33-check" / "verify.py"))
add, mul, power, scale, shift = (_previous[k] for k in ("add", "mul", "power", "scale", "shift"))
one = {(0, 0): F(1)}
x = {(1, 0): F(1)}


def poly(*coeffs):
    return {(i, 0): F(v) for i, v in enumerate(coeffs) if v}


def inv(series):
    assert series.get((0, 0)) == 1
    neg_rest = add(one, scale(series, -1))
    return add(*(power(neg_rest, j) for j in range(8)))


def coeff(series, degree):
    return series.get((degree, 0), 0)


def intrinsic(d, edge):
    """Use the scalar mean update and exact evaluation of the pgf at 1/m."""
    t = F(1, d)
    c = (1+2*t)/12
    e = -5*c/2
    l0 = (37*c-51*c*c)/8
    j1, l1, f2 = 19*c/4, -111*c/8, -21*c/2
    b2 = (7*c-27*c*c)/8
    s = [comb(d, j)*(-t)**j if j <= d else F(0) for j in range(6)]
    denj = poly(*(u/(j+1) for j, u in enumerate(s)))
    p1 = poly(0, 1, e, l0, edge)
    numerator = add(one, scale(mul(x, denj), -1))
    denominator = add(denj, scale(mul(poly(*s), p1), -1))
    next_mean_ratio = mul(numerator, inv(denominator))
    assert [coeff(next_mean_ratio,j) for j in range(4)] == [1,F(1,2),-3*c/2,b2]
    b3 = coeff(next_mean_ratio,4)

    wk = poly(0, 0, e, l0+j1*t, edge+l1*t+f2*t*t)
    geom = mul(scale(x,t), inv(poly(1,t)))
    sigma = add(geom, scale(mul(power(add(one, scale(geom,-1)),2), wk), t))
    survival = scale(mul(mul(x, sigma), inv(add(one, scale(x,-t), scale(mul(x,sigma),t)))), d)
    q5 = coeff(survival,5)
    q4 = c+297*c*c/8
    assert [coeff(survival,j) for j in range(2,6)] == [
        1,e,q4,edge+(l1-l0)*t+(f2-j1)*t*t
    ]
    # Calculate the two effective clock steps by series substitution.
    effective_survival = poly(0,0,1,e,q4,q5)
    def advance(arg):
        return mul(arg, inv(add(one, scale(arg,F(1,2)), scale(power(arg,2),-3*c/2),
                                scale(power(arg,3),b2), scale(power(arg,4),b3))))
    def eval_q(arg):
        return add(*(scale(power(arg,j),coeff(effective_survival,j)) for j in range(2,6)))
    advanced = advance(x)
    curvature = add(eval_q(advance(advanced)), scale(eval_q(advanced),-2), eval_q(x))
    d5, d6 = -3-18*c, F(35,8)+63*c+F(909,4)*c*c
    assert [coeff(curvature,j) for j in range(4,7)] == [F(3,2),d5,d6]
    d7 = coeff(curvature,7)
    assert b3 == edge + 59*c/20 - 45*c*c/8 + 54*c**3/5
    assert q5 == edge + 87*c/16 - 363*c*c/16 - 2043*c**3/4
    assert d7 == (33*edge*F(1,2) - F(45,8) - 10707*c/160
                  - 34803*c*c/32 - 386019*c**3/80)
    return b3, q5, d7


def direct_two_steps(d, edge):
    """Evaluate the two original zero-probability updates, including both edge cells."""
    from source_moments import profile_jets, source_at_origin

    m = d+1
    t = F(1,d)
    f, g = profile_jets(m)
    source_0, source_1 = source_at_origin(m)
    h1 = -F(5,2)*edge-source_0
    h = [edge, h1, -3*h1-source_1]
    profiles = [(2,f), (3,g), (4,h)]

    def sample(weight):
        terms = {}
        for order, derivatives in profiles:
            for j, derivative_value in enumerate(derivatives):
                key = (order+j, 0)
                terms[key] = terms.get(key,0) + weight(j)*derivative_value/factorial(j)
        return terms

    # d*sum_{k>=1} m^-k (k-1)^j, by geometric factorial moments.
    geometric = [1, t, t+2*t*t, t+6*t*t+6*t**3,
                 t+14*t*t+36*t**3+24*t**4]
    weighted_k = sample(lambda j: geometric[j])
    k1 = sample(lambda j: int(j == 0))
    k2 = sample(lambda j: 1)
    v = mul(scale(x,t), inv(poly(1,t)))
    sigma = add(v, scale(mul(power(add(one,scale(v,-1)),2), weighted_k),t))
    mass = mul(scale(x,t), inv(add(one,scale(x,-t),scale(mul(x,sigma),t))))
    q = mul(mass,sigma)
    r = add(one,scale(q,-1))
    a1 = mul(mass,add(x,k1))
    a2 = mul(mass,add(x,scale(power(x,2),-1),k2,scale(mul(x,k1),-2)))
    next_r = add(power(r,m),mul(power(r,d),a1))
    next_a1 = add(mul(power(r,d),a2),scale(mul(power(r,m-2),power(a1,2)),F(d,2)))
    final_r = add(power(next_r,m),mul(power(next_r,d),next_a1))
    return scale(add(scale(final_r,-1),scale(next_r,2),scale(r,-1)),d**2)


def check(d, phase, edge):
    c = F(d+2,12*d)
    b2 = (7*c-27*c*c)/8
    b3, q5, d7 = intrinsic(d, edge)
    e, q4 = -5*c/2, c+297*c*c/8
    m0 = 63*c*c/2-2*c-6*c*phase
    k1 = 81*c**3-36*c*c*phase-12*c*c
    n0 = (k1-c + m0-27*c*c+12*c*phase**2-6*c*m0+16*b2*phase-8*b3)/2
    u = {(0,0): phase, (0,1): -3*c}
    v = {(0,0): m0, (0,1): 18*c*c}
    w = {(0,0): n0, (0,1): k1, (0,2): 54*c**3}
    beyond_leading = add(u,mul(x,v),mul(power(x,2),w))
    a = mul(scale(x,2),inv(add(one,scale(mul(x,beyond_leading),2))))
    drift = add(scale(a,-3*c/2),scale(power(a,2),b2),scale(power(a,3),b3))
    residual = add(shift(beyond_leading),scale(beyond_leading,-1),scale(drift,-1))
    assert all(i>3 for i,j in residual)
    q = add(power(a,2),scale(power(a,3),e),scale(power(a,4),q4),scale(power(a,5),q5))
    double_diff = add(shift(shift(q)),scale(shift(q),-2),q)
    d5, d6 = -3-18*c, F(35,8)+63*c+F(909,4)*c*c
    curr = add(scale(power(a,4),F(3,2)),scale(power(a,5),d5),
               scale(power(a,6),d6),scale(power(a,7),d7))
    assert curr == double_diff
    p0 = 1920*phase*m0 - 3840*phase**3 - 320*d5*m0 + 1920*d5*phase**2 - 768*d6*phase
    v7 = p0-192*n0+128*d7
    assert coeff(double_diff,7) == v7
    assert n0 == (-4*edge + 6*c*phase**2 + (4*c-27*c*c)*phase
                  - 133*c/10 + 99*c*c/4 - 486*c**3/5)
    assert v7 == (2880*edge - 3840*phase**3 - (5760+47232*c)*phase**2
                  - (3360+58752*c+143424*c*c)*phase
                  - 720 - 7932*c - 125244*c*c - 417528*c**3)
    return n0,v7


if __name__ == "__main__":
    cases = 0
    for d in (1,2,3,4,5,7,13,59):
        c = F(d+2,12*d)
        profile_edge = -291*c/80 + 147*c*c/16 - 837*c**3/40
        b3, q5, d7 = intrinsic(d, profile_edge)
        assert b3 == -11*c/16 + 57*c*c/16 - 81*c**3/8
        assert q5 == 9*c/5 - 27*c*c/2 - 21267*c**3/40
        assert d7 == -F(45,8) - 2031*c/16 - 936*c*c - 10341*c**3/2
        original = direct_two_steps(d,profile_edge)
        assert original == {(4,0):F(3,2),(5,0):-3-18*c,
                            (6,0):F(35,8)+63*c+F(909,4)*c*c,(7,0):d7}
        if d<=2:
            print(f"m={d+1}: boundary={profile_edge}, b3={b3}, Q5={q5}, D7={d7}")
        shifts = [a-b for a,b in zip(intrinsic(d,1),intrinsic(d,0))]
        assert shifts == [1,1,F(33,2)]
        for phase in (F(0),F(-3,4),F(8,11)):
            n0, v7 = check(d,phase,profile_edge)
            assert n0 == (6*c*phase**2 + (4*c-27*c*c)*phase
                          + 5*c/4 - 12*c*c - 27*c**3/2)
            assert v7 == (-3840*phase**3 - (5760+47232*c)*phase**2
                          - (3360+58752*c+143424*c*c)*phase
                          - 720 - 18408*c - 98784*c*c - 477792*c**3)
            for edge in (F(1,7),F(-5,3)):
                n0,v7 = check(d,phase,edge)
                n1,v8 = check(d,phase,edge+1)
                assert (n1-n0,v8-v7) == (-4,2880)
                cases += 1
    print(f"Passed {cases} exact checks, including the clock residual and two curvature formulas.")
    print("Direct two-generation probabilities matched all coefficients for eight branching numbers.")

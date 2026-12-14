"""Eighth-order mean and curvature coefficients, with rational polynomial checks."""

from fractions import Fraction as F
from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parents[1]
series = run_path(str(ROOT / "45-H33-check" / "verify.py"))
add, mul, power, scale, shift = (series[k] for k in ("add", "mul", "power", "scale", "shift"))
# These functions run in an isolated module namespace, with their original arithmetic.
mul.__globals__["LIMIT"] = 8
Polynomial = run_path(str(ROOT / "46-H34-check" / "moment_audit.py"))["Polynomial"]
one = {(0, 0): F(1)}
x = {(1, 0): F(1)}


def poly(*coefficients):
    return {(j, 0): v for j, v in enumerate(coefficients) if v}


def inverse(f):
    assert f.get((0, 0)) == 1
    rest = add(one, scale(f, -1))
    return add(*(power(rest, j) for j in range(9)))


def evaluate(coefficients, argument):
    return add(*(scale(power(argument, j), v) for j, v in enumerate(coefficients) if v))


def intrinsic(c, edge):
    """Return b4, Q6 and D8 from the scalar clock and two formal time shifts."""
    tau = 6*c-F(1,2)
    c2, c3 = c*c, c*c*c
    e = -5*c/2
    l = (37*c-51*c2)/8
    h = -291*c/80+147*c2/16-837*c3/40
    f1, f2, f3 = 19*c/4, -21*c/2, 109*c/4
    g1, g2 = -69*c/8, (159*c+425*c2)/8
    h1 = -5*h/2 - (437*c/480-1365*c2/32+6423*c3/80)
    # Coefficients of (1-a/d)^d, written without a division by symbolic d.
    s = [F(1)]
    for j in range(1, 6):
        s.append(-s[-1]*(1-(j-1)*tau)/j)
    inv_arity = poly(*(v/(j+1) for j,v in enumerate(s)))
    p1 = poly(0,1,e,l,h,edge)
    mean_ratio = mul(add(one,scale(mul(x,inv_arity),-1)),
                     inverse(add(inv_arity,scale(mul(poly(*s),p1),-1))))
    drift = [mean_ratio.get((j,0),0) for j in range(1,6)]
    assert drift[:4] == [F(1,2),-3*c/2,(7*c-27*c2)/8,
                         -11*c/16+57*c2/16-81*c3/8]

    # d times K(1/m): geometric weights of powers of k-1 evaluate f,g,h and the new edge.
    m2 = tau+2*tau*tau
    m3 = tau+6*tau*tau+6*tau*tau*tau
    weighted = poly(0,0,e,l+f1*tau,h+g1*tau+f2*m2/2,edge+h1*tau+g2*m2/2+f3*m3/6)
    numerator = mul(mul(x,poly(1,-tau)),weighted)
    denominator = add(one, scale(mul(mul(x,weighted),inverse(poly(1,tau))),tau*tau))
    q = add(power(x,2),mul(numerator,inverse(denominator)))
    qt = [q.get((j,0),0) for j in range(7)]
    assert qt[2:6] == [1,e,c+297*c2/8,9*c/5-27*c2/2-21267*c3/40]
    def forward(arg):
        return mul(arg,inverse(add(one,mul(arg,evaluate(drift,arg)))))
    ax = forward(x)
    # Independent scalar zero-probability update r_+ = r^m(1+x_weight*p1).
    # binom(m,j)*(-tau^2)^j is a polynomial in tau, including at tau=0.
    binomial = [F(1)]
    for j in range(1, 4):
        binomial.append(-tau*(1+(2-j)*tau)*binomial[-1]/j)
    r_to_m = evaluate(binomial, q)
    weight = scale(mul(x,inverse(poly(1,-tau))),tau)
    r_next = mul(r_to_m,add(one,mul(weight,p1)))
    scalar_defect = add(r_next,scale(one,-1),scale(evaluate(qt,ax),tau*tau))
    assert all(i>6 for i,j in scalar_defect)
    twice = add(evaluate(qt,forward(ax)),scale(evaluate(qt,ax),-2),evaluate(qt,x))
    assert [twice.get((j,0),0) for j in range(4,8)] == [
        F(3,2), -3-18*c, F(35,8)+63*c+909*c2/4,
        -F(45,8)-2031*c/16-936*c2-10341*c3/2]
    return drift[4], qt[6], twice[(8,0)]


def logpoly(*values):
    return {(0,j): v for j,v in enumerate(values) if v}


def derivative(p):
    return {(0,j-1): j*v for (i,j),v in p.items() if j}


def d_minus(p, k):
    return add(derivative(p),scale(p,-k))


def eighth(c, phase, edge):
    """Return the whole polynomials z(log n), P8(log n); verify two independent shifts."""
    c2,c3=c*c,c*c*c
    b1,b2,b3 = -3*c/2,(7*c-27*c2)/8,-11*c/16+57*c2/16-81*c3/8
    b4,q6,d8 = intrinsic(c,edge)
    d5,d6=-3-18*c,F(35,8)+63*c+909*c2/4
    d7=-F(45,8)-2031*c/16-936*c2-10341*c3/2
    u=logpoly(phase,-3*c)
    v=logpoly(63*c2/2-2*c-6*c*phase,18*c2)
    n0=6*c*phase*phase+(4*c-27*c2)*phase+5*c/4-12*c2-27*c3/2
    s=logpoly(n0,81*c3-36*c2*phase-12*c2,54*c3)
    rhs=add(scale(power(u,3),-16*b1),scale(mul(u,v),16*b1),scale(s,-4*b1),
            scale(power(u,2),48*b2),scale(v,-16*b2),scale(u,-48*b3),
            logpoly(16*b4),scale(derivative(u),F(1,4)),
            scale(d_minus(d_minus(d_minus(v,1),2),3),-F(1,6)),
            scale(d_minus(d_minus(s,2),3),-F(1,2)))
    terms=[]
    for j in range(4):
        terms.append(scale(rhs,-F(1,3**(j+1))))
        rhs=derivative(rhs)
    z=add(*terms)
    p8=add(scale(z,-192),scale(mul(u,s),1920),scale(power(v,2),960),
           scale(mul(power(u,2),v),-11520),scale(power(u,4),13440),
           scale(s,-320*d5),scale(mul(u,v),3840*d5),scale(power(u,3),-8960*d5),
           scale(v,-768*d6),scale(power(u,2),5376*d6),scale(u,-1792*d7),logpoly(256*d8))
    # Substitute mu into its update, then compare the two real-time differences of q.
    rest=add(u,mul(x,v),mul(power(x,2),s),mul(power(x,3),z))
    a=mul(scale(x,2),inverse(add(one,scale(mul(x,rest),2))))
    true_drift=evaluate([0,b1,b2,b3,b4],a)
    residual=add(shift(rest),scale(rest,-1),scale(true_drift,-1))
    assert all(i>=5 for i,j in residual)
    q=evaluate([0,0,1,-5*c/2,c+297*c2/8,9*c/5-27*c2/2-21267*c3/40,q6],a)
    q4, q5 = c+297*c2/8, 9*c/5-27*c2/2-21267*c3/40
    q6_real=add(scale(z,-16),scale(mul(u,s),96),scale(power(v,2),48),
                scale(mul(power(u,2),v),-384),scale(power(u,4),320),
                scale(s,120*c),scale(mul(u,v),-960*c),scale(power(u,3),1600*c),
                scale(v,-128*q4),scale(power(u,2),640*q4),scale(u,-320*q5),logpoly(64*q6))
    assert q6_real == {(0,j):coeff for (i,j),coeff in q.items() if i==6}
    actual=add(shift(shift(q)),scale(shift(q),-2),q)
    asserted=evaluate([0,0,0,0,F(3,2),d5,d6,d7,d8],a)
    assert actual == asserted
    assert p8 == {(0,j): coeff for (i,j),coeff in actual.items() if i==8}
    return z,p8


def format_poly(p, variables=("c","C","J","unused")):
    if not isinstance(p, Polynomial):
        return str(p)
    return " + ".join(str(v)+"".join("*"+t+("^"+str(j) if j>1 else "")
                         for t,j in zip(variables,exps) if j)
                      for exps,v in sorted(p.terms.items()))


if __name__ == "__main__":
    c,phase,edge = (Polynomial.variable(i) for i in range(3))
    for title, value in zip(("b4","Q6","D8"),intrinsic(c,edge)):
        print(title, "with independent edge", format_poly(value))
    edge = 87*c/32-63*c*c/160+111*c*c*c/4-6291*c*c*c*c/80
    for title, value in zip(("b4","Q6","D8"),intrinsic(c,edge)):
        print(title, format_poly(value))
    z,p=eighth(c,phase,edge)
    c2,c3,c4=c*c,c*c*c,c*c*c*c
    u=logpoly(phase,-3*c)
    mean_coefficients=[
        -3*c/5+15*c2/2+198*c3/5-567*c4,
        -5*c+24*c2+216*c3,
        -8*c+18*c2,
        -8*c]
    curvature_coefficients=[
        1736+61944*c+482568*c2+4324320*c3+28009800*c4,
        10080+277872*c+1735488*c2+7549632*c3,
        23520+445824*c+1287360*c2,
        26880+243456*c,
        13440]
    assert z == evaluate(mean_coefficients,u)
    assert p == evaluate(curvature_coefficients,u)
    for title,pieces in (("mean cubic",z),("curvature quartic",p)):
        for (i,j),value in sorted(pieces.items()):
            print(title, j, format_poly(value))
    print("Clock, curvature and the phase substitution C -> C-3c log(n) are exact.")

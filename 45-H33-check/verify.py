"""Independent arithmetic and mesh checks for the fractional tail estimates of H33."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import comb


def dense_tail(eta):
    # Integrate the one-fold tail and its next primitive against x^(-6-eta).
    # Each entry also works for eta=0; all normalizations are divided by d*P_* b.
    def tail_moment(power):
        return 1 / (5 + eta - power)

    tail = tail_moment(0)
    integrated_tail = tail_moment(1) - tail
    integrated_clock = integrated_tail / (1 + eta)
    mean_coefficient = -integrated_clock
    edge_coefficient = integrated_tail / 4
    # d^2 q has leading term a^2, and its a^4 coefficient contains the edge.
    survival_coefficient = 16 * (edge_coefficient - mean_coefficient)
    # Double summation of j^(-6-eta) has coefficient integral (x-1)x^(-6-eta).
    curvature_from_survival = survival_coefficient / integrated_tail
    # Independent transmission through three local rows and the mean clock.
    curvature_from_sources = 4 + 16 * tail + 64 * integrated_tail + 192 * integrated_clock
    assert mean_coefficient == -1 / ((1+eta)*(4+eta)*(5+eta))
    assert survival_coefficient == 4 / ((1+eta)*(4+eta))
    assert curvature_from_survival == curvature_from_sources == 4 * (5+eta) / (1+eta)


# Truncated expansions in n^(-1) and log n; keys are (inverse power, log power).
LIMIT = 7


def scale(a, scalar):
    return {index: scalar*x for index, x in a.items() if scalar*x}


def add(*terms):
    result = {}
    for term in terms:
        for index, x in term.items():
            result[index] = result.get(index, 0) + x
    return {index: x for index, x in result.items() if x}


def mul(a, b):
    result = {}
    for (i,j), x in a.items():
        for (r,s), y in b.items():
            if i+r <= LIMIT:
                key = (i+r, j+s)
                result[key] = result.get(key, 0) + x*y
    return {index: x for index, x in result.items() if x}


def power(a, exponent):
    result = {(0,0): Q(1)}
    for _ in range(exponent):
        result = mul(result, a)
    return result


def shift(a):
    """Substitute n+1 into each monomial, including the logarithm."""
    shifted_log = {(0,1): Q(1)}
    shifted_log.update({(j,0): Q((-1)**(j-1), j) for j in range(1, LIMIT+1)})
    result = {}
    for (i,j), coefficient in a.items():
        shifted_inverse_power = {(i,0): Q(1)}
        if i:
            for r in range(1, LIMIT-i+1):
                shifted_inverse_power[i+r,0] = Q((-1)**r * comb(i+r-1, r))
        term = mul(shifted_inverse_power, power(shifted_log, j))
        result = add(result, scale(term, coefficient))
    return result


def endpoint_clock(m, phase):
    d = m - 1
    c = Q(m+1, 12*d)
    mean_second = (7*c - 27*c*c) / 8
    mean_constant = 63*c*c/2 - 2*c - 6*c*phase
    s = {(0,0): phase, (0,1): -3*c}
    t = {(0,0): mean_constant, (0,1): 18*c*c}
    w = {(0,0): Q(-17,13), (0,1): 81*c**3 - 36*c*c*phase - 12*c*c,
         (0,2): 54*c**3}
    inv_n = {(1,0): Q(1)}
    # mu=n/2+s+t/n+w/n^2. The unused constant in w probes its independence.
    mean_remainder = add(s, mul(inv_n, t), mul(power(inv_n, 2), w))
    correction = scale(mul(inv_n, mean_remainder), -2)
    a = scale(mul(inv_n, add(*(power(correction,j) for j in range(LIMIT)))), 2)
    drift = add(scale(a, -3*c/2), scale(power(a,2), mean_second))
    clock_residual = add(shift(mean_remainder), scale(mean_remainder,-1), scale(drift,-1))
    for key, value in clock_residual.items():
        i, j = key
        if i < 3 or (i == 3 and j > 0):
            assert value == 0, (m, phase, key, value)

    d5 = -3-18*c
    d6 = Q(35,8)+63*c+Q(909,4)*c*c
    curvature = add(scale(power(a,4), Q(3,2)), scale(power(a,5), d5),
                    scale(power(a,6), d6))
    target = add(scale(w,-192), scale(mul(s,t), 1920), scale(power(s,3), -3840),
                 scale(t,-320*d5), scale(power(s,2), 1920*d5), scale(s,-768*d6))
    for j in range(1,4):
        assert curvature.get((7,j),0) == target.get((0,j),0)
    assert curvature[7,3] == 103680*c**3
    assert curvature[7,2] == -103680*c*c*phase - 51840*c*c - 425088*c**3
    assert curvature[7,1] == (34560*c*phase**2 + (34560*c+283392*c*c)*phase
                               + 10080*c + 176256*c*c + 430272*c**3)
    # Separate route: at order n^-5 in d^2 q, only a^2 carries a cubic log.
    survival = add(power(a,2), scale(power(a,3), -5*c/2),
                   scale(power(a,4), c+297*c*c/8))
    second_difference = add(shift(shift(survival)), scale(shift(survival),-2), survival)
    assert survival[5,3] == 3456*c**3
    assert second_difference[7,3] == curvature[7,3]


def continuous_derivatives():
    # D(y)=exp(-y)*(y-y^2+y^3/6), obtained by direct integration of
    # exp(-y) * [(delta-exp(-y))^(*2) * exp(-y)] on the positive half-line.
    polynomials = [[Decimal(0), Decimal(1), Decimal(-1), Decimal(1)/6]]
    for _ in range(2):
        p = polynomials[-1]
        derivative = [(j+1)*p[j+1] for j in range(len(p)-1)] + [Decimal(0)]
        polynomials.append([x-y for x, y in zip(derivative,p)])
    return polynomials


def signed_mesh(step_count):
    # On positive lattice sites v(k)=a(1-a)^(k-1). The update below explicitly
    # evaluates a F*((1-v)^2*F), including the first site's boundary terms.
    a = Decimal(1)/step_count
    decay = 1-a
    f, vf, vvf, vh = Decimal(1), Decimal(0), Decimal(0), Decimal(0)
    values = []
    for _ in range(12*step_count+3):
        values.append(vh)
        h = f-2*vf+vvf
        f, vf, vvf, vh = decay*f, decay*vf+a*f, decay*vvf+a*vf, decay*vh+a*h
    polynomials = continuous_derivatives()
    maxima = [Decimal(0) for _ in range(3)]
    for index in range(12*step_count+1):
        y = index*a
        weight = (y/4).exp()
        for r, p in enumerate(polynomials):
            polynomial_value = sum((coef*y**j if j else coef) for j, coef in enumerate(p))
            exact = (-y).exp()*polynomial_value
            forward = sum((-1)**(r-j)*comb(r,j)*values[index+j] for j in range(r+1))/a**r
            maxima[r] = max(maxima[r], weight*abs(forward-exact)/a)
    return maxima


if __name__ == "__main__":
    etas = sorted({Q(j,k) for k in range(1,18) for j in range(k)})
    for value in etas:
        dense_tail(value)
    for branching in range(2,13):
        for initial_phase in (Q(0), Q(1,3), Q(-7,5)):
            endpoint_clock(branching, initial_phase)
    print(f"Exact dense-tail multipliers passed for {len(etas)} rational exponents.")
    print("Exact clock and all three seventh-order logarithms passed for 33 parameter pairs.")
    with localcontext() as ctx:
        ctx.prec = 35
        for resolution in (16,32,64,128):
            max_error = signed_mesh(resolution)
            assert max(max_error) < 10
            print(f"Mesh 1/{resolution}: weighted errors / mesh =", *(f"{x:.4f}" for x in max_error))

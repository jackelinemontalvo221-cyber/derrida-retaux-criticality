"""Rational checks for the first response and the ninth-derivative sign test."""
import json
from fractions import Fraction as Q
from math import ceil, floor, isqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(relative):
    return json.loads((ROOT / relative).read_bytes())


def sqrt_interval(q):
    scale = 10**30
    n = isqrt(int(q * scale**2))
    return Q(n, scale), Q(n + 1, scale)


def decimal_bound(x, digits, upper=False):
    multiple = 10**digits
    n = ceil(x * multiple) if upper else floor(x * multiple)
    a, b = divmod(abs(n), multiple)
    return ("-" if n < 0 else "") + f"{a}.{b:0{digits}d}"


def constants():
    # Machin's identity, then log(2) = 2 atanh(1/3).
    def atan(x):
        low = sum((-1)**i * x**(2*i+1) / (2*i+1) for i in range(12))
        return low, low + x**25/25

    a, b = atan(Q(1, 5))
    c, d = atan(Q(1, 239))
    log_sum = 2 * sum(Q(1, (2*i+1) * 3**(2*i+1)) for i in range(20))
    unit = 10**15
    pi_low = Q(int((16*a - 4*d)*unit), unit)
    pi_high = Q(int((16*b - 4*c)*unit) + 1, unit)
    log_low = Q(int(log_sum*unit), unit)
    log_high = Q(int((log_sum + Q(3, 3**41))*unit) + 1, unit)
    return pi_low, pi_high, log_low, log_high


def verify():
    pi_lo, pi_hi, log_lo, log_hi = constants()
    fit = load("80-H66-check/samples-fit.json")
    constant, a, b, d, e = map(Q, fit["coefficients"])
    t_lo, t_hi = sqrt_interval(a*a + b*b)
    second_hi = sqrt_interval(d*d + e*e)[1]
    eta = Q(load("80-H66-check/extrema.json")["global_model_error_upper"])
    strip = load("82-H68-check/sign.json")
    eps = Q(strip["global_real_error"])
    slope_error = Q(strip["far_arcs"]["derivative_error_upper"])
    assert eps == Q("1.69e-13") and slope_error <= Q("2.00096e-10")
    assert Q("4.74713e-9") < t_lo and second_hi < Q("6.73e-16")
    assert abs(constant) + t_hi + second_hi + eta < Q("1e-8")
    small = log_hi * Q("1e-8")
    j_lo, j_hi = Q(".99999999"), Q("1.00000001")
    assert j_lo < 1 - small and 1/(1-small) < j_hi
    assert log_hi * j_hi * eta < eps

    # f' = h' H/J - (J-H)'/(log(2) J). Remove harmonic two.
    slope_lo, slope_hi = 2*pi_lo*t_lo, 2*pi_hi*t_hi
    harmonic_two = 4*pi_hi*second_hi
    slope_gap = harmonic_two + ((slope_hi + harmonic_two)*eps + slope_error/log_lo)/j_lo
    assert slope_gap < Q("2.888e-10")
    lower, upper = 2*(slope_lo-slope_gap), 2*(slope_hi+slope_gap)
    assert Q("5.9076e-8") < lower < upper < Q("6.0232e-8")

    # J-H is real on the real axis. Its nonzero Fourier coefficients are
    # bounded by eps times the circle average of |cos|, which is 2/pi.
    exp_error = small**2/(2*(1-small))
    assert exp_error < Q("3e-17")
    j1_lo = log_lo*t_lo/2 - eps - exp_error
    j2_hi = log_hi*second_hi/2 + 2*eps/pi_lo + exp_error
    rho1 = sqrt_interval(1 + (2*pi_lo/log_hi)**2)[0]
    rho2 = sqrt_interval(1 + (4*pi_hi/log_lo)**2)[1]
    b1, b2 = j1_lo*rho1**9, j2_hi*rho2**9
    assert b1 > Q(".7177") and b2 < Q(".024") and b1*rho1 > 6
    # If B_9+shift were nonnegative, Cauchy-Schwarz would force margin <= 0.
    shift = Q(".002")
    margin = 2*b1*b1 - (j_hi + shift)*(j_hi + shift + b2)
    assert margin > 0
    assert 2*Q(".7177")**2 > (j_hi+shift)*(j_hi+shift+Q(".024"))

    return {
        "normalized_first_response_oscillation": [
            decimal_bound(lower, 16), decimal_bound(upper, 16, True)
        ],
        "J_fourier_1_modulus_lower": decimal_bound(j1_lo, 21),
        "J_fourier_2_modulus_upper": decimal_bound(j2_hi, 21, True),
        "B9_fourier_1_modulus_lower": decimal_bound(b1, 12),
        "B9_fourier_2_modulus_upper": decimal_bound(b2, 12, True),
        "shifted_Cauchy_contradiction_margin_lower": decimal_bound(margin, 12),
        "B9_min_strict_upper": "-0.002",
        "B9_max_strict_lower": "0.99999999",
        "B10_fourier_1_modulus_lower": decimal_bound(b1*rho1, 12),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The certificate needs assertion checks.")
    result = json.dumps(verify(), indent=2) + "\n"
    (HERE / "response.json").write_text(result, encoding="utf-8")
    print(result, end="")

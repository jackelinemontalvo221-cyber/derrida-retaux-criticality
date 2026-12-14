"""Independent rational endpoint and seed checks for the H68 strip."""
from fractions import Fraction as Q
from math import factorial
from pathlib import Path
import json
import runpy


HERE = Path(__file__).resolve().parent


def log_interval(x):
    # log(x) = 2 atanh((x-1)/(x+1)); works with either sign.
    v = (x - 1) / (x + 1)
    n = 44
    value = sum(2*v**(2*k+1)/(2*k+1) for k in range(n))
    error = 2*abs(v)**(2*n+1)/((2*n+1)*(1-v*v))
    return value-error, value+error


def verify():
    m = 2048
    left, right = Q(4075, 2), Q(4077, 2)
    dref = Q("6.9219669747001871")
    e2_lo = sum(Q(2**k, factorial(k)) for k in range(51))
    e2_hi = e2_lo + Q(2**51, factorial(51))/(1-Q(2, 52))
    clo, chi = (e2_lo-3)/2, (e2_hi-3)/2
    l2, h2 = log_interval(Q(2))
    def interval(s):
        lower, upper = log_interval(s/m)
        return s-m+clo*(11*l2+lower), s-m+chi*(11*h2+upper)
    a, b = interval(left), interval(right)
    assert Q("6.221160047912") < a[0] <= a[1] < Q("6.221160047914")
    assert Q("7.222236852668") < b[0] <= b[1] < Q("7.222236852670")
    assert b[0]-a[1] > Q("1.001076804754")
    assert 6 < a[0] < b[1] < Q("7.9")
    assert 5 < a[0]-Q(1,8)-Q(1,100) and b[1]+Q(1,8) < 8
    assert b[1]-dref+Q(1,8) < 1
    assert m+160+1 < 11*m//10 and Q(11*m//10, left) < Q(9,8)
    print("H68 chart width > 1.001076804754; all H67 seed and clock ranges passed")


def sign_cross_check():
    # A separate proof via the ordinary three-lines inequality and local curvature.
    strip = json.loads((HERE/"energy-strip.json").read_bytes())
    assert Q(strip["strip_half_width"]) >= Q(1,32)
    assert Q(strip["global_normalized_residual_norm_upper"]) <= 1000
    local = runpy.run_path(str(HERE.parent/"81-H67-check"/"curvature.py"))
    model = local["h66"]
    tau_lo, tau_hi = 2*Q("3.14159"), 2*Q("3.14160")
    ln_lo, ln_hi = Q(".69314"), Q(".69315")
    first_lo, first_hi = model["sqrt_bounds"](model["A"]**2+model["B"]**2)
    second = model["sqrt_bounds"](model["D"]**2+model["F"]**2)[1]
    mag = abs(model["C"])+first_hi+second+model["global_bound"]()
    assert mag < Q("1e-8")
    jlo, jhi = 1-ln_hi*mag, 1/(1-ln_hi*mag)
    eps = Q("1.70e-13")
    assert ln_hi*jhi*model["global_bound"]() < eps
    assert sum(Q(37)**i/factorial(i) for i in range(100)) > 1000/eps
    assert sum(Q(1, factorial(i)) for i in range(21))+Q(2,factorial(21)) < Q("2.719")
    err1 = eps*37*32*Q("2.719")
    assert err1 < Q("5.48e-10")
    slope = tau_hi*(first_hi+2*second)
    # A distance .006 from each nominal center allows for the 2e-8 certified
    # uncertainty of the extremum of the first harmonic.
    inner, delta = Q(".006"), Q(".00000002")
    t = tau_lo*(inner-delta)
    far = ln_lo*jlo*(tau_lo*first_lo*(t-t**3/6)-2*tau_hi*second)
    assert far-err1 > Q("2.2e-10")
    # In either central neighborhood the tight H66 real chart accommodates
    # all nodes of the local radius .008 at each point.
    for side, center in (("9/64",Q(".14047376")),("41/64",Q(".64047376"))):
        left,right,error = model["local_bounds"]()[side]
        assert left < center-inner-Q(".008") < center+inner+Q(".008") < right
        assert ln_hi*jhi*error < Q("6.59e-16")
    err2 = local["lobatto_error"](Q("6.59e-16"),366,Q(1,16),18,Q(".008"))
    assert err2 < Q("3.4e-9")
    h_lower = tau_lo**2*first_lo*(1-(tau_hi*(inner+delta))**2/2)-(2*tau_hi)**2*second
    jsecond = jlo*(ln_lo*h_lower-ln_hi**2*slope**2)-err2
    jprime = ln_hi*jhi*slope+err1
    assert jsecond/jhi-jprime**2/jlo**2 > Q("1.2e-7")
    assert jprime < ln_lo*jlo
    print("Independent signs passed on both arcs and both neighborhoods, including the period seam")


if __name__ == "__main__":
    verify()
    sign_cross_check()

"""Enclose the derivative on the four collars and the two complementary arcs."""

import json
import runpy
from fractions import Fraction as Q
from math import factorial
from pathlib import Path


HERE = Path(__file__).resolve().parent
H67 = runpy.run_path(str(HERE.parent / "81-H67-check" / "curvature.py"))
H66 = H67["h66"]
outward = H66["outward"]


def unpack(filename):
    return json.loads(filename.read_bytes())


def upper(x):
    return outward([0, x], 21)[1]


def lower(x):
    return outward([x, x], 21)[0]


def compute(radius, norm):
    assert radius >= Q(1, 256) and 0 < norm <= 10000
    tau_lo, tau_hi = 2*Q("3.14159"), 2*Q("3.14160")
    ln2_lo, ln2_hi = Q(".69314"), Q(".69315")
    Hlo, Hhi = Q(".99999999"), Q("1.00000001")
    eps = Q("1.69e-13")
    amp_lo, amp_hi = H66["sqrt_bounds"](H66["A"]**2+H66["B"]**2)
    second = H66["sqrt_bounds"](H66["D"]**2+H66["F"]**2)[1]
    model_abs = abs(H66["C"])+amp_hi+second
    eta = H66["global_bound"]()
    assert model_abs+eta < Q("1e-8")
    assert 1/(1-ln2_hi*(model_abs+eta)) < Hhi
    assert 1-ln2_hi*(model_abs+eta) > Hlo
    assert ln2_hi*Hhi*eta < eps
    log_bound = next(m for m in range(1, 41) if
                     sum(Q(m)**j/factorial(j) for j in range(101)) > 2*norm/eps+1)
    global_error = eps*log_bound/radius
    assert global_error <= Q("1.73056e-9")

    centers = {"9/64":Q(".14047376"), "41/64":Q(".64047376")}
    wide_half = Q(".014")
    root_half = Q(".00000002")
    small_intervals = unpack(HERE.parent/"81-H67-check"/"curvature.json")["u_intervals"]
    charts = H66["local_bounds"]()
    eps_local, a = Q("6.59e-16"), Q(".001")
    x_min = Q(1)
    for key, center in centers.items():
        left, right, local_eta = charts[key]
        assert left < center-wide_half-a < center+wide_half+a < right
        assert ln2_hi*Hhi*local_eta < eps_local
        small_lo, small_hi = map(Q, small_intervals[key])
        assert center-wide_half < small_lo < center-root_half < center+root_half < small_hi < center+wide_half
        x_min = min(x_min, center-root_half-small_lo, small_hi-center-root_half)
        name = "valley" if key=="9/64" else "peak"
        disc = unpack(HERE.parent/"81-H67-check"/f"energy-{name}-wide.json")
        assert Q(disc["radius"]) >= Q(1,16) and Q(disc["energy_upper"]) < 182
    local_error = H67["lobatto_error"](eps_local, 366, Q(1,16), 7, a)
    assert local_error < Q("5.007e-12")

    def min_slope(distance):
        # Distance to the nearer stationary point of harmonic one is <=1/4.
        # At distance >=distance the sine factor is >=sin(2*pi*distance).
        t = tau_lo*distance
        assert 0 < t < 1
        sin_low = t-t**3/6
        return ln2_lo*Hlo*(tau_lo*amp_lo*sin_low-2*tau_hi*second)

    assert x_min >= Q(".00017374")
    local_model = min_slope(x_min)
    far_model = min_slope(wide_half-root_half)
    local_gap = local_model-local_error
    far_gap = far_model-global_error
    assert local_gap > Q("1.74e-11") and far_gap > Q("8e-11")
    derivative_abs = ln2_hi*Hhi*tau_hi*(amp_hi+2*second)+global_error
    denom_lo = ln2_lo*(Hlo-eps)-derivative_abs
    denom_hi = ln2_hi*(Hhi+eps)+derivative_abs
    assert denom_lo > Q(".693") and denom_hi < Q(".694")
    # Gamma' = -J'/(ln2*J - J'); J' has the sign of H'.
    return {
        "verified_strip_half_width": str(radius), "normalized_residual_norm_bound": str(norm),
        "strip_log_majorant": log_bound, "global_real_error": str(eps),
        "first_harmonic_stationary_points_radius": str(root_half),
        "collar_centers": [str(v) for v in centers.values()], "collar_half_width": str(wide_half),
        "collars": {"model_abs_derivative_lower": lower(local_model),
                    "derivative_error_upper": upper(local_error),
                    "abs_Jprime_lower": lower(local_gap), "abs_Gammaprime_lower": lower(local_gap/denom_hi)},
        "far_arcs": {"model_abs_derivative_lower": lower(far_model),
                     "derivative_error_upper": upper(global_error),
                     "abs_Jprime_lower": lower(far_gap), "abs_Gammaprime_lower": lower(far_gap/denom_hi)},
        "physical_derivative_denominator_lower": lower(denom_lo),
        "physical_derivative_denominator_upper": upper(denom_hi),
    }


def verify():
    strip = unpack(HERE/"energy-strip.json")
    result = compute(Q(strip["strip_half_width"]), Q(strip["global_normalized_residual_norm_upper"]))
    (HERE/"sign.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))

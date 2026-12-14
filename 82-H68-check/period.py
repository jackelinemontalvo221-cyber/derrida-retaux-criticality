"""Verify the period coverage, both derivative signs, and the integer seam."""
import argparse
import json
from fractions import Fraction as Q
from math import factorial
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def integer_seam(strip, h66, strip_derivative):
    """Independent global real-derivative bound by three lines and Cauchy."""
    radius = Q(strip["strip_half_width"])
    bound = Q(strip["global_normalized_residual_norm_upper"])
    eps = Q("1.69e-13")
    # exp(37) exceeds B/eps, and exp(1) < 2.719 by its positive series.
    assert sum(Q(37)**j/factorial(j) for j in range(90)) > bound/eps
    assert sum(Q(1, factorial(j)) for j in range(10))+Q(11, 10*factorial(10)) < Q("2.719")
    derivative_error = Q("2.719") * 37 * eps/radius
    tau_lo, tau_hi = map(Q, ("6.28318", "6.28320"))
    amp_lo, amp_hi = h66["sqrt_bounds"](h66["A"]**2+h66["B"]**2)
    harm = h66["sqrt_bounds"](h66["D"]**2+h66["F"]**2)[1]
    far_angle = tau_lo * Q(".01399998")
    far_Hprime = Q(".69314") * Q(".99999999") * (
        tau_lo*amp_lo*(far_angle-far_angle**3/6)-2*tau_hi*harm)
    assert derivative_error < far_Hprime
    # At physical theta=0 one has |u|=|f(u)|<1e-8 on this lift.
    # h'(0)=2*pi*(B+2F); move across the unknown shift using sup|h''|.
    trigonometric_slope = h66["B"] + 2*h66["F"]
    assert trigonometric_slope < 0
    curvature = tau_hi**2*(amp_hi+4*harm)
    slope_lo = tau_hi*trigonometric_slope-curvature*Q("1e-8")
    slope_hi = tau_lo*trigonometric_slope+curvature*Q("1e-8")
    assert slope_hi < 0
    # f' = h'(H/J)-g'/(log(2)*J).
    Jlo = Q(".99999999")-eps
    ratio_error = eps/Jlo
    def physical_slope(error):
        flo = slope_lo*(1+ratio_error)-error/(Q(".69314")*Jlo)
        fhi = slope_hi*(1-ratio_error)+error/(Q(".69314")*Jlo)
        assert -1 < flo < fhi < 0
        return h66["outward"]([flo/(1+flo), fhi/(1+fhi)], 16)
    assert 0 < strip_derivative < derivative_error
    return {
        "global_residual_derivative_bound_Cauchy": h66["outward"]([0, derivative_error], 18)[1],
        "far_residual_margin_Cauchy": h66["outward"]([far_Hprime-derivative_error, far_Hprime], 18)[0],
        "Gamma_prime_at_integer_phase_Cauchy": physical_slope(derivative_error),
        "Gamma_prime_at_integer_phase": physical_slope(strip_derivative),
    }


def verify(replay):
    disk = runpy.run_path(str(HERE/"energy_strip.py"))
    strip = read(HERE/"energy-strip.json")
    files = [HERE/name for name in strip["panels"]]
    if replay:
        for path in files:
            row = read(path)
            n, total = map(int, row["phase"].split("/"))
            assert disk["panel"](n, total, Q(row["radius"])) == row
    assert disk["collect"](files) == strip
    h67 = runpy.run_path(str(HERE.parent/"81-H67-check"/"unique.py"))["verify"](False)
    signs = runpy.run_path(str(HERE/"sign.py"))
    slope = signs["compute"](Q(strip["strip_half_width"]), Q(strip["global_normalized_residual_norm_upper"]))
    assert slope == read(HERE/"sign.json")
    assert Q(slope["collars"]["abs_Gammaprime_lower"]) > 0
    assert Q(slope["far_arcs"]["abs_Gammaprime_lower"]) > 0
    h66 = signs["H66"]
    # Harmonic one's derivative is positive halfway from the valley to the peak.
    c, s = h66["trig"](Q(".39"))
    assert -h66["A"]*s+h66["B"]*c > Q("4e-9")
    min_phase, max_phase = h67["min"]["phase"], h67["max"]["phase"]
    assert Q(min_phase[1]) < Q(max_phase[0])
    # Explicit physical subintervals of the two far arcs, using H66's clock error.
    r = Q(slope["collar_half_width"])
    v, p = map(Q, slope["collar_centers"])
    shift = Q("1e-8")
    assert v+r < Q(".155")-shift < Q(".626")+shift < p-r
    assert p+r < Q(".655")-shift < Q("1.126")+shift < 1+v-r
    return {
        "stationary_points_per_period": 2,
        "valley_phase": min_phase, "peak_phase": max_phase,
        "Gamma_prime_sign_valley_to_peak": 1,
        "Gamma_prime_sign_peak_to_next_valley": -1,
        "physical_derivative_lower_magnitude_on_far_arcs": slope["far_arcs"]["abs_Gammaprime_lower"],
        "physical_derivative_lower_magnitude_on_the_four_collars": slope["collars"]["abs_Gammaprime_lower"],
        **integer_seam(strip, h66, Q(slope["far_arcs"]["derivative_error_upper"])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-energy", action="store_true")
    result = verify(parser.parse_args().replay_energy)
    (HERE/"period.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))

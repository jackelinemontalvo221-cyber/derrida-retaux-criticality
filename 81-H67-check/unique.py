"""Reproduce the H67 extrema from the H66 localization and H67 certificates.

Add --replay-energy to recompute both 2048-generation integer enclosures.
"""
import argparse
import json
import runpy
from fractions import Fraction as Q
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def verify(replay_energy):
    early = runpy.run_path(str(HERE / "early_bound.py"))["compute"]()
    assert Q(early["disk_radius"]) >= Q(1, 16)
    h66_path = HERE.parent / "80-H66-check"
    h66 = runpy.run_path(str(h66_path / "extrema.py"))
    extrema = h66["calculate"]()
    assert extrema == load(h66_path / "extrema.json")

    if replay_energy:
        recompute = runpy.run_path(str(HERE / "energy_core.py"))["panel"]
    for side, phase in (("valley", "9/64"), ("peak", "41/64")):
        disk = load(HERE / f"energy-{side}-wide.json")
        assert disk["phase"] == phase and Q(disk["radius"]) == Q(1, 16)
        if replay_energy:
            assert disk == recompute(phase, Q(1, 16))

    derivatives = runpy.run_path(str(HERE / "curvature.py"))["certify"]()
    assert derivatives == load(HERE / "curvature.json")
    bounds = derivatives["lobatto"]["true_energy_disk_1_over_16_norm_366"]
    phases = bounds["extremal_phases_if_true_clock"]
    curvature = bounds["phase_curvature_magnitude_if_true_clock"]
    assert 0 < Q(curvature[0]) <= Q(curvature[1])
    result = {}
    for label, phase, sign in (("min", "9/64", 1), ("max", "41/64", -1)):
        lo, hi = map(Q, derivatives["u_intervals"][phase])
        old_lo, old_hi = map(Q, extrema[label]["phase"])
        new_lo, new_hi = map(Q, phases[label])
        # H66 gives |theta-u| < 10^-8. All global candidates are interior.
        assert lo < old_lo-Q("1e-8") < old_hi+Q("1e-8") < hi
        assert old_lo < new_lo < new_hi < old_hi
        assert old_hi-old_lo > Q("22.26")*(new_hi-new_lo)
        result[label] = {
            "phase": phases[label], "Gamma": extrema[label]["Gamma"],
            "natural_coordinate_curvature_window": derivatives["u_intervals"][phase],
            "sign_of_phase_second_derivative": sign,
            "phase_second_derivative_magnitude": curvature,
            "number_of_global_extrema_of_this_type_modulo_one": 1,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-energy", action="store_true")
    args = parser.parse_args()
    result = verify(args.replay_energy)
    (HERE / "unique.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))

"""Enclose all six phase differences from H61 finite-energy brackets."""
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import runpy


HERE = Path(__file__).resolve().parent
H61 = HERE.parent / "75-H61-check"
prior = runpy.run_path(str(H61 / "sign.py"))
outward = prior["outward"]
PHASES = [Q(0), Q(1, 4), Q(1, 2), Q(3, 4)]


def root_intervals(m, files, phases=PHASES):
    # Radius loss in generations and stop-loss in units of 2**m F, respectively.
    scale = Q(45, 44)
    radius_error = 128 * 10**10 * scale**9 / (8 * m**8) + scale**2 / (10**29 * m)
    tail_loss = Q(80, 2**(m // 10))
    profile_hash = hashlib.sha256(prior["PROFILE"].read_bytes()).hexdigest()
    result = {}
    for source in files:
        data = json.loads(source.read_text(encoding="utf-8"))
        assert data["profile_sha256"] == profile_hash
        for row in data["rows"]:
            theta = Q(row["phase"])
            assert row["M"] == m and m >= 1024 and theta not in result
            slow, shigh = map(Q, row["s_lo_hi"])
            assert 1000 < slow < shigh
            low_r, high_r = map(Q, row["r_minus_M"])
            assert 5 < low_r - radius_error < high_r + radius_error < 8
            energy_low = Q(row["scaled_F_at_s_low"][0])
            energy_high = Q(row["scaled_F_at_s_high"][1]) + tail_loss
            factor = 2**theta.numerator
            power = theta.denominator
            assert 0 < energy_high and 0 < energy_low
            assert factor * energy_low**power > 1 > factor * energy_high**power
            result[theta] = low_r - radius_error, high_r + radius_error
    assert sorted(result) == sorted(phases)
    return result


def enclose(m):
    files = [H61 / f"high-{m}-tight.json", HERE / f"q{m}-tight.json"]
    roots = root_intervals(m, files)
    contrasts = {}
    for a, b in combinations(PHASES, 2):
        # Gamma(b) - Gamma(a) = b-a + d(a) - d(b).
        contrasts[a, b] = (b-a + roots[a][0] - roots[b][1],
                           b-a + roots[a][1] - roots[b][0])
    quarters = contrasts[Q(1, 4), Q(3, 4)]
    half = contrasts[Q(0), Q(1, 2)]
    assert contrasts[Q(0), Q(1, 4)][1] < 0 < half[0]
    assert contrasts[Q(1, 2), Q(3, 4)][0] > 0
    assert quarters[0] > half[1]
    return {
        "M": m,
        "inputs": [f.name for f in files],
        "Gamma(b)-Gamma(a)": {
            f"{a},{b}": outward(bounds, 22) for (a, b), bounds in contrasts.items()
        },
        "full_peak_to_trough_lower_bound": outward(quarters, 22)[0],
        "gain_over_half_contrast_percent": outward(
            (100*(quarters[0]/half[1]-1), 100*(quarters[1]/half[0]-1)), 6),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--M", nargs="+", type=int, default=[1024, 1536, 2048])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prior["prove_bounds"]()
    result = json.dumps([enclose(m) for m in args.M], indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")

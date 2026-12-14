"""Compare the six sampled phases and bound the uniform finite-tree error."""
from fractions import Fraction
from pathlib import Path
import argparse
import json
import runpy


HERE = Path(__file__).resolve().parent
H64 = HERE.parent / "78-H64-check"
audit = runpy.run_path(str(H64 / "quarter_range.py"))
outward = audit["outward"]
valley, peak = Fraction(9, 64), Fraction(41, 64)
quarter, three_quarters = Fraction(1, 4), Fraction(3, 4)


def certify(m):
    phases = sorted(audit["PHASES"] + [valley, peak])
    files = [audit["H61"] / f"high-{m}-tight.json", H64 / f"q{m}-tight.json",
             HERE / f"q{m}-tight.json"]
    roots = audit["root_intervals"](m, files, phases)

    def contrast(a, b):
        low_a, high_a = roots[a]
        low_b, high_b = roots[b]
        return (b - a + low_a - high_b, b - a + high_a - low_b)

    basic = contrast(valley, peak)
    tail_loss = Fraction(80, 2**(m // 10))
    for row in json.loads(files[-1].read_text(encoding="utf-8"))["rows"]:
        phase = Fraction(row["phase"])
        j = phase.numerator
        assert phase in (valley, peak) and phase.denominator == 64
        p = 2**j * Fraction(row["scaled_F_at_s_low"][0])**64
        q = 2**j * (Fraction(row["scaled_F_at_s_high"][1]) + tail_loss)**64
        assert p > 1 > q > 0
        left, right = roots[phase]
        # H58 gives a lower bound log(2) on every secant slope of d(theta).
        left += (p-1)/(64*p)
        right -= (1-q)/64
        assert left < right
        roots[phase] = left, right
    new = contrast(valley, peak)
    assert basic[0] < new[0] < new[1] < basic[1]
    old = contrast(quarter, three_quarters)
    order = [valley, quarter, Fraction(0), Fraction(1, 2), three_quarters, peak]
    assert all(contrast(a, b)[0] > 0 for a, b in zip(order, order[1:]))
    assert new[0] > old[1] > old[0] > 0

    scale = Fraction(45, 44)
    E = 128 * 10**10 * scale**9 / (8 * m**8) + scale**2 / (10**29 * m)
    B = tail_loss
    assert Fraction(15, 2) + E < roots[0][0] + 1
    # log(2) > 2/3. Y=2^-56 times the mean at depth m+56.
    uniform = Fraction(3, 2) * (E + (B + Fraction(1, 2**56)) / (Fraction(1, 2)-B))
    if m == 2048:
        assert uniform < Fraction(991, 10**18)

    return {
        "M": m,
        "Gamma(41/64)-Gamma(9/64)": outward(new, 22),
        "before_using_endpoint_margins": outward(basic, 22),
        "Gamma(9/64)": outward(contrast(0, valley), 22),
        "Gamma(41/64)": outward(contrast(0, peak), 22),
        "Gamma(1/4)-Gamma(9/64)": outward(contrast(valley, quarter), 22),
        "Gamma(41/64)-Gamma(3/4)": outward(contrast(three_quarters, peak), 22),
        "old_quarter_contrast": outward(old, 22),
        "gain_over_quarter_contrast_percent": outward(
            (100*(new[0]/old[1]-1), 100*(new[1]/old[0]-1)), 6),
        "peak_to_trough_lower_bound": outward(new, 22)[0],
        "uniform_clock_error_upper": outward((0, uniform), 24)[1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--M", nargs="+", type=int, default=[1024, 1536, 2048])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audit["prior"]["prove_bounds"]()
    result = json.dumps([certify(m) for m in args.M], indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")

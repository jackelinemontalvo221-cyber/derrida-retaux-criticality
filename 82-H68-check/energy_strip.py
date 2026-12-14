"""Certified disks of the true H67 free energy across one clock period."""
import argparse
import json
from fractions import Fraction as Q
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
H67 = runpy.run_path(str(HERE.parent / "81-H67-check" / "energy_core.py"))
START = Q(4075, 2)
RADIUS = Q(1, 32)
DREF = Q("6.9219669747001871")


def collect(paths):
    """Join exact adjacent real s cells before taking the periodic quotient."""
    records = [(path.name, json.loads(path.read_bytes())) for path in paths]
    records.sort(key=lambda item: Q(item[1]["s_interval"][0]))
    rows = [r for _, r in records]
    assert rows
    clock = H67["high"]["real_time"]
    left = Q(rows[0]["s_interval"][0])
    right = left
    for row in rows:
        lo, hi = map(Q, row["s_interval"])
        index, pieces = map(int, row["phase"].split("/"))
        assert lo == START+Q(index,pieces) and hi == START+Q(index+1,pieces)
        assert lo == right < hi
        right = hi
        assert Q(row["terminal_negative_norm_upper"]) < Q(1,2)
        assert Q(row["transition_TV_upper"]) < 2
    radius = min(Q(row["radius"]) for row in rows)
    energy = max(Q(row["energy_upper"]) for row in rows)
    lo, hi = clock(left), clock(right)
    assert 6 < lo[0]-2048 <= hi[1]-2048 < Q("7.9")
    assert hi[0]-lo[1] > 1
    assert hi[1]-2048-DREF+radius < 1
    assert radius <= Q(1,8)
    # The real map is continuous and strictly increasing. Analytic equality
    # of periodic translates follows on each overlap from their shared real
    # interval and the identity theorem; hence one full period covers the strip.
    # The H66 trigonometric polynomial satisfies |H|<2 here (see proof).
    return {"strip_half_width":str(radius), "s_interval":[str(left),str(right)],
            "u_period_start_enclosure":[str(t-2048-DREF) for t in lo],
            "u_period_end_enclosure":[str(t-2048-DREF) for t in hi],
            "energy_modulus_upper":str(energy),
            "global_normalized_residual_norm_upper":str((2*energy+2).__ceil__()),
            "panels":[name for name, _ in records]}


def panel(index, pieces=4, radius=RADIUS):
    assert 0 <= index < pieces
    lo = START + Q(index, pieces)
    hi = lo + Q(1, pieces)
    return H67["panel"](f"{index}/{pieces}", radius, endpoints=(lo, hi))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("--pieces", type=int, default=4)
    parser.add_argument("--radius", type=Q, default=RADIUS)
    parser.add_argument("--collect", nargs="+", type=Path)
    args = parser.parse_args()
    if args.collect:
        result=collect(args.collect)
        dest=HERE/"energy-strip.json"
    else:
        result = panel(args.index, args.pieces, args.radius)
        dest = HERE / f"energy-{args.index}-of-{args.pieces}-r{args.radius.denominator}.json"
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result), flush=True)

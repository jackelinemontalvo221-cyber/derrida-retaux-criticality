"""Integer-phase drift. All bracket tests and finite extrapolants use rationals."""
import argparse
import json
import runpy
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
H58 = runpy.run_path(str(ROOT / "72-H58-check" / "verify.py"))
H6 = runpy.run_path(str(ROOT / "17-H6-check" / "certificate_binary.py"))
square = H58["base"]["square_coefficients"]
outward = H58["interval"]
clock = json.loads((ROOT / "84-H70-check" / "clock-tight-65536.json").read_bytes())
R_LOW, R_HIGH = map(Q, clock["R_infinity"])


def readout(n, m, engine, bits=272, extra=43, switch=110):
    """Enclose 2^m F by computing the exact mean lost beyond each shrinking cone."""
    scale = 1 << bits
    p = Q(1, 5) + 1 / n**2
    width = m + extra
    assert 2 <= switch <= width and 0 < p < 1
    row = [int(p * scale), int(2 * p * scale)]
    error = 1
    excess = excess_error = 0
    for k in range(width, 0, -1):
        if k == switch:
            # From tilted tails to ordinary tails. Excess is in squared units.
            row = [v >> j for j, v in enumerate(row)]
            error += 1
            excess >>= k
            excess_error = (excess_error >> k) + 2
        tilted = k > switch
        length = min(2 * len(row), k)
        row += [0] * (length - len(row))
        total = sum(row)
        slot = (2 * total.bit_length() + 7) // 8 or 1
        conv = square(row, slot, engine if engine.gmp else None)
        # 2^k times E[(X-k)^+] in tilted mode, E[(X-k)^+] otherwise.
        # The lost mean is recovered even if the ordinary support is enormous.
        factor = 1 if tilted else 2
        excess *= factor
        excess_error *= factor
        if length == k:
            excess += conv[-1]
            excess_error += error * (2 * total + k * error)
        if tilted:
            # The true nonnegative linearized row has sum <= 1+sum(T).
            # The remaining quadratic term costs at most 1.5 k error^2.
            error += (error * (total + 3 * k * error) >> bits) + 1
            row = [max(0, v + (((2 * a) - b) >> (bits + 1)))
                   for v, a, b in zip(row[1:], conv, conv[1:])]
        else:
            error = 2 * error + (2 * k * error**2 >> bits) + 1
            row = [max(0, 2 * v + ((a - b) >> bits))
                   for v, a, b in zip(row[1:], conv, conv[1:])]
        assert error < scale
    # At k=0 the entire mean is excess. Its free-energy error is at most one.
    unit = scale**2
    return (Q(excess - excess_error - unit, unit << extra),
            Q(excess + excess_error, unit << extra))


# Each candidate is an exact decimal. Only the two sign tests validate it.
EXTRA = {
    2560: ("1010.7561101278267", "1010.7561101278273"),
    3840: ("1519.4528438673868", "1519.4528438673875"),
    5120: ("2028.3241189982649", "2028.3241189982655"),
}


def certify(candidate):
    m, n = candidate
    engine = H6["PackedSquare"](1, None)
    try:
        return readout(n, m, engine)
    finally:
        engine.close()


def observations():
    roots = {}
    for source in ("intervals.json", "larger.json"):
        rows = json.loads((ROOT / "72-H58-check" / source).read_bytes())["rows"]
        for row in rows:
            if row["theta"] != "0":
                continue
            assert Q(row["scaled_F_at_N_low"][0]) > 1 > Q(row["scaled_F_at_N_high"][1])
            roots[row["M"]] = tuple(map(Q, row["N_exact_bracket"]))
    roots.update({m: tuple(map(Q, pair)) for m, pair in EXTRA.items()})
    return roots


def cross_check():
    """Compare with the H58 ordinary-atom recursion at the same rational inputs."""
    roots = observations()
    engine = H6["PackedSquare"](1, None)
    try:
        for m in (80, 640):
            n = sum(roots[m]) / 2
            low, high = readout(n, m, engine)
            direct, _ = H58["certificate"](n, m, engine if engine.gmp else None,
                                           cut=1, extra=60, offsets=(0,))
            assert max(low, direct[0]) <= min(high, direct[1])
            assert abs(low - direct[0]) < Q(1, 10**32)
    finally:
        engine.close()


def report(checks):
    roots = observations()
    values = {}
    for m, (a, b) in sorted(roots.items()):
        x, y = H58["residual"](m, Q(0), a, b)
        assert a < b and x > R_HIGH
        values[m] = (a * (x - R_HIGH), b * (y - R_LOW))
    samples = {}
    for m, (a, b) in sorted(roots.items()):
        lower, upper = values[m]
        row = {"N": outward((a, b), 15), "R": outward(H58["residual"](m, Q(0), a, b), 15),
               "N_times_drift": outward(values[m], 10)}
        if m in EXTRA:
            lo, hi = checks[m]
            assert lo[0] > 1 > hi[1], (m, outward(lo, 18), outward(hi, 18))
            row["scaled_F_at_N_low"] = outward(lo, 18)
            row["scaled_F_at_N_high"] = outward(hi, 18)
        if m % 2 == 0 and m // 2 in values:
            c, d = roots[m // 2]
            previous_low, previous_high = values[m // 2]
            assert previous_low > upper and d < a
            log = H58["h50"]["log_rational"]
            slope = ((lower - previous_high) / log(a / d)[0],
                     (upper - previous_low) / log(b / c)[1])
            extrapolation = (lower + d * (lower - previous_high) / (a - d),
                             upper + c * (upper - previous_low) / (b - c))
            row["log_secant_from_half_m"] = outward(slope, 10)
            row["intercept_in_inverse_N_from_half_m"] = outward(extrapolation, 10)
        samples[str(m)] = row
    return {"R_infinity": clock["R_infinity"], "samples": samples,
            "scope": "Finite intervals only. Extrapolants do not bound a limiting coefficient."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("The certificate needs assertion checks.")
    cross_check()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        candidates = {(m, j): pool.submit(certify, (m, Q(n)))
                      for m in sorted(EXTRA, reverse=True) for j, n in enumerate(EXTRA[m])}
        checks = {m: [candidates[m, j].result() for j in range(2)] for m in EXTRA}
    result = report(checks)
    (HERE / "drift.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for m, row in result["samples"].items():
        print(m, row["N_times_drift"], row.get("intercept_in_inverse_N_from_half_m"))


if __name__ == "__main__":
    main()

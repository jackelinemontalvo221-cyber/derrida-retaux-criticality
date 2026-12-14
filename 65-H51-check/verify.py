"""Check the location of the supercritical minimum and its outer log response."""
import argparse
import json
import runpy
from fractions import Fraction
from math import ceil, cos, log, pi, sin
from pathlib import Path

root = Path(__file__).resolve().parents[1]
h47 = runpy.run_path(str(root / "59-H47-check" / "verify.py"))
ceil_div = h47["ceil_div"]
square = h47["square_coefficients"]


def enclose(x, scale):
    y = x * scale
    return y.numerator // y.denominator, ceil_div(y.numerator, y.denominator)


def survival(N, height, bits, gmp):
    scale = 1 << bits
    p = Fraction(1, 5) + Fraction(1, N*N)
    weights = {0: 1-p, 2: p}
    lo, hi = map(list, zip(*(enclose(weights.get(i, Fraction(0)), scale)
                              for i in range(height+1))))
    slot = ceil_div(2*bits+(height+1).bit_length()+2, 8)
    bounds = []
    for i in range(height+1):
        bounds.append((scale-hi[0], scale-lo[0]))
        if i < height:
            left, right = square(lo, slot, gmp), square(hi, slot, gmp)
            left[1] += left[0]
            right[1] += right[0]
            lo = [v//scale for v in left[1:]]
            hi = [min(scale, ceil_div(v, scale)) for v in right[1:]]
    return bounds


def summarize(N, gmp):
    height = 2*N+5
    bits = height+112
    scale = 1 << bits
    bounds = survival(N, height, bits, gmp)
    center = lambda k: Fraction(sum(bounds[k]), 2*scale)
    imin = min(range(height+1), key=lambda k: bounds[k][1])
    assert 0 < imin < height
    assert all(bounds[imin][1] < bounds[i][0] for i in range(height+1) if i != imin)
    signs = []
    for i in range(height):
        if bounds[i+1][0] > bounds[i][1]:
            signs.append(1)
        elif bounds[i+1][1] < bounds[i][0]:
            signs.append(-1)
        else:
            raise ValueError(("indeterminate first difference", N, i))
    switches = [i for i in range(1,height) if signs[i] != signs[i-1]]
    # Fractional interpolation estimates the vertex of the parabola through three points.
    l, m, r = center(imin-1), center(imin), center(imin+1)
    vertex = imin + float((l-r)/(2*(l-2*m+r)))
    tmin = 2*pi/5
    probes = {}
    for t in (0.5,1.,1.5,1.75,2.,tmin):
        i = round(t*N)
        z = 1.25*i/N
        amplitude = 6.25 / sin(z)**2
        b = 2.5*cos(z)/sin(z)
        probes[f"{t:.5f}"] = {"n":i, "N_times_relative_error": N*(N*N*float(center(i))/amplitude-1),
                               "predicted_slope":1.5*b}
    return {"N":N,"verified_through":height,"bits":bits,"all_sign_changes":switches,
            "min_generation":imin,"vertex_interpolation":vertex,
            "delay_at_vertex":vertex-N*tmin,
            "delay_after_log":vertex-N*tmin-1.5*log(N),
            "widest_probability_interval":float(Fraction(max(v-u for u,v in bounds),scale)),
            "outer_probes":probes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes",nargs="*",type=int,default=[20,40,80,160,320,640])
    parser.add_argument("--gmp",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    gmp = None
    if args.gmp:
        helper = runpy.run_path(str(root / "17-H6-check" / "certificate_binary.py"))
        gmp = helper["PackedSquare"](1,None)
        if not gmp.gmp:
            raise RuntimeError("Optional GMP unavailable; omit --gmp.")
        assert square([3,17,5],4,gmp) == square([3,17,5],4)
    rows = []
    for N in args.sizes:
        if N < 10:
            raise ValueError("Use N>=10.")
        row = summarize(N, gmp)
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

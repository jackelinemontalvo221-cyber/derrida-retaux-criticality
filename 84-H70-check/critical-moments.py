"""Enclose tilted centered moments by the H6 exact binary cone and scalar recursions."""
import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
h6 = runpy.run_path(str(HERE.parent / "17-H6-check" / "certificate_binary.py"))
ceil = h6["up"]
order = 6


def run(targets, lanes):
    N = max(targets)
    scale = 2 ** (32*lanes-1)
    head = 32*lanes+6
    row = np.zeros((3, lanes), dtype="<u4")
    row[2] = h6["words"](4*scale//5, lanes)
    error = 1
    moments = [(8*scale//5, ceil(8*scale, 5)) if j%2 == 0 else (0, 0)
               for j in range(order+1)]
    engine = h6["PackedSquare"](lanes, None)
    try:
        for n in range(N+1):
            weighted = sum(h6["number"](row[k]) << (head-k)
                           for k in range(1,min(len(row),head+1)))
            r_hi = scale-(weighted >> head)
            r_lo = max(0, scale-ceil(weighted+3*scale, 1 << head)-ceil(error,2))
            if n in targets:
                lo,hi = moments[0]
                result = dict(n=n, scale=scale, f=moments, r=[r_lo,r_hi],
                              a=[(lo-r_hi)*scale//lo, ceil((hi-r_lo)*scale,hi)],
                              l1_error=error)
                assert result["a"][0] > 0
                (HERE / f"critical-moments-{n}.json").write_text(
                    json.dumps(result,indent=2)+"\n",encoding="utf8")
                print(n, "finite moment enclosures saved", flush=True)
            if n == N:
                break
            new = []
            for j in range(order+1):
                if j == 1:
                    new.append((0,0))
                    continue
                low = sum(math.comb(j,k)*moments[k][0]*moments[j-k][0]
                          for k in range(j+1))
                high = sum(math.comb(j,k)*moments[k][1]*moments[j-k][1]
                           for k in range(j+1))
                c = (-1)**j*(2-2**j)
                low += c*(r_lo if c>0 else r_hi)**2
                high += c*(r_hi if c>0 else r_lo)**2
                new.append((max(0,low//(2*scale)),ceil(high,2*scale)))
            moments = new
            total = h6["number"](row.sum(axis=0,dtype=np.uint64))
            row, count = engine.step(row,r_lo,N+head-n-1)
            error = ceil(2*(r_hi+total)*error+error**2+2*(r_hi-r_lo)*total,2*scale)+count
            assert error < scale//100
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n",nargs="+",type=int)
    parser.add_argument("--lanes",type=int,default=4)
    args = parser.parse_args()
    run(set(args.n),args.lanes)

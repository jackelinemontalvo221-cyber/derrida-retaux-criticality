"""Enclose the oscillation over every integer in a finite dyadic block."""
import argparse
import json
import runpy
from fractions import Fraction as Q
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
api = runpy.run_path(str(ROOT/"72-H58-check"/"verify.py"))


def block(j, replay):
    out = HERE/f"block-{j}.json"
    saved = json.loads(out.read_bytes())["rows"] if replay else {}
    rows = {}
    engine = runpy.run_path(str(ROOT/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
    try:
        for m in range(2**j,2**(j+1)+1):
            if replay:
                lo, hi = map(Q,saved[str(m)]["N"])
            else:
                mid = Q(round(api["predictor"](m,Q(0))*10**9),10**9)
                lo, hi = mid-Q(1,10**7), mid+Q(1,10**7)
            low, _ = api["certificate"](lo,m,engine,cut=1,extra=45,offsets=(0,))
            high, _ = api["certificate"](hi,m,engine,cut=1,extra=45,offsets=(0,))
            assert low[0]>1>high[1], (m, float(low[0]), float(high[1]))
            enclosure = api["interval"](api["residual"](m,Q(0),lo,hi),10)
            rows[str(m)] = {"N":[str(lo),str(hi)], "R":enclosure}
    finally:
        engine.close()
    lows = [Q(row["R"][0]) for row in rows.values()]
    highs = [Q(row["R"][1]) for row in rows.values()]
    osc = api["interval"]([max(lows)-min(highs), max(highs)-min(lows)],10)
    result = {"j":j,"integers":[2**j,2**(j+1)],"oscillation":osc,"rows":rows}
    if replay:
        assert result == json.loads(out.read_bytes())
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    return osc


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("j", type=int)
    parser.add_argument("--replay", action="store_true")
    args=parser.parse_args()
    print(args.j,block(args.j,args.replay))

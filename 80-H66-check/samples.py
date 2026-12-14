"""Finite-tree energy bounds at rational nodes in the initial scale s."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
import hashlib
import json
import math
import runpy
import os

HERE = Path(__file__).resolve().parent
DATA = HERE / "samples1024.json"
M = 1024
ORIGIN = Q(8123, 8)
STEP = Q(1, 64)
source = runpy.run_path(str(HERE.parent / "75-H61-check" / "high.py"))

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--indices", nargs="*", type=int)
    parser.add_argument("--mesh", choices=["grid", "midpoints", "edges"], default="grid")
    parser.add_argument("--check", action="store_true",
                        help="verify all coordinates and transcendental inputs with rational series")
    args = parser.parse_args()
    base = HERE.parent / "17-H6-check" / "certificate_binary.py"
    engine = runpy.run_path(str(base))["PackedSquare"](1, None)
    assert engine.gmp
    data=DATA
    step=STEP
    order = list(range(0,65,4)) + list(range(2,65,4)) + list(range(1,65,2))
    nodes = {i:ORIGIN+i*STEP for i in order}
    if args.mesh=="midpoints":
        data=HERE/"samples128-odd.json"
        step=Q(1,128)
        order=list(range(1,128,2))
        nodes={i: ORIGIN+i*step for i in order}
    if args.mesh=="edges":
        data=HERE/"samples-edges.json"
        step=Q(1,2**20)
        # 24 rational Lobatto proxy nodes, with panel endpoints already in samples1024.json.
        indices=[round((1-math.cos(math.pi*i/23))*2**16) for i in range(1,23)]
        order=indices+[7*2**17+i for i in indices]
        nodes={i: ORIGIN+i*step for i in order}
    result = {"M": M, "depth": M+56,
              "profile_sha256": hashlib.sha256(source["profile"].read_bytes()).hexdigest(),
              "s_origin": str(ORIGIN), "s_step": str(step), "rows": {}}
    if data.exists():
        previous = json.loads(data.read_bytes())
        assert all(previous[k] == v for k,v in result.items() if k != "rows")
        result = previous
    if args.check:
        verifier=runpy.run_path(str(HERE.parent/"75-H61-check"/"check_inputs.py"))
        assert set(result["rows"]) == {str(i) for i in order}
        for bits in [M+56+80+32,140]:
            unit=1<<bits
            el,eu=verifier["exp_bounds"](Q(2),unit)
            lower,upper=source["elm"](Q(2),"exp",unit)
            assert Q(lower,unit)<=el<=eu<=Q(upper,unit)
            for i,row in result["rows"].items():
                s=Q(row["s"])
                assert s==nodes[int(i)]
                l,u=source["elm"](2/s,"exp",unit)
                a,b=verifier["exp_bounds"](2/s,unit)
                assert Q(l,unit)<=a<=b<=Q(u,unit)
                if bits==140:
                    l,u=source["elm"](s,"ln",unit)
                    a,b=verifier["log_bounds"](s)
                    assert Q(l,unit)<=a<=b<=Q(u,unit)
                    left,right=map(Q,row["r_minus_M"])
                    assert left<=s+(el-3)*a/2-M<=s+(eu-3)*b/2-M<=right
        print(f"{len(order)} exact grid and input enclosures verified in {data.name}")
        engine.close()
        return
    for i in (order if args.indices is None else args.indices):
        key = str(i)
        if key in result["rows"]:
            continue
        s = nodes[i]
        lo,hi = source["bound"](s,M,engine)
        offset = [v-M for v in source["real_time"](s)]
        result["rows"][key] = {
            "s": str(s),
            "r_minus_M": source["h"]["show"](offset,30),
            "scaled_F": source["h"]["show"]([lo,hi],30),
            "scaled_finite_mean": source["h"]["show"]([lo+Q(1,2**56),hi],30),
        }
        tmp = data.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        os.replace(tmp,data)
        print(i, "done", flush=True)
    engine.close()

if __name__ == "__main__":
    main()

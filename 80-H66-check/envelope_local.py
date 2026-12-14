"""Compute the M=2048 analytic proxy on two prescribed rational local meshes."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
import json
import math
import runpy


HERE=Path(__file__).resolve().parent
proxy=runpy.run_path(str(HERE/"envelope_proxy.py"))
api=proxy["api"]
source=HERE.parent/"79-H65-check"/"q2048-tight.json"


def compute(root, rows, engine):
    output={"M":2048,"cap":160,"late":8,"bits":176,
            "half_width":"1/64","nodes":19,"rows":{}}
    if root.exists(): output=json.loads(root.read_bytes())
    for rec,indices in rows:
        phase=rec["phase"]
        lo,hi=map(Q,rec["s_lo_hi"])
        center=Q(round((lo+hi)*512),1024)
        for i in indices:
            key=f"{phase}:{i}"
            if key in output["rows"]:continue
            if i<0: s=[lo,hi][i+2]
            else: s=center+Q(round(2**18*math.cos(math.pi*i/18)),2**24)
            low,high=proxy["proxy"](s,2048,160,8,176,engine)
            d=tuple(x-2048 for x in api["real_time"](s))
            if i<0:
                old_lo,old_hi=map(Q,rec[("scaled_F_at_s_low","scaled_F_at_s_high")[i+2]])
                # Both computations overlap at every archived endpoint.
                assert max(low,old_lo)<=min(high,old_hi)
            output["rows"][key]={"phase":phase,"index":i,"center":str(center),
                "s":str(s),"r_minus_M":api["h"]["show"](d,32),
                "proxy":api["h"]["show"]((low,high),32)}
            tmp=root.with_suffix(".stage")
            tmp.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8");tmp.replace(root)
            print(key,output["rows"][key]["proxy"],flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("out",type=Path)
    cli.add_argument("--phase",action="append",required=True)
    cli.add_argument("--indices",nargs="+",type=int,required=True)
    args=cli.parse_args()
    upstream=json.loads(source.read_bytes())["rows"]
    engine=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
    compute(args.out,[(row,args.indices) for row in upstream if row["phase"] in args.phase],engine)
    engine.close()

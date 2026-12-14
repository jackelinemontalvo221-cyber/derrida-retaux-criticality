"""Exact combinations of direct inverse-radius interval certificates."""
from argparse import ArgumentParser
from pathlib import Path
from fractions import Fraction as Q
import json
import runpy
root=Path(__file__).resolve().parent
show=runpy.run_path(str(root/"inner.py"))["show"]

def weighted(pairs):
    low=high=Q(0)
    for w,vals in pairs:
        l,u=sorted(w*x for x in vals)
        low+=l
        high+=u
    return (low,high)

def compute(files):
    idx={}
    for df in files:
        for v in json.loads(df.read_text(encoding="utf8"))["rows"]:
            idx[v["M"],Q(v["phase"])]=tuple(map(Q,v["r"]))
    out=[]
    for m,t in sorted(idx):
        if t!=Q(1,2) or (m,0) not in idx: continue
        row={"M":m}
        raw=weighted([(1,idx[m,0]),(-1,idx[m,t])])
        row["half_minus_radius_gap"]=show([v+t for v in raw])
        for d,ks in ((1,[0,1]),(3,[-1,0,1,2]),(5,list(range(-2,4)))):
            if any((m+k,0) not in idx for k in ks): continue
            pairs=[(-1,idx[m,t])]
            for i in ks:
                w=Q(1)
                for j in ks:
                    if j!=i: w*=(t-j)/(i-j)
                pairs.append((w,idx[m+i,0]))
            row["degree"+str(d)]=show(weighted(pairs),20)
        out.append(row)
    return out

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=compute(args.data)
    print(json.dumps(out,indent=2))
    args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


"""H6 row 1000, checked against the analytic first shape on every lattice site."""
import json
import runpy
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"exit-runtime"))
from flint import arb, ctx
h6=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))

def run():
    N,C,lanes=1000,32000,4
    S=2**127
    ctx.prec=180
    rd=h6["number"]; ceil=h6["up"]
    data=json.loads((HERE/"critical-moments-1000.json").read_bytes())
    a=arb(data["a"][0]).union(arb(data["a"][1]))/S
    g=arb(data["f"][0][0]).union(arb(data["f"][0][1]))/S
    B=a*g
    row=np.zeros((3,lanes),dtype="<u4")
    row[2]=h6["words"](4*S//5,lanes)
    eng=h6["PackedSquare"](lanes,None)
    eta=1
    try:
        for i in range(N):
            head=132
            qs=sum(rd(row[k])<<(head-k) for k in range(1,min(len(row),head+1)))
            rhi=S-(qs>>head)
            rlo=max(0,S-ceil(qs+3*S,1<<head)-ceil(eta,2))
            mass=rd(row.sum(axis=0,dtype=np.uint64))
            row,cnt=eng.step(row,rlo,N+C-i-1)
            eta=ceil(2*(rhi+mass)*eta+eta**2+2*(rhi-rlo)*mass,2*S)+cnt
    finally:
        eng.close()
    pre=second=0
    err=arb(0).union(arb(eta))
    for k in range(1,C+1):
        atom=rd(row[k])
        old=((atom+err)/(S*B*a)+2*(pre+err)/(S*B)
             +a*(second+max(0,k-2)*err)/(S*B)-1-(k-1)*a)/a
        x=a*(k-1); z=2+x
        f=-(-x).exp()/2*(1/z+2/z**2+2/z**3)
        weighted=abs(old-f)*(1+a*k/2)**4
        assert weighted < arb(1)/50, (k,weighted)
        second+=pre
        pre+=atom
    # H6 certified X tail <=4e-12 and a>1/500; weighted |f| is decreasing for x>=64.
    x=a*C
    assert x>64 and (-x).exp()*(1+x/2+a/2)**4 < arb(1)/1000
    print("norm of (K-a^2 f)/a^2 <= 1/50, all sites at 1000", flush=True)
    (HERE/"tail-initial.json").write_text(json.dumps({"n":N,"cutoff":C,"normalized_shape_error":"1/50"},indent=2)+"\n")

if __name__=="__main__":
    run()

"""Enclose the truncated analytic energy proxy using dyadic tilted tails before the last 32 steps."""
from fractions import Fraction as Q
from pathlib import Path
from argparse import ArgumentParser
import json
import runpy
import time

HERE=Path(__file__).resolve().parent
api=runpy.run_path(str(HERE.parent/"75-H61-check"/"high.py"))
sq=api["h"]["OLD"]["square_coefficients"]
ceil_div=api["cdiv"]


def proxy(s,m,cap,late,bits,engine):
    unit=1<<bits
    cut=m-32
    tails=api["exact_initial"](s,m,unit,tilted_tails=True)
    need=m+max(cap,late+1)
    tails=(tails+[(0,0)]*need)[:need]
    lo=[a for a,b in tails]
    hi=[b for a,b in tails]
    for n in range(cut):
        width=ceil_div(2*max(hi).bit_length()+len(hi).bit_length()+1,8)
        low=sq(lo,width,engine)
        high=sq(hi,width,engine)
        lo=[max(0,a+((2*x-y)>>(bits+1))) for a,x,y in zip(lo[1:],low,high[1:])]
        hi=[a+ceil_div(2*x-y,2*unit) for a,x,y in zip(hi[1:],high,low[1:])]
    # The unweighted atom interval p(k)=T(k-1)/2^(k-1)-T(k)/2^k.
    low=[unit-hi[0]]+[max(0,(2*lo[k-1]-hi[k])>>k) for k in range(1,len(hi))]
    high=[unit-lo[0]]+[min(unit,ceil_div(2*hi[k-1]-lo[k],1<<k)) for k in range(1,len(hi))]
    assert min(low)>=0 and all(a<=b for a,b in zip(low,high))
    width=ceil_div(2*(bits+1)+len(high).bit_length()+1,8)
    total_lo=total_hi=Q(0)
    for n in range(cut,m+late):
        if n==m:
            total_lo=Q(cap-1)-Q(sum((cap-i)*high[i] for i in range(cap)),unit)
            total_hi=Q(cap-1)-Q(sum((cap-i)*low[i] for i in range(cap)),unit)
            low,high=low[:late],high[:late]
        if n>=m:
            denom=unit*unit<<(n-m+1)
            total_lo+=Q(low[0]**2,denom)
            total_hi+=Q(high[0]**2,denom)
        if n+1<m+late:
            a=sq(low,width,engine)
            b=sq(high,width,engine)
            a[1]+=a[0]; b[1]+=b[0]
            low=[v>>bits for v in a[1:]]
            high=[min(unit,ceil_div(v,unit)) for v in b[1:]]
    assert 0<total_lo<=total_hi
    return total_lo,total_hi


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--M",type=int,default=1024)
    cli.add_argument("--cap",type=int,default=160)
    cli.add_argument("--late",type=int,default=7)
    cli.add_argument("--bits",type=int,default=160)
    cli.add_argument("--s0",type=Q,default=Q(8123,8))
    cli.add_argument("--step",type=Q,default=Q(1,128))
    cli.add_argument("--indices",type=int,nargs="*",default=[0])
    cli.add_argument("--out",type=Path)
    a=cli.parse_args()
    engine=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
    config={"M":a.M,"cap":a.cap,"late":a.late,"bits":a.bits,"s0":str(a.s0),"step":str(a.step)}
    output={"config":config,"rows":{}}
    if a.out and a.out.exists():
        output=json.loads(a.out.read_bytes());assert config==output["config"]
    for i in a.indices:
        if str(i) in output["rows"]:continue
        st=time.perf_counter()
        s=a.s0+i*a.step
        lo,hi=proxy(s,a.M,a.cap,a.late,a.bits,engine)
        result=api["h"]["show"]([lo,hi],32)
        print(i,result,float(hi-lo),round(time.perf_counter()-st,2),flush=True)
        output["rows"][str(i)]={"s":str(s),"proxy":result}
        if a.out:
            tmp=a.out.with_suffix(".stage")
            tmp.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8");tmp.replace(a.out)
    engine.close()

"""Bound the full squared-drift sum using the certified starting first moments."""
from fractions import Fraction as Q
import json
import runpy
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
kit=runpy.run_path(str(HERE/"tail-projection.py"))
I=kit["I"]
SCALE=10**28

def up(q):
    return Q(-(-q.numerator*SCALE//q.denominator),SCALE)

def supabs(x):
    return max(abs(x.l),abs(x.h))

def run(n,sharp=False):
    assert n>=32768
    row=json.loads((HERE/f"critical-moments-{n}.json").read_bytes())
    def iv(x):
        return I(*(Q(i,row["scale"]) for i in x))
    a=iv(row["a"])
    G,X,F3=map(iv,[row["f"][i] for i in (0,2,3)])
    J=F3+3*X
    H=X/(2*G)-1/a+1
    Qm=(a*a*J/(6*G)-1)/a+1-(2-a)*H
    h=up(supabs(H+Q(3,8))); q=up(supabs(Qm+Q(1,4)))
    init=(str(h),str(q))
    name="sharp" if sharp else "shape"
    proof=json.loads((HERE/f"tail-{name}-{n}.json").read_bytes())
    z=Q(proof["uniform_z"])
    assert z<=Q(".05") and a.h<1/Q(15000)
    total=Q(0)
    z0=z
    amin=Q(".496"); amax=Q(".505")
    force=(102*(Q(".65")+z0)**2+30*(Q(".65")+z0)+12)/(1-Q(".504")*Q(".0021"))**2
    if sharp:
        force=Q(proof["force"])
    for i in range(n,2*n):
        ah=up(1/(1/a.h+amin*(i-n)))
        al=1/(1/a.l+amax*(i-n))
        hh=min(h,up(2*z/3+Q(".625")*ah))
        qq=min(q,up(Q(2,3)*(1+ah)*z+Q("1.13")*ah))
        # abs(slope) and inverse denominator bounds from H in [-.42,-.33],
        # S in [-.29,-.21]; a<1/15000
        bc=up((qq+ah*Q(".20"))/(1-Q("2.2")*ah))
        total=up(total+ah**2*bc**2/4)
        q=up((1+ah/2)*qq+ah*hh+4*ah**2)
        h=up((1+ah)*hh+ah*z+2*ah**2)
        z=up((1-Q(".456")*al)*z+force*ah**2)
    first=total
    # For m=2n onwards, use dyadic projection. The first block can use the
    # z bound at its left endpoint, sharpened by the finite recurrence.
    m=2*n
    absolute=(force/amin**2).__ceil__() if sharp else 339
    dyadic=(absolute*Q(".536")*(1+1/Q(m))*(Q(".670")+1/Q(m))).__ceil__()
    assert m*z >= absolute/Q(".9")
    for _ in range(18):
        ah=1/(amin*m)
        qq=Q(2,3)*(1+ah)*z+Q("1.13")*ah
        bc=(qq+ah*Q(".20"))/(1-Q("2.2")*ah)
        total=up(total+(1/Q(2*m)+1/Q(m*m))/amin**2*bc**2/4)
        z=up(Q(".536")*z+Q(dyadic,m))
        m*=2
    ah=1/(amin*m)
    qq=Q(2,3)*(1+ah)*z+Q("1.13")*ah
    bc=(qq+ah*Q(".20"))/(1-Q("2.2")*ah)
    total=up(total+(1/Q(m)+1/Q(m*m))/amin**2*bc**2/4)
    result=dict(n=n,shape_certificate=f"tail-{name}-{n}.json",initial_h_q=init,
                first_block=str(first),whole_squared_drift=str(total))
    prefix="tail-sharp-squared" if sharp else "tail-squared"
    (HERE/f"{prefix}-{n}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result, float(total))

if __name__=="__main__":
    run(int(sys.argv[1]),"--sharp" in sys.argv[2:])

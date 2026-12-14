"""Tighter rational brackets starting from already certified coordinates."""
from fractions import Fraction as Q
from pathlib import Path
from decimal import Decimal, localcontext
from argparse import ArgumentParser
import json,runpy
HERE=Path(__file__).resolve().parent
h=runpy.run_path(str(HERE/"high.py"))

if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--gmp",action="store_true")
    a=cli.parse_args()
    old=json.loads(a.base.read_text(encoding='utf-8'))
    save={"profile_sha256":old["profile_sha256"],"rows":[]}
    engine=None
    if a.gmp:
        engine=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
        if not engine.gmp:cli.error("GMP unavailable")
    for row in old["rows"]:
        m,t=row["M"],Q(row["phase"])
        sl,su=map(Q,row["s_lo_hi"])
        low=sum(map(Q,row["scaled_F_at_s_low"]))/2
        high=sum(map(Q,row["scaled_F_at_s_high"]))/2
        with localcontext() as ctx:
            ctx.prec=64
            target=Q(Decimal(2)**(-Decimal(t.numerator)/Decimal(t.denominator)))
        x=sl+(su-sl)*(low-target)/(low-high)
        center=Q(round(x*2**65),2**65)
        sl,su=center-Q(1,2**48),center+Q(1,2**48)
        lo=h["bound"](sl,m,engine); hi=h["bound"](su,m,engine)
        assert lo[0]**t.denominator*2**t.numerator>1>hi[1]**t.denominator*2**t.numerator and hi[1]>0
        show=h["h"]["show"]
        new={"M":m,"phase":str(t),"s_lo_hi":[str(sl),str(su)],"r_minus_M":show((h["real_time"](sl)[0]-m,h["real_time"](su)[1]-m)),
             "scaled_F_at_s_low":show(lo,20),"scaled_F_at_s_high":show(hi,20)}
        save["rows"].append(new)
        a.out.write_text(json.dumps(save,indent=2)+"\n",encoding="utf8")
        print(m,t,new["r_minus_M"],flush=True)
    if engine:engine.close()


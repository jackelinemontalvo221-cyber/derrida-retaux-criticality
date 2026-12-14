"""Root-0 calibration from one inner radius s near 2**M F=1.

Let d*=s+c log(s)-M. H61 on d*±E gives theta(d*-E)<=-log2(L)
and theta(d*+E)>=-log2(U+B), where L,U bound the scaled trial energy.
H58 makes the inverse d(theta) increasing and globally 2 log(2)-Lipschitz.
Thus d(0)>=d*-E-2 max(0,-ln L), and d(0)<=d*+E+2 max(0,ln(U+B)).
The code weakens the two natural logarithms to rational one-sided bounds,
then intersects the enclosures from two energy evaluations at the same s.
"""
from pathlib import Path
from fractions import Fraction as Q
import json, runpy

HERE=Path(__file__).resolve().parent
H61=HERE.parent/"75-H61-check"
h=runpy.run_path(str(H61/"high.py"))
replay=runpy.run_path(str(H61/"replay.py"))
audit=runpy.run_path(str(H61/"check_inputs.py"))
eng=runpy.run_path(str(HERE.parent/"17-H6-check"/"certificate_binary.py"))["PackedSquare"](1,None)
assert eng.gmp
m=2048
rows=json.loads((H61/"high-2048-tight.json").read_bytes())["rows"]
root=next(r for r in rows if r["phase"]=="0")
s=sum(map(Q,root["s_lo_hi"]))/2
a,b=[v-m for v in h["real_time"](s)]
for bits in (m+56+80+32,m+62+96+32,140):
    unit=1<<bits
    for x in (Q(2),2/s):
        el,eu=audit["exp_bounds"](x,unit)
        l,u=h["elm"](x,"exp",unit)
        assert Q(l,unit)<=el<=eu<=Q(u,unit)
ll,lu=audit["log_bounds"](s)
el,eu=audit["exp_bounds"](Q(2),1<<140)
assert a<=s+(el-3)*ll/2-m<=s+(eu-3)*lu/2-m<=b
E=Q(128*10**10,8*m**8)*Q(45,44)**9+Q(45,44)**2/(10**29*m)
B=Q(80,2**(m//10))
result={"s":str(s),"M":m,"r_minus_M":h["h"]["show"]((a,b),30),"energies":{}}
outputs=[]
for name,fn in (("main",h["bound"]),("replay",replay["bounds"])):
    L,U=fn(s,m,eng)
    assert L>0 and U>=L and E<1
    # theta(d-E) <= -log2(L), theta(d+E) >= -log2(U+B);
    # d(theta) has Lipschitz constant 2 ln2.
    # [-ln L]+ <= [1/L-1]+ and [ln(U+B)]+ <= [U+B-1]+.
    outputs.append((a-E-2*max(0,1/L-1), b+E+2*max(0,U+B-1)))
    result["energies"][name]=h["h"]["show"]((L,U),30)
    assert max(map(Q,result["energies"]["main"]))>=L
    assert min(map(Q,result["energies"]["main"]))<=U
    result["d0"]=h["h"]["show"]((max(x[0] for x in outputs),min(x[1] for x in outputs)),23)
    (HERE/"samples-origin.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(name,result["d0"],flush=True)
eng.close()

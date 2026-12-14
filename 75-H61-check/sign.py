"""Validate bounds for the infinite-radius tail and combine the four energy endpoints."""
import argparse
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
PROFILE = HERE.parent / "76-H62-check" / "profile8.json"
LOW = PROFILE.with_name("verified-low.json")

def outward(pair, places=20):
    scale = 10**places
    result = []
    for i, value in enumerate(pair):
        n = (value*scale).__ceil__() if i else (value*scale).__floor__()
        a, b = divmod(abs(n),scale)
        result.append(("-" if n<0 else "") + f"{a}.{b:0{places}d}")
    return result

def prove_bounds():
    poly = [list(map(Q,row)) for row in json.loads(PROFILE.read_text())["coefficients"]]
    low = json.loads(LOW.read_text())
    assert len(poly) == 9 and poly[0] == [1] and max(map(len,poly)) <= 49
    assert max(Q(low["low_h_coeff_norms"][str(j)]) for j in range(3,10)) < Q(1,10**32)
    assert max(map(Q,low["exact_u1_minus_poly_C0_C1_C2_on_0_2"])) < Q(2,10**47)
    norm = [sum(abs(a)*3**k for k,a in enumerate(row)) for row in poly]
    B, disk, delta, qrad = Q(9,8), Q(1,10), Q(8,5), Q(4,25)
    assert B+disk+delta < 3 and B/(1-qrad)<3
    # |log(1+y)| <= |y|/(1-|y|), also bounding the contraction derivative.
    assert disk*(1+Q(9,4)*qrad/(1-qrad)) < qrad
    assert disk*Q(9,4)/(1-qrad)<1
    def pn(h):
        return sum(a*h**j for j,a in enumerate(norm))
    bern = [Q(1)]
    for m in range(1,97):
        bern.append(-sum(comb(m+1,j)*bern[j] for j in range(m))/(m+1))
    assert bern[1]==Q(-1,2) and bern[4]==Q(-1,30)
    em = 2*sum(abs(bern[m])*disk**m/(m*delta**(m-1)) for m in range(2,97,2))
    circle_convolution = pn(disk)**2*(B+disk+disk+em)
    ex = 1/(1-2*disk)
    ex_target = 1/(1-2*B*qrad/(1-qrad))
    circle = ex*pn(disk) + disk*(4+2*ex)*circle_convolution + ex_target*pn(disk/(1-qrad))/(1-qrad)**2
    assert circle < 64
    h = Q(1,1000)
    # Cauchy in z with inner radius 1. All arguments are inside |z|<=3.
    tiny = Q(2,10**47)
    p_err = pn(h)-1+h*tiny
    theta_h = sum(j*a*h**j for j,a in enumerate(norm))+h*tiny
    z_derivative = pn(h)-1+h*tiny
    assert (2*(1-p_err)-theta_h-B*z_derivative)/(1+Q(9,4)*h) > Q(3,2)
    # Sufficient for genuine ordinary tails to decrease along the lattice:
    # log 2 > 1/2, and |d_k log T| <= h*(2+||P_z||/inf P).
    assert h*(2+z_derivative/(1-p_err))<Q(1,2)
    assert 4*h*h*(1+p_err)<1
    # exp(2B) < 16, since log 2 > 2/3 (e.g. positive atanh series).
    assert 2*B < 4*Q(2,3)
    assert 4*16*(1+p_err)<80
    return circle

def combine(energy_file):
    data=json.loads(energy_file.read_text())
    assert hashlib.sha256(PROFILE.read_bytes()).hexdigest()==data["profile_sha256"]
    rows=data["rows"]
    targets = {r["phase"]:r for r in rows}
    assert set(targets)=={"0","1/2"}
    m=targets["0"]["M"]
    assert m>=1024 and targets["1/2"]["M"]==m
    # For u>=m, s>=44u/45. The decreasing summands are integrated from m to infinity.
    E=Q(128*10**10,8*m**8)*Q(45,44)**9+Q(1,10**29*m)*Q(45,44)**2
    loss=Q(80,2**(m//10))
    assert E<Q(2,10**13) and loss<Q(1,10**27)
    d={}
    for label,row in targets.items():
        theta=Q(label)
        slo,shi=map(Q,row["s_lo_hi"]); assert 1000<slo<shi
        a,b=map(Q,row["r_minus_M"]); assert 5<a<b<8
        lf=Q(row["scaled_F_at_s_low"][0])
        uf=Q(row["scaled_F_at_s_high"][1])+loss
        assert lf>0 and uf>0
        assert lf**theta.denominator*2**theta.numerator>1
        assert uf**theta.denominator*2**theta.numerator<1
        d[label]=[a-E,b+E]
    bounds=(Q(1,2)+d["0"][0]-d["1/2"][1],Q(1,2)+d["0"][1]-d["1/2"][0])
    assert bounds[0]>0
    return {"M":m,"source":energy_file.name,"radius_budget":outward([0,E],24),
            "scaled_stop_loss_budget":outward([0,loss],36),"Gamma_half":outward(bounds,22)}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("energy",type=Path,nargs="+")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result={"complex_circle_upper":outward([0,prove_bounds()],6),
            "intervals":[combine(p) for p in args.energy]}
    print(json.dumps(result,indent=2))
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


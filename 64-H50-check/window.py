"""Universal sharp 9-step binary bound after the first upcrossing of 1/2."""
import runpy
from fractions import Fraction as Q
from pathlib import Path

helper = runpy.run_path(str(Path(__file__).with_name("verify.py")))
height, bits = 24, 136
scale = 1 << bits
helper["selfcheck"](None)


def law(q, s):
    return {0: 1-q, 1: q-s, 2: s}


def interval_pair(pair):
    return helper["display"](tuple(Q(v, scale) for v in pair))


for j in range(5, 10):
    left, right = Q(j,20), Q(j+1,20)
    s = (Q(1,2)-right*right)/(2*(1-right))
    q = max(left, s)
    rows = list(helper["path"](0, height, bits, source=law(q,s)))
    for r in (10, 11):
        assert 4*rows[r]["q"][0] > 3*scale
    mu, variance = rows[12]["EX"][0], rows[12]["Var"][1]
    assert mu > scale and (mu-scale)**2 > 3*scale*variance
    assert 201*(rows[24]["EX"][0]-scale) > (1 << 24)*scale
    print(f"q={q}, s={s}: q10={interval_pair(rows[10]['q'])}, "
          f"q11={interval_pair(rows[11]['q'])}, EX12={interval_pair(rows[12]['EX'])}, "
          f"Var12={interval_pair(rows[12]['Var'])}; F>1/201")

witness = list(helper["path"](0, 10, bits, source=law(Q(293,1000),Q(293,1000))))
assert 2*witness[0]["q"][1] < scale and 2*witness[1]["q"][0] > scale
assert all(4*row["q"][1] < 3*scale for row in witness[1:10])
assert 4*witness[10]["q"][0] > 3*scale
print(f"sharpness: q1={interval_pair(witness[1]['q'])}, "
      f"q9={interval_pair(witness[9]['q'])}, q10={interval_pair(witness[10]['q'])}")

"""Rigorous universal exit integral, using python-flint 0.9.0 (Acb)."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "exit-runtime"))
from flint import acb, arb, ctx


def enclose(bits=320, cutoff_power=48):
    ctx.prec = bits
    h = arb(2) ** -cutoff_power
    pi = arb.pi()
    beta = arb(2).exp() - 3
    endpoint = pi - h
    tiny = h / 512
    imag = acb(0, 1)
    absolute_bits = 90 if cutoff_power > 60 else 50
    relative_bits = 3*cutoff_power + absolute_bits - 2

    def source(s, section):
        start = acb(h) if section == "early" else s
        q = s.cot()
        rate = -2*q
        factor_start = (rate*(start-s)).exp() if section == "early" else acb(1)
        factor_end = (rate*(endpoint-s)).exp()
        if section == "middle":
            length = endpoint-start
            integral = length/2*(rate*(length/2)).exp()*(imag*rate*length/2).sinc()
        else:
            integral = (factor_end-factor_start)/(2*rate)
        for sign in (-1, 1):
            phase = 2*sign*imag
            d = rate + phase
            def primitive(t, factor):
                value = -1/d + sign/imag*((pi-t)/d+1/d**2)
                return factor*(phase*t).exp()*value/4
            integral += primitive(endpoint, factor_end) - primitive(start, factor_start)
        return -4*integral/s.sin()**6

    integ = acb(0)
    def segment(left, right, section):
        nonlocal integ
        val = acb.integral(lambda s, _: source(s, section), left, right,
                           abs_tol=arb(2)**(-absolute_bits), rel_tol=arb(2)**(-relative_bits),
                           deg_limit=150, eval_limit=25000, depth_limit=40)
        if not val.is_finite():
            raise ArithmeticError((str(left),str(right),section))
        integ += val

    for j in range(9):
        segment(tiny*2**j, tiny*2**(j+1), "early")
    for j in range(cutoff_power):
        segment(h*2**j,h*2**(j+1),"outer")
    segment(1, pi/2-arb(1)/8, "outer")
    segment(pi/2-arb(1)/8, pi/2+arb(1)/8, "middle")
    segment(pi/2+arb(1)/8, pi-1, "outer")
    for j in reversed(range(cutoff_power)):
        segment(pi-h*2**(j+1),pi-h*2**j,"outer")
    cot = h.cot()
    # W(P,Y)=3 log(h) - 3 cot(h) Y(h)/h.
    wronskian = 3*h.log()-3*cot*(1+(pi-h)*cot)/h
    main = (integ.real+4*pi*cot**3-wronskian-beta*h.log()+beta/3)
    left_tail = (50000 if cutoff_power > 60 else 10**7) * h
    right_tail = 10**7 * h**2
    omitted_source = arb(2)**-110
    answer = main + arb(0,left_tail+right_tail+omitted_source)
    result = {"precision_bits":bits,"cutoff_power":cutoff_power,"integral":str(integ),
            "before_endpoint_tails":str(main),"entrance_bound":str(left_tail),
            "exit_bound":str(right_tail),"small_source_bound":str(omitted_source),
            "K":str(answer)}
    brackets = {
        60: ["-7.503648542700","-7.503648542680"],
        80: ["-7.503648542689370492223","-7.503648542689370492139"],
    }
    if cutoff_power in brackets:
        bracket = brackets[cutoff_power]
        assert arb(bracket[0]) < answer and answer < arb(bracket[1])
        result["decimal_enclosure"] = bracket
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=320)
    parser.add_argument("--power", type=int, default=48,choices=range(40,81))
    opts=parser.parse_args()
    result=enclose(opts.bits,opts.power)
    (HERE/f"exit-{opts.power}.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["K"])

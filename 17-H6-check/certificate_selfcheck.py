"""Independent exact-probability check, including every lattice site, for small n."""
from fractions import Fraction as F

from certificate_binary import verify


def step(p):
    square = [F(0)] * (2 * len(p) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(p):
            square[i + j] += x * y
    return [square[0] + square[1]] + square[2:]


def exact(p, cutoff):
    b = [0] + [2**k * x for k, x in enumerate(p[1:], 1)]
    bsum = sum(b)
    a = bsum / sum(k*x for k, x in enumerate(b))
    # The transformed geometric terms cancel in the right-tail representation,
    # hence the exact transformed vector vanishes beyond the finite support.
    tail1 = tail0 = F(0)
    prefix = tail = F(0)
    for k in range(len(b)-1, 0, -1):
        tail0 += b[k]/bsum
        tail1 += tail0
        value = b[k]/bsum - 2*a*tail0 + a*a*tail1
        weighted = abs(value)*(1+a*k/2)**4/a
        if k <= cutoff:
            prefix = max(prefix, weighted)
        else:
            tail = max(tail, weighted)
    return a, prefix, tail


if __name__ == "__main__":
    p = [F(4, 5), F(0), F(1, 5)]
    for n in range(1, 8):
        p = step(p)
        # A short prefix forces the verifier to account for a genuine tail
        # in the last exact cases. The longer prefix tests the head bound.
        for cutoff in (max(20, 4*n), 192):
            a, prefix, tail = exact(p, cutoff)
            result = verify(n, cutoff, 3, "python", 2)
            assert a <= F(result["a_upper"])
            assert prefix <= F(result["prefix_norm_upper"])
            assert tail <= F(result["tail_norm_upper"])
            assert max(prefix, tail) <= F(result["norm_upper"])
            if cutoff == 192:
                assert F(result["prefix_norm_upper"]) < prefix + F(1, 10**10)
    print("14 exact-distribution comparisons passed, generations 1 through 7.")

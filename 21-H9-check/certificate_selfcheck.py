"""Direct finite distributions with common integer denominators, no tilting in the recursion."""
from fractions import Fraction as F

from certificate_ternary import verify


def convolution(x, y):
    result = [0]*(len(x)+len(y)-1)
    for i, xi in enumerate(x):
        for j, yj in enumerate(y):
            result[i+j] += xi*yj
    return result


def next_numerators(p):
    cube = convolution(convolution(p, p), p)
    return [cube[0]+cube[1]] + cube[2:]


def exact(p, cutoff):
    b = [0]+[3**k*p[k] for k in range(1, len(p))]
    total = sum(b)
    first = sum(k*bk for k, bk in enumerate(b))
    assert 2*first == total+p[0]
    a = F(total, first)
    tail = head = F(0)
    tail_mass = tail_moment = 0
    for k in range(len(b)-1, 0, -1):
        tail_mass += b[k]
        tail_moment += tail_mass
        val = abs(b[k] - 2*a*tail_mass + a*a*tail_moment) * (1+a*k/2)**4/(a*total)
        if k <= cutoff:
            head = max(head, val)
        else:
            tail = max(tail, val)
    return a, head, tail


if __name__ == "__main__":
    p = [27, 0, 1]
    for n in range(1, 7):
        p = next_numerators(p)
        assert sum(p) == 28**(3**n)
        for cutoff in (30+3*n, max(60, len(p))):
            a, head, tail = exact(p, cutoff)
            result = verify(n, cutoff, 5, "python")
            assert a <= F(result["a_upper"]) <= a + F(1, 10**11)
            assert head <= F(result["prefix_norm_upper"]) <= head + F(1, 10**11)
            assert tail <= F(result["tail_norm_upper"])
            assert max(head, tail) <= F(result["norm_upper"])
            accelerated = verify(n, cutoff, 5, None)
            assert all(accelerated[key] == value for key, value in result.items()
                       if key != "backend")
    print("12 exact-distribution comparisons passed for generations 1 through 6.")

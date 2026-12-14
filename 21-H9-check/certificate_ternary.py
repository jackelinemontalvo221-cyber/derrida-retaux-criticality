"""Integer interval certificate for the standard critical deterministic ternary DR law."""
import argparse
import ctypes
import json
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "17-H6-check"))
from certificate_binary import PackedSquare, decimal_ceil, number, power_upper, up, words


class PackedCube(PackedSquare):
    """Reuse the H6 GMP import/export backend, with radix for a full exact cube."""

    def __init__(self, lanes, library):
        super().__init__(lanes, library)
        self.stride = 3 * lanes + 1
        if self.gmp:
            self.cube = getattr(self.gmp, "__gmpz_pow_ui")
            self.cube.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            self.cube.restype = None

    def step(self, low, r, cap):
        lanes = self.lanes
        length = len(low)
        packed = np.zeros((length, self.stride), dtype="<u4")
        packed[:, :lanes] = low
        packed[0, :lanes+1] = words(r, lanes+1)
        if self.gmp:
            self.load(self.z, packed.nbytes, -1, 1, 0, 0, packed.ctypes.data)
            self.cube(self.z, self.z, 3)
            output = np.zeros((3*length, self.stride), dtype="<u4")
            count = ctypes.c_size_t()
            self.dump(output.ctypes.data, ctypes.byref(count), -1, 1, 0, 0, self.z)
            if count.value > output.nbytes:
                raise ArithmeticError("packed cube overflow")
        else:
            value = int.from_bytes(packed.tobytes(), "little")
            data = (value**3).to_bytes(3*packed.nbytes, "little")
            output = np.frombuffer(data, dtype="<u4").reshape(-1, self.stride)

        # For a cube coefficient c, the new lower mass in units of 1/S
        # is floor(c/(3*S^2)). Drop 2*lanes words and divide by 3.
        last = min(cap, 3*(length-1)-1)
        rows = output[2:last+2]
        result = np.zeros((last+1, lanes), dtype="<u4")
        rem = rows[:, 3*lanes].astype(np.uint64)
        if np.any(rem >= 3):
            raise ArithmeticError("positive coefficient exceeds storage range")
        for col in reversed(range(lanes)):
            limb = (rem << 32) + rows[:, 2*lanes+col]
            result[1:, col] = limb // 3
            rem = limb % 3
        return result, last


def assess(low, eta, aL, aH, BL, BH, fr_upper, r_lower, S, U, V, cutoff):
    """Bound K/a by its left primitive on the prefix and its right tail beyond."""
    maximum = prefix = integ = where = 0
    denom = S*(2*S)**4
    for k in range(1, cutoff+1):
        value = number(low[k]) if k < len(low) else 0
        lo = (S*S*value//(BH*aH) + 2*S*prefix//BH + aL*integ//BH
              - S - (k-1)*aH)
        hi = (up(S*S*(value+eta), BL*aL) + up(2*S*(prefix+eta), BL)
              + up(aH*(integ+max(k-2, 0)*eta), BL) - S - (k-1)*aL)
        at = max(abs(lo), abs(hi)) * (2*S+k*aH)**4
        if at > maximum:
            maximum, where = at, k
        integ += prefix
        prefix += value
    k = cutoff+1
    if V*(2*S+(k+1)*aH)**4 > U*(2*S+k*aH)**4:
        raise ArithmeticError("tail envelope not decreasing at cutoff")
    decay = Fraction(power_upper(up(V*S, U), k, S), S)
    factor = 1 + 2*Fraction(aH, S) + Fraction(aH, S)**2 * Fraction(U, U-V)
    tail = (Fraction(fr_upper-r_lower, BL)*Fraction(S, aL)*decay*factor
            * (1+Fraction(aH*k, 2*S))**4)
    head = Fraction(maximum, denom)
    return head, tail, where


def verify(N=1000, cutoff=22000, lanes=4, library=None):
    if not 1 <= N < cutoff or cutoff+N >= 2**31 or lanes < 2:
        raise ValueError("invalid dimensions")
    S = 2**(32*lanes)
    V, U = 2*N, 2*N+3
    low = np.zeros((3, lanes), dtype="<u4")
    low[2] = words(9*S//28, lanes)
    eta = 1
    f_lo, f_hi = 36*S//28, up(36*S, 28)
    fr_hi = up((27*V*V+9*U*U)*S, 28*V*V)
    scaler = PackedCube(lanes, library)
    try:
        for i in range(N+1):
            head = min(32*lanes+4, cutoff+N-i)
            weighted = 0
            for k in range(1, head+1):
                weighted *= 3
                if k < len(low):
                    weighted += number(low[k])
            divisor = 3**head
            r_hi = S - weighted//divisor
            r_lo = max(0, S - up(weighted+S, divisor) - up(eta, 3))
            if i == N:
                break
            total = number(low.sum(axis=0, dtype=np.uint64))
            if total > S or r_hi > S:
                raise ArithmeticError("criticality mass bound exceeded")
            low, count = scaler.step(low, r_lo, cutoff+N-i-1)
            # Remove r^3 before bounding the positive coefficient error.
            positive_gap = ((r_hi+total+eta)**3-r_hi**3
                            - (r_lo+total)**3+r_lo**3)
            eta = up(positive_gap, 3*S*S) + count
            f_lo = (f_lo**3 + 2*r_lo**3)//(3*S*S)
            f_hi = up(f_hi**3 + 2*r_hi**3, 3*S*S)
            fr_hi = up(V*fr_hi**3+(3*U-V)*r_hi**3, 3*U*S*S)
            if eta >= S//10 or fr_hi.bit_length() > S.bit_length()+256:
                raise ArithmeticError("enclosure too wide")
    finally:
        scaler.close()
    BL, BH = f_lo-r_hi, f_hi-r_lo
    aL, aH = 2*S*(f_lo-r_hi)//f_lo, up(2*S*(f_hi-r_lo), f_hi)
    if min(BL, aL) <= 0:
        raise ArithmeticError("positive lower mass/scale unresolved")
    prefix, tail, where = assess(low, eta, aL, aH, BL, BH, fr_hi, r_lo, S, U, V, cutoff)
    bound = max(prefix, tail)
    return dict(branches=3, generation=N, cutoff=cutoff, precision_bits=32*lanes,
                weight="(1+a*k/2)^4", backend="gmp" if scaler.gmp else "python",
                a_upper=decimal_ceil(Fraction(aH, S)), norm_upper=decimal_ceil(bound),
                prefix_norm_upper=decimal_ceil(prefix), tail_norm_upper=decimal_ceil(tail),
                prefix_max_bound_at=where, prefix_l1_error_upper=decimal_ceil(Fraction(eta, S), 27),
                a_ok_1_450=(450*aH <= S), norm_ok_1_320=(320*bound <= 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=int, default=1000)
    parser.add_argument("--cutoff", type=int, default=22000)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--gmp-library", help="GMP shared library, or 'python' for built-in multiplication")
    parser.add_argument("--output", type=Path, help="also save the printed JSON certificate")
    args = parser.parse_args()
    result = verify(args.generation, args.cutoff, args.lanes, args.gmp_library)
    record = json.dumps(result, indent=2)
    print(record)
    if args.output:
        args.output.write_text(record+"\n", encoding="utf-8")

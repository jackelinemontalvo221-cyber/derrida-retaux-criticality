"""Integer enclosure of a finite binary DR trajectory and its full H5 entrance norm.

Run with Python 3 and NumPy. GMP is optional and only accelerates exact
integer multiplication. Example: python certificate_binary.py --generation 1000
"""
import argparse
import ctypes
import ctypes.util
import json
import sys
from fractions import Fraction

import numpy as np


def up(n, d):
    return -(-n // d)


class PackedSquare:
    """A polynomial square by Kronecker substitution; little-endian base 2^(32*stride)."""

    def __init__(self, lanes, library):
        if sys.byteorder != "little":
            raise RuntimeError("little-endian host required")
        self.lanes = lanes
        self.stride = 2 * lanes + 1
        if library == "python":
            self.gmp = None
            return
        guesses = [library, ctypes.util.find_library("gmp"),
                   "D:/Program Files/Git/ucrt64/bin/libgmp-10.dll"]
        self.gmp = None
        for guess in guesses:
            if guess:
                try:
                    self.gmp = ctypes.CDLL(guess)
                    break
                except OSError:
                    pass
        if self.gmp:
            # mpz_t = (int allocation, int size, pointer to limbs).
            self.z = ctypes.create_string_buffer(2 * ctypes.sizeof(ctypes.c_int)
                                                 + ctypes.sizeof(ctypes.c_void_p))
            self.init = getattr(self.gmp, "__gmpz_init")
            self.load = getattr(self.gmp, "__gmpz_import")
            self.sqr = getattr(self.gmp, "__gmpz_mul")
            self.dump = getattr(self.gmp, "__gmpz_export")
            self.clear = getattr(self.gmp, "__gmpz_clear")
            ptr, size, num = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
            self.init.argtypes = self.clear.argtypes = [ptr]
            self.load.argtypes = [ptr, size, num, size, num, size, ptr]
            self.dump.argtypes = [ptr, ptr, num, size, num, size, ptr]
            self.sqr.argtypes = [ptr, ptr, ptr]
            self.dump.restype = ptr
            self.init(self.z)

    def step(self, low, r, cap):
        length = len(low)
        packed = np.zeros((length, self.stride), dtype="<u4")
        packed[:, :self.lanes] = low
        packed[0, :self.lanes] = words(r, self.lanes)
        if self.gmp:
            self.load(self.z, packed.nbytes, -1, 1, 0, 0, packed.ctypes.data)
            self.sqr(self.z, self.z, self.z)
            output = np.zeros((2 * length, self.stride), dtype="<u4")
            count = ctypes.c_size_t()
            self.dump(output.ctypes.data, ctypes.byref(count), -1, 1, 0, 0, self.z)
            if count.value > output.nbytes:
                raise ArithmeticError("packed square overflow")
        else:
            value = int.from_bytes(packed.tobytes(), "little")
            raw = (value * value).to_bytes(2 * packed.nbytes, "little")
            output = np.frombuffer(raw, dtype="<u4").reshape(-1, self.stride)
        last = min(cap, 2 * (length - 1) - 1)
        # S=2^(32*lanes-1); shifting lanes removes the factor 2*S.
        if np.any(output[2:last + 2, 2 * self.lanes]):
            raise ArithmeticError("coefficient outside storage range")
        result = np.zeros((last + 1, self.lanes), dtype="<u4")
        result[1:] = output[2:last + 2, self.lanes:2 * self.lanes]
        return result, last

    def close(self):
        if self.gmp:
            self.clear(self.z)


def words(value, lanes):
    return [(value >> (32 * j)) & (2**32 - 1) for j in range(lanes)]


def number(row):
    return sum(int(x) << (32 * j) for j, x in enumerate(row))


def power_upper(x, k, S):
    out = S
    while k:
        if k & 1:
            out = up(out * x, S)
        x = up(x * x, S)
        k >>= 1
    return out


def decimal_ceil(frac, digits=12):
    unit = 10**digits
    n = up(frac.numerator * unit, frac.denominator)
    return f"{n//unit}.{n%unit:0{digits}d}"


def verify(N, cutoff, lanes, library, weight_den):
    S = 1 << (32 * lanes - 1)
    scaler = PackedSquare(lanes, library)
    try:
        # R=1+3/(2N) for the exponential tail bound.
        V, U = 2 * N, 2 * N + 3
        low = np.zeros((3, lanes), dtype="<u4")
        low[2] = words(4 * S // 5, lanes)
        eta = 1
        f_lo, f_hi = 8 * S // 5, up(8 * S, 5)  # F_0(1)=E[2^X].
        fr_hi = up(4 * (V * V + U * U) * S, 5 * V * V)
        for t in range(N + 1):
            # r bounds use q=sum 2^(-k)b_k and the exact bound sum b_k<=3.
            head = min(32 * lanes + 4, cutoff + N - t)
            weighted = sum(number(low[k]) << (head - k)
                           for k in range(1, min(head + 1, len(low))))
            r_hi = S - (weighted >> head)
            r_lo = max(0, S - up(weighted + 3 * S, 1 << head) - up(eta, 2))
            if t == N:
                break
            # Exact sum of integer coefficients. Each uint64 column sum fits
            # because the allocated degree is bounded by 2^31.
            low_total = number(low.sum(axis=0, dtype=np.uint64))
            if low_total > 3 * S or r_hi > S:
                raise ArithmeticError("mass bound violated")
            next_low, round_count = scaler.step(low, r_lo, cutoff + N - t - 1)
            # Sum of positive coefficient errors on the retained prefix.
            eta = (up(2 * (r_hi + low_total) * eta + eta * eta
                      + 2 * (r_hi - r_lo) * low_total, 2 * S) + round_count)
            f_lo = (f_lo**2 + r_lo**2) // (2 * S)
            f_hi = up(f_hi**2 + r_hi**2, 2 * S)
            fr_hi = up(V * fr_hi**2 + (2 * U - V) * r_hi**2, 2 * U * S)
            if eta >= S // 10 or fr_hi.bit_length() > S.bit_length() + 256:
                raise ArithmeticError("enclosure too wide; increase precision or reduce R")
            low = next_low
    finally:
        scaler.close()
    BL, BH = f_lo - r_hi, f_hi - r_lo
    aL, aH = S * (f_lo - r_hi) // f_lo, up(S * (f_hi - r_lo), f_hi)
    if min(BL, aL) <= 0:
        raise ArithmeticError("positive lower mass/scale not resolved")
    # Exact left-primitive formula for K/a. Prefix sums and integrated
    # prefix sums have integer errors bounded by eta and (k-2)_+ eta.
    maximum = prefix = integ = where = 0
    denom = S * (weight_den * S)**4
    for k in range(1, cutoff + 1):
        value = number(low[k]) if k < len(low) else 0
        lo = (S*S*value//(BH*aH) + 2*S*prefix//BH + aL*integ//BH
              - S - (k-1)*aH)
        hi = (up(S*S*(value+eta), BL*aL) + up(2*S*(prefix+eta), BL)
              + up(aH*(integ+max(k-2,0)*eta), BL) - S - (k-1)*aL)
        at = max(abs(lo), abs(hi)) * (weight_den*S + k*aH)**4
        if at > maximum:
            maximum, where = at, k
        integ += prefix
        prefix += value
    k = cutoff + 1
    if V * (weight_den*S+(k+1)*aH)**4 > U * (weight_den*S+k*aH)**4:
        raise ArithmeticError("tail envelope is not decreasing at cutoff")
    geom_decay = Fraction(power_upper(up(V*S, U), k, S), S)
    # Right-tail identity for K uses only p (the geometric terms cancel).
    # (j-k+1) R^{-(j-k)} <= sum_{d>=0}R^{-d}=U/(U-V).
    factor = 1 + 2*Fraction(aH, S) + Fraction(aH, S)**2 * Fraction(U, U-V)
    tail = (Fraction(fr_hi-r_lo, BL) * Fraction(S, aL) * geom_decay
            * factor * (1+Fraction(aH*k, weight_den*S))**4)
    bound = max(Fraction(maximum, denom), tail)
    return dict(generation=N, cutoff=cutoff, precision_bits=32*lanes-1,
                weight="(1+a*k/%d)^4" % weight_den, backend="gmp" if scaler.gmp else "python",
                a_upper=decimal_ceil(Fraction(aH,S)), norm_upper=decimal_ceil(bound),
                prefix_norm_upper=decimal_ceil(Fraction(maximum,denom)),
                tail_norm_upper=decimal_ceil(tail), prefix_max_bound_at=where,
                prefix_l1_error_upper=decimal_ceil(Fraction(eta,S),27),
                a_ok_1_450=(450*aH<=S), norm_ok_1_320=(320*bound<=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=int, default=1000)
    parser.add_argument("--cutoff", type=int)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--gmp-library", help="GMP shared library, or 'python' for built-in multiplication")
    parser.add_argument("--weight-den", type=int, default=2)
    args = parser.parse_args()
    cutoff = args.cutoff or 32 * args.generation
    if not 1 <= args.generation < cutoff or cutoff + args.generation >= 2**31 or args.lanes < 2 or args.weight_den < 1:
        parser.error("invalid dimensions")
    print(json.dumps(verify(args.generation, cutoff, args.lanes, args.gmp_library, args.weight_den), indent=2))

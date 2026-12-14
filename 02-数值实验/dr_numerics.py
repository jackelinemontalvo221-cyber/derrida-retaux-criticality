"""
Derrida–Retaux 递推 X_{n+1} = (X^(1)+...+X^(m) - 1)^+ 的精确数值迭代（带截断）。

存储方式（倾斜变量）：r0 = P(X_n = 0)，b[i] = m^(i+1) P(X_n = i+1)，i = 0..K-1。
临界时 b(k) 约为 (常数/n^2) e^{-2k/n}，不会下溢。
递推（对 k >= 1）：m^k P(X_{n+1}=k) = (1/m) sum_{j=1}^m C(m,j) r0^{m-j} (b^{*j})(k+1)，
P(X_{n+1}=0) = r0^m + r0^{m-1} b(1)。但这条公式作为迭代是数值不稳定的：
在 r0≈1 附近对 r0 的导数约为 m，舍入误差每步放大约 m 倍（实测 n≈45 时 r0 超过 1）。
所以实际用归一化 r0_{n+1} = 1 - sum_{k>=1} m^{-k} b_{n+1}(k)，它对 r0 的误差有 O(q) 的压缩。
含 r0 的项精确处理，只有 b 与 b 之间的卷积用 FFT（scipy.fft）。
截断：只保留取值 1..K；超出 K 的倾斜质量记为 lost（每步记录）。K 随 n 增长：K >= cK*(n+10)。
"""
import argparse, math, time, json
import numpy as np
import scipy.fft as sfft

def init_case(case, alpha=None, amp=0.0, omega=1.0, K0=None, mm=2, aa=2):
    """返回 (m, r0, b, info)。"""
    if case == 'dd2':      # m=2, X0 = 4/5 δ0 + 1/5 δ2（临界，p_c = 1/5）
        m = 2; r0 = 0.8; b = np.zeros(2); b[1] = 4 * 0.2
        info = dict(desc='m=2, X0=(4/5)δ0+(1/5)δ2')
    elif case == 'tp3':    # m=3, X0 = 27/28 δ0 + 1/28 δ2（临界）
        m = 3; r0 = 27/28; b = np.zeros(2); b[1] = 9 / 28
        info = dict(desc='m=3, X0=(27/28)δ0+(1/28)δ2')
    elif case == 'ht':     # m=2 重尾：P(X0=k) ∝ 2^{-k} k^{-alpha} (1 + amp sin(omega log k))，k=1..K0，再调到临界
        m = 2
        k = np.arange(1, K0 + 1, dtype=np.float64)
        shape = k**(-alpha) * (1.0 + amp * np.sin(omega * np.log(k)))   # = 2^k w(k)
        Z = np.sum(np.exp(-k[:1100] * math.log(2.0)) * shape[:1100])   # sum_k w(k)，k>1100 的项下溢可忽略
        S1 = np.sum((k - 1.0) * shape)
        lam = 1.0 / (1.0 + S1 / Z)
        r0 = 1.0 - lam
        b = (lam / Z) * shape
        info = dict(desc=f'm=2, heavy tail alpha={alpha}, amp={amp}, omega={omega}, K0={K0}', lam=lam)
    elif case == 'tp':     # 一般 m 的临界两点分布：P(X0=a) = p = 1/(1 + m^a((m-1)a-1))，其余在 0
        m = int(mm); a = int(aa)
        p = 1.0 / (1.0 + m**a * ((m - 1) * a - 1))
        r0 = 1.0 - p; b = np.zeros(a); b[a - 1] = m**a * p
        info = dict(desc=f'm={m}, two-point X0 in {{0,{a}}}, p={p:.6g}')
    elif case == 'geo2':   # m=2 几何型：倾斜权重 b(k) ∝ (2/3)^k（即 P(X0=k) ∝ 3^{-k}），k=1..300，调到临界
        m = 2
        k = np.arange(1, 301, dtype=np.float64)
        sh = (2.0 / 3.0)**k
        Z = np.sum(np.exp(-k * math.log(2.0)) * sh); S1 = np.sum((k - 1.0) * sh)
        lam = 1.0 / (1.0 + S1 / Z); r0 = 1.0 - lam; b = (lam / Z) * sh
        info = dict(desc='m=2, geometric-type X0: P(X0=k) ∝ 3^{-k} (k>=1), critical', lam=lam)
    else:
        raise ValueError(case)
    return m, float(r0), np.asarray(b, dtype=np.float64), info

def step(m, r0, b, split=0):
    K = b.size
    if m == 2 and split:
        k1 = min(split, K)
        sv = b[:k1]; tv_ = b.copy(); tv_[:k1] = 0.0
        N = sfft.next_fast_len(2 * K)
        T = sfft.rfft(tv_, N)
        c2 = sfft.irfft(T * T, N)[:2*K-1]
        st = np.convolve(sv, tv_)            # 长度 k1+K-1
        c2[:st.size] += 2.0 * st
        ss = np.convolve(sv, sv)
        c2[:ss.size] += ss
        nb = np.empty(K)
        nb[:K-1] = r0 * b[1:] + 0.5 * c2[:K-1]
        nb[K-1] = 0.5 * c2[K-1]
        lost = 0.5 * float(np.sum(c2[K:2*K-1]))
        r0_formula = r0 * r0 + r0 * b[0]
    elif m == 2:
        N = sfft.next_fast_len(2 * K)
        B = sfft.rfft(b, N)
        c2 = sfft.irfft(B * B, N)                 # 下标 t <-> 取值 t+2
        nb = np.empty(K)
        nb[:K-1] = r0 * b[1:] + 0.5 * c2[:K-1]
        nb[K-1] = 0.5 * c2[K-1]
        lost = 0.5 * float(np.sum(c2[K:2*K-1]))
        r0_formula = r0 * r0 + r0 * b[0]
    elif m == 3:
        N = sfft.next_fast_len(3 * K)
        B = sfft.rfft(b, N)
        B2 = B * B
        c2 = sfft.irfft(B2, N)                    # 下标 t <-> 取值 t+2
        c3 = sfft.irfft(B2 * B, N)                # 下标 t <-> 取值 t+3
        nb = r0 * c2[:K].copy()
        nb[:K-1] += r0 * r0 * b[1:]
        nb[1:] += c3[:K-1] / 3.0
        lost = r0 * float(np.sum(c2[K:2*K-1])) + float(np.sum(c3[K-1:3*K-2])) / 3.0
        r0_formula = r0**3 + r0 * r0 * b[0]
    else:                                       # 一般 m（>=4）：FFT 求 b 的 j 次卷积幂，j=2..m
        N = sfft.next_fast_len(m * K)
        B = sfft.rfft(b, N)
        nb = np.zeros(K)
        nb[:K-1] += r0**(m - 1) * b[1:]          # j=1：只有一个非零子代，取值减 1
        lost = 0.0
        Bj = B.copy()
        for j in range(2, m + 1):
            Bj = Bj * B
            cj = sfft.irfft(Bj, N)               # 下标 t <-> 取值 t+j
            coef = math.comb(m, j) / m * r0**(m - j)
            off = j - 2                           # 新取值 i+1 <- 和 i+2 <- 下标 i+2-j
            nb[off:] += coef * cj[:K - off]
            lost += coef * float(np.sum(cj[K - off: j * K - (j - 1)]))
        r0_formula = r0**m + r0**(m - 1) * b[0]
    L = min(K, 1100 if m == 2 else 700)
    w = np.exp(-np.arange(1, L + 1, dtype=np.float64) * math.log(m))
    r0n = 1.0 - float(np.sum(w * nb[:L]))
    return r0n, nb, lost, r0_formula - r0n

def diagnostics(m, r0, b, kk, wpow):
    """kk = 取值 1..K；wpow = m^{-k}（前 L 项）。"""
    L = wpow.size
    Sb = float(np.sum(b))
    pk = wpow * b[:L]                       # P(X=k)，k=1..L
    q = float(np.sum(pk))
    EX = float(np.dot(kk[:L], pk))
    mu1 = float(np.dot(kk, b)); mu2 = float(np.dot(kk * kk, b)); mu3 = float(np.dot(kk * kk * kk, b))
    G = r0 + Sb
    eps = Sb - q
    c1 = 1.0 / (m - 1)
    delta = (m - 1) * mu1 - G               # 临界条件：应为 0
    nu2 = mu2 - 2 * c1 * mu1 + c1 * c1 * G
    nu3 = mu3 - 3 * c1 * mu2 + 3 * c1 * c1 * mu1 - c1**3 * G
    W = nu3 + (m + 1) * c1 * nu2            # 精确不变量：W_n = W_0 P_n（[03] 式 (18)(19)）
    geo = (m - 1) * wpow                    # 几何分布 (m-1) m^{-k}
    tv = 0.5 * float(np.sum(np.abs(pk / q - geo))) if q > 0 else float('nan')
    return dict(eps=eps, q=q, EX=EX, mu1=mu1, mu2=mu2, mu3=mu3, G=G, delta=delta, nu2=nu2, W=W, tv=tv,
                bmin=float(b.min()))

def run(case, nmax, cK=20, alpha=None, amp=0.0, omega=1.0, K0=None, snaps=(), out=None, log_every=1000, Kmin=64, split=0, mm=2, aa=2):
    m, r0, b, info = init_case(case, alpha, amp, omega, K0, mm, aa)
    L = 1100 if m == 2 else 700
    keys = ['eps','q','EX','mu1','mu2','mu3','G','delta','nu2','W','tv','r0res','bmin','lost','K']
    rec = {k: np.zeros(nmax + 1) for k in keys}
    snapdata = {}
    t0 = time.time()
    lost = 0.0; r0res = 0.0
    K_init = b.size
    for n in range(nmax + 1):
        # 数组长度取 K_init + cK*(n+10)：重尾初值的大值尾巴会与主体合并而右移 O(n)，
        # 若只取 max(K_init, cK*n)，这部分倾斜质量被截掉，临界条件以 O(K*lost) 的速度漂移（实测 n=7500 时 delta≈-4e-3）
        Kt = max(Kmin, K_init + int(cK * (n + 10)), b.size)
        if Kt > b.size:
            b = np.concatenate([b, np.zeros(Kt - b.size)])
        kk = np.arange(1, b.size + 1, dtype=np.float64)
        LL = min(L, b.size)
        wpow = np.exp(-kk[:LL] * math.log(m))
        d = diagnostics(m, r0, b, kk, wpow)
        for k in d: rec[k][n] = d[k]
        rec['lost'][n] = lost; rec['K'][n] = b.size; rec['r0res'][n] = r0res
        if n in snaps:
            stride = max(1, n // 500)
            snapdata[f'head_{n}'] = b[:300].copy()
            snapdata[f'coarse_{n}'] = b[: min(b.size, 20 * n + 20) : stride].copy()
            snapdata[f'stride_{n}'] = np.array([stride])
        if log_every and n % log_every == 0:
            print(f'n={n:6d} K={b.size:8d} n*eps={n*d["eps"]:.10f} n^2 q={n*n*d["q"]:.8f} n^2 EX={n*n*d["EX"]:.6f} '
                  f'tv={d["tv"]:.3e} delta={d["delta"]:.2e} lost={lost:.2e} t={time.time()-t0:.1f}s', flush=True)
        if n == nmax: break
        r0, b, lost, r0res = step(m, r0, b, split)
    if out:
        np.savez_compressed(out, **rec, **snapdata, info=json.dumps(dict(info, case=case, nmax=nmax, cK=cK, m=m, split=split)))
    return rec, snapdata, info

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', required=True); ap.add_argument('--nmax', type=int, required=True)
    ap.add_argument('--cK', type=float, default=20); ap.add_argument('--alpha', type=float)
    ap.add_argument('--amp', type=float, default=0.0); ap.add_argument('--omega', type=float, default=1.0)
    ap.add_argument('--K0', type=int); ap.add_argument('--out'); ap.add_argument('--log_every', type=int, default=1000)
    ap.add_argument('--snaps', default=''); ap.add_argument('--split', type=int, default=0)
    ap.add_argument('--m', type=int, default=2); ap.add_argument('--a', type=int, default=2)
    a = ap.parse_args()
    snaps = set(int(s) for s in a.snaps.split(',') if s)
    run(a.case, a.nmax, a.cK, a.alpha, a.amp, a.omega, a.K0, snaps, a.out, a.log_every, split=a.split, mm=a.m, aa=a.a)

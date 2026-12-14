"""验证：(1) 前几代与精确有理数计算对比；(2) FFT 与直接卷积对比；(3) 截断值加倍对比。"""
import numpy as np, math
from fractions import Fraction
import dr_numerics as dn

def exact_dd2(nsteps):
    P = {0: Fraction(4,5), 2: Fraction(1,5)}
    out = []
    for n in range(nsteps + 1):
        eps = sum(p * (2**k) for k, p in P.items()) - 1
        q = 1 - P.get(0, 0)
        out.append((float(eps), float(q)))
        if n == nsteps: break
        S = {}
        items = list(P.items())
        for k1, p1 in items:
            for k2, p2 in items:
                s = k1 + k2; S[s] = S.get(s, 0) + p1 * p2
        Pn = {}
        for s, p in S.items():
            k = max(s - 1, 0); Pn[k] = Pn.get(k, 0) + p
        P = Pn
    return out

def direct_step(m, r0, b):
    K = b.size
    full = np.concatenate([[r0], b])
    conv = full
    for _ in range(m - 1):
        conv = np.convolve(conv, full)
    nb = conv[2:K+2] / m          # 取值 k+1 -> 新取值 k，k=1..K
    L = min(K, 1100)
    r0n = 1.0 - float(np.sum(np.exp(-np.arange(1, L+1) * math.log(m)) * nb[:L]))   # 归一化（精确公式数值不稳定）
    return r0n, nb

# (1) 精确有理数（n<=9）
ex = exact_dd2(9)
rec, _, _ = dn.run('dd2', 9, cK=20, log_every=0)
err1 = max(max(abs(rec['eps'][n] - ex[n][0]) / ex[n][0], abs(rec['q'][n] - ex[n][1]) / ex[n][1]) for n in range(1, 10))
print('(1) 与精确有理数计算的最大相对误差 (n<=9):', err1)

# (2) FFT 与直接卷积（m=2 与 m=3，n<=300）
for case in ['dd2', 'tp3']:
    m, r0, b, _ = dn.init_case(case)
    r0d, bd = r0, b.copy()
    worst = 0.0
    for n in range(300):
        K = max(64, 20 * (n + 10))
        if b.size < K: b = np.concatenate([b, np.zeros(K - b.size)])
        if bd.size < K: bd = np.concatenate([bd, np.zeros(K - bd.size)])
        r0, b, _, _ = dn.step(m, r0, b)
        r0d, bd = direct_step(m, r0d, bd)
        e1 = np.sum(b) ; e2 = np.sum(bd)
        worst = max(worst, abs(e1 - e2) / e2, abs(r0 - r0d) / max(1e-300, 1 - r0d))
    print(f'(2) {case}: FFT 与直接卷积，n<=300 内 (sum b, 1-r0) 的最大相对差:', worst)

# (3) 不变量与截断值加倍（m=2，n<=3000）
recA, _, _ = dn.run('dd2', 3000, cK=20, log_every=0)
recB, _, _ = dn.run('dd2', 3000, cK=40, log_every=0)
import numpy as np
n = np.arange(3001)
P = np.exp(np.concatenate([[0.0], np.cumsum(np.log(recA['G'][:-1]))]))      # P_n = prod_{i<n} G_i^{m-1}，m=2
print('(3a) 临界条件 |delta_n| 的最大值 (n<=3000):', np.abs(recA['delta']).max(), ' 对照 P_3000*1e-16 =', P[-1]*1e-16)
print('(3b) W_n/(W_0 P_n)-1 的最大绝对值 (n<=3000):', np.abs(recA['W'] / (recA['W'][0] * P) - 1).max())
print('(3c) 截断 cK=20 与 cK=40 的 n*eps 最大差:', np.abs(n*recA['eps'] - n*recB['eps']).max(), ' n^2 q 最大相对差:', np.abs(recA['q'][1:]/recB['q'][1:]-1).max())
print('(3d) 精确公式的一步残差 r0res 的最大绝对值:', np.abs(recA['r0res']).max(), ' 累计截断损失 lost 最大:', np.abs(recA['lost']).max())
print('     n=3000: n*eps=%.8f  n^2 q=%.6f  n^2 EX=%.5f  tv=%.3e' % (3000*recA['eps'][-1], 3000**2*recA['q'][-1], 3000**2*recA['EX'][-1], recA['tv'][-1]))

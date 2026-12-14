"""(A2) 一般 m 求解器的验证：m=4,5 与直接卷积逐步对照；临界不变量 delta_n 与 W_n 守恒；n eps_n 与 n TV 的粗看。"""
import math, numpy as np, dr_numerics as dn
def direct_step(m, r0, b):
    K = b.size; full = np.concatenate([[r0], b]); conv = full
    for _ in range(m - 1): conv = np.convolve(conv, full)
    nb = conv[2:K+2] / m
    L = min(K, 700); r0n = 1.0 - float(np.sum(np.exp(-np.arange(1, L+1) * math.log(m)) * nb[:L]))
    return r0n, nb
for m in [4, 5]:
    _, r0, b, info = dn.init_case('tp', mm=m, aa=2); r0d, bd = r0, b.copy(); worst = 0
    for n in range(150):
        K = max(64, 20 * (n + 10))
        if b.size < K: b = np.concatenate([b, np.zeros(K - b.size)]); bd = np.concatenate([bd, np.zeros(K - bd.size)])
        r0, b, lost, _ = dn.step(m, r0, b); r0d, bd = direct_step(m, r0d, bd)
        worst = max(worst, abs(b.sum() - bd.sum()) / bd.sum(), abs((1 - r0) - (1 - r0d)) / (1 - r0d))
    print(f'm={m}: {info["desc"]}; FFT 与直接卷积 n<=150 的最大相对差 {worst:.2e}')
    rec, _, _ = dn.run('tp', 1500, cK=15, log_every=0, mm=m, aa=2)
    G = rec['G']; logP = np.concatenate([[0.0], np.cumsum((m-1) * np.log(G[:-1]))])
    print(f'   n<=1500: max|delta|={np.abs(rec["delta"]).max():.2e}, max|W/(W0 P)-1|={np.abs(rec["W"]/(rec["W"][0]*np.exp(logP))-1).max():.2e}, n*eps(1500)={1500*rec["eps"][1500]:.6f} (c={2/(m-1):.6f}), n*TV(1500)={1500*rec["tv"][1500]:.4f} (2/m={2/m:.4f})')
for case, kw in [('tp', dict(mm=2, aa=3)), ('geo2', {})]:
    m, r0, b, info = dn.init_case(case, **kw); k = np.arange(1, b.size + 1)
    print(case, info['desc'], ' 初值临界性 delta0 =', (m-1)*np.dot(k, b) - (r0 + b.sum()))

"""06（E）的数值：闭合比 Γ_n = q_n/ε_n^2（命题 7：O1 ⇔ Γ_n→1），以及尾和 nΣ_{k≥n} q_k / C1、nΣ_{k≥n}A_k / A0（命题 6）。
数据取自 02-数值实验/results/*.npz（需从 02-数值实验/ 目录运行，或用 --dir 指定）。"""
import json, math, sys, os
import numpy as np
D = sys.argv[sys.argv.index('--dir') + 1] if '--dir' in sys.argv else 'results'
runs = [('dd2_n20000_cK20', 'm=2,{0,2}'), ('tp2a3_n10000', 'm=2,{0,3}'), ('geo2_n10000', 'm=2,geometric'),
        ('tp3_n10000_cK20', 'm=3,{0,2}'), ('tp4_n10000', 'm=4,{0,2}'), ('tp5_n10000', 'm=5,{0,2}')]
out = {}
for name, lab in runs:
    z = np.load(os.path.join(D, name + '.npz')); info = json.loads(str(z['info'])); m = info['m']
    eps, q = z['eps'], z['q']; N = eps.size - 1; n = np.arange(N + 1)
    c = 2/(m - 1); C1 = c*c; A0 = 2*c
    G = np.full(N + 1, np.nan); G[1:] = q[1:]/eps[1:]**2
    A = (m - 1)/m*(1 - (1 - q)**m)
    tailA = np.cumsum(A[::-1])[::-1]; tailq = np.cumsum(q[::-1])[::-1]
    # 尾和在 n 接近 N 时被截断：只报告 n <= N/4，并用 c/(k) 型外推补上 k>N 的尾巴（A_k ~ A0/k^2, q_k ~ C1/k^2）
    corrA = A0/N; corrq = C1/N
    y = n*(G - 1)
    sl = {str(k): float((y[2*k] - y[k])/math.log(2)) for k in [500, 1000, 2500, 5000] if 2*k <= N}
    r = dict(label=lab, m=m,
             Gamma={str(k): float(G[k]) for k in [100, 1000, 3000, N]},
             n_Gamma_minus_1={str(k): float(y[k]) for k in [1000, 3000, N]},
             local_slope_of_n_Gamma_minus_1=sl,
             n_tailq_over_C1={str(k): float(k*(tailq[k] + corrq)/C1) for k in [100, 1000, N//4]},
             n_tailA_over_A0={str(k): float(k*(tailA[k] + corrA)/A0) for k in [100, 1000, N//4]})
    out[name] = r
    print(f"{lab:14s} Γ_n: " + ', '.join(f'n={k}: {v:.6f}' for k, v in r['Gamma'].items()),
          "| n(Γ_n-1): " + ', '.join(f'{v:.3f}' for v in r['n_Gamma_minus_1'].values()),
          "| 其对 log n 的局部斜率: " + ', '.join(f'{v:+.3f}' for v in sl.values()),
          "| nΣq/C1: " + ', '.join(f'{v:.5f}' for v in r['n_tailq_over_C1'].values()))
json.dump(out, open(os.path.join(D, 'closure_06.json'), 'w'), indent=1, ensure_ascii=False)

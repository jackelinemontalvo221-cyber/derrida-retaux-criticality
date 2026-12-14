"""重尾与对数周期调制的专门分析：与未调制的 alpha=4 对照相减，按窗口估计振荡振幅随 n 的变化。"""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})
def load(p):
    z = np.load(p); d = {k: z[k] for k in z.files}; d['info'] = json.loads(str(d['info'])); return d
R = {}
files = {'a3': 'results/ht_a3_amp0_w3_n10000.npz', 'a4': 'results/ht_a4_amp0_w3_n10000.npz',
         'a4w3': 'results/ht_a4_amp0.5_w3_n10000.npz', 'a4w6': 'results/ht_a4_amp0.5_w6_n10000.npz',
         'a6w3': 'results/ht_a6_amp0.5_w3_n10000.npz'}
D = {k: load(v) for k, v in files.items() if os.path.exists(v)}
out = {}
for k, d in D.items():
    n = np.arange(d['eps'].size); nE = n * d['eps']; nq = n**2 * d['q']
    out[k] = dict(desc=d['info']['desc'], max_abs_delta=float(np.abs(d['delta']).max()),
                  n_eps={str(j): float(nE[j]) for j in [100, 300, 1000, 3000, 10000]},
                  n2q={str(j): float(nq[j]) for j in [100, 300, 1000, 3000, 10000]},
                  tv_times_n={str(j): float(j * d['tv'][j]) for j in [1000, 10000]})
# alpha=3：线性外推（截断初值 K0=1e5 造成的跨越）
if 'a3' in D:
    d = D['a3']; n = np.arange(d['eps'].size); sel = (n >= 1000)
    for lab, y in [('n_eps', n * d['eps']), ('n2q', n**2 * d['q'])]:
        A = np.vstack([np.ones(sel.sum()), n[sel] / 1e5, 1.0 / n[sel]]).T
        c, *_ = np.linalg.lstsq(A, y[sel], rcond=None)
        out['a3'][lab + '_fit_C+b*(n/1e5)+a/n'] = [float(v) for v in c]
# alpha=4（未调制）：拟合 C + a/log n + b/log^2 n
if 'a4' in D:
    d = D['a4']; n = np.arange(d['eps'].size); idx = np.unique(np.round(np.exp(np.linspace(math.log(300), math.log(10000), 400))).astype(int))
    L = np.log(idx.astype(float))
    for lab, y in [('n_eps', idx * d['eps'][idx]), ('n2q', idx**2 * d['q'][idx])]:
        A = np.vstack([np.ones_like(L), 1 / L, 1 / L**2]).T
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        out['a4'][lab + '_fit_C+a/L+b/L^2'] = [float(v) for v in c]
# 调制：与 a4 相减后，在宽度为一个周期的窗口内拟合 局部线性(log n) + cos + sin，得到振幅随 n 的变化
def windowed_amp(L, y, w, centers):
    amps = []
    half = math.pi / w
    for Lc in centers:
        s = (L > Lc - half) & (L < Lc + half)
        A = np.vstack([np.ones(s.sum()), L[s] - Lc, np.cos(w * L[s]), np.sin(w * L[s])]).T
        c, *_ = np.linalg.lstsq(A, y[s], rcond=None)
        amps.append(float(math.hypot(c[2], c[3])))
    return amps
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for key, w, ref in [('a4w3', 3.0, 'a4'), ('a4w6', 6.0, 'a4'), ('a6w3', 3.0, None)]:
    if key not in D: continue
    d = D[key]; n = np.arange(d['eps'].size)
    idx = np.unique(np.round(np.exp(np.linspace(math.log(30), math.log(10000), 1500))).astype(int)); L = np.log(idx.astype(float))
    for lab, arr, scale in [('n_eps', 'eps', 1), ('n2q', 'q', 2)]:
        y = idx**scale * d[arr][idx]
        if ref and ref in D:
            y = y - idx**scale * D[ref][arr][idx]
        lo = math.log(30) + math.pi / w; hi = math.log(10000) - math.pi / w
        centers = list(np.arange(lo, hi + 1e-9, (hi - lo) / 6)) if hi > lo else []
        amps = windowed_amp(L, y, w, centers)
        out[key][lab + '_windowed_amp'] = {f'n≈{math.exp(c):.0f}': a for c, a in zip(centers, amps)}
        if lab == 'n_eps':
            ax[0].plot(L, y - np.polyval(np.polyfit(L, y, 3), L), lw=1, label=f'{key} (minus {ref})' if ref else key)
            ax[1].semilogy([math.exp(c) for c in centers], amps, 'o-', label=key); ax[1].set_xscale('log')
ax[0].set_xlabel(r'$\log n$'); ax[0].set_ylabel(r'$n\varepsilon_n$: modulated minus control, detrended'); ax[0].legend(fontsize=8)
ax[1].set_xlabel('n (window center)'); ax[1].set_ylabel(r'oscillation amplitude in $n\varepsilon_n$'); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig('figs/fig6_modulated_tails.png', dpi=130); plt.close(fig)
json.dump(out, open('results/summary_mod.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))

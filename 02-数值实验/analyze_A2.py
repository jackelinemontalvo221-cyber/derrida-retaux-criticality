"""(A2)：对各算例拟合对数修正系数 beta，并与理论 (m+1)/(2(m-1)) 及旧猜测 3/m 比较。"""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})
runs = [('dd2_n20000_cK20', 'm=2, {0,2}'), ('tp2a3_n10000', 'm=2, {0,3}'), ('geo2_n10000', 'm=2, geometric'),
        ('tp3_n10000_cK20', 'm=3, {0,2}'), ('tp4_n10000', 'm=4, {0,2}'), ('tp5_n10000', 'm=5, {0,2}')]
def load(p):
    z = np.load(p); d = {k: z[k] for k in z.files}; d['info'] = json.loads(str(d['info'])); return d
def fit(n, y, lo, hi, ext):
    idx = np.unique(np.round(np.exp(np.linspace(math.log(lo), math.log(hi), 500))).astype(int))
    nn = n[idx].astype(float); L = np.log(nn)
    cols = [np.ones_like(nn), 1/nn, L/nn, 1/nn**2] + ([L/nn**2, L**2/nn**2] if ext else [])
    A = np.vstack(cols).T; c, *_ = np.linalg.lstsq(A, y[idx], rcond=None)
    return c
out = {}
for name, lab in runs:
    p = f'results/{name}.npz'
    if not os.path.exists(p): continue
    d = load(p); m = d['info']['m']; c = 2/(m-1); C1 = 4/(m-1)**2; C3 = 4*m/(m-1)**3
    n = np.arange(d['eps'].size); N = int(n[-1])
    yE = n*d['eps']/c; yQ = n**2*d['q']/C1; yX = n**2*d['EX']/C3
    r = dict(label=lab, m=m, nmax=N, beta_theory=(m+1)/(2*(m-1)), three_over_m=3/m,
             max_abs_delta=float(np.abs(d['delta']).max()), n_tv_end=float(N*d['tv'][N]), two_over_m=2/m)
    for tag, ext in [('basic', False), ('ext', True)]:
        for lo in [500, 1000]:
            cE = fit(n, yE, lo, N, ext); cQ = fit(n, yQ, lo, N, ext); cX = fit(n, yX, lo, N, ext)
            r[f'{tag}_lo{lo}'] = dict(C_eps=float(cE[0]), beta=float(cE[2]), C_q=float(cQ[0]), two_beta_q=float(cQ[2]),
                                      C_EX=float(cX[0]), two_beta_EX=float(cX[2]))
    # 固定 beta=理论值后，看 n*(y-1) - beta*log n 是否趋于常数（对 1/n 修正）
    y = n*(yE-1)
    r['local_slope'] = {str(k): float((y[2*k]-y[k])/math.log(2)) for k in [500, 1000, 2500, 5000, 10000] if 2*k <= N}
    yq = n*(yQ-1)
    r['local_slope_q_half'] = {str(k): float((yq[2*k]-yq[k])/math.log(2)/2) for k in [500, 1000, 2500, 5000, 10000] if 2*k <= N}
    th = r['beta_theory']; w = n[200:]; z = w*(yE[200:]-1) - th*np.log(w)
    r['tail_check'] = {str(k): float(k*(yE[k]-1) - th*math.log(k)) for k in [1000, 3000, N]}
    out[name] = r
json.dump(out, open('results/summary_A2.json', 'w'), indent=1, ensure_ascii=False)
for k, r in out.items():
    b = r['basic_lo1000']; e = r['ext_lo1000']
    print(f"{r['label']:16s} beta(basic)={b['beta']:.4f} beta(ext)={e['beta']:.4f} | beta from q (=coef/2): {b['two_beta_q']/2:.4f}/{e['two_beta_q']/2:.4f} | from EX: {b['two_beta_EX']/2:.4f}/{e['two_beta_EX']/2:.4f} | theory={r['beta_theory']:.4f} 3/m={r['three_over_m']:.4f} | C_eps={b['C_eps']:.7f} | n*TV={r['n_tv_end']:.4f} (2/m={r['two_over_m']:.4f})")
    print('      local slope eps:', {k: round(v, 4) for k, v in r['local_slope'].items()}, ' q/2:', {k: round(v, 4) for k, v in r['local_slope_q_half'].items()})
    print('      n(n eps/c-1)-beta_th*log n:', {k: round(v, 4) for k, v in r['tail_check'].items()})
# 图：beta 对 m
fig, ax = plt.subplots(figsize=(6, 4))
mm = np.linspace(2, 5.2, 200)
ax.plot(mm, (mm+1)/(2*(mm-1)), 'k-', label=r'theory $\beta_m=\frac{m+1}{2(m-1)}$')
ax.plot(mm, 3/mm, 'k--', lw=0.8, label=r'old guess $3/m$')
for i, (k, r) in enumerate(out.items()):
    x = r['m'] + (0.05 if 'geometric' in r['label'] else (-0.05 if '{0,3}' in r['label'] else 0))
    ls = r['local_slope']; kmax = max(ls, key=lambda t: int(t))
    ax.plot(x, ls[kmax], 'o', color=f'C{i}', label=r['label'] + ' (local slope)')
    ax.plot(x, r['ext_lo1000']['beta'], 'o', mfc='none', color=f'C{i}')
ax.plot([], [], 'ko', mfc='none', label='hollow: 6-term fit')
ax.set_xlabel('m'); ax.set_ylabel(r'fitted $\beta$ in $n\varepsilon_n/c=1+\beta\log n/n+\cdots$'); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig('figs/fig7_beta_vs_m.png', dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for name, lab in runs:
    p = f'results/{name}.npz'
    if not os.path.exists(p): continue
    d = load(p); m = d['info']['m']; c = 2/(m-1); n = np.arange(d['eps'].size); k = n[100:]
    y = k*(k*d['eps'][100:]/c - 1)
    axs[0].semilogx(k, y - (m+1)/(2*(m-1))*np.log(k), label=lab)
    axs[1].semilogx(k, y - (3/m)*np.log(k), label=lab)
axs[0].set_title(r'$n(n\varepsilon_n/c-1)-\frac{m+1}{2(m-1)}\log n$ (theory: flat)')
axs[1].set_title(r'$n(n\varepsilon_n/c-1)-\frac{3}{m}\log n$ (old guess)')
for a in axs: a.set_xlabel('n'); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig('figs/fig8_beta_flatness.png', dpi=130); plt.close(fig)

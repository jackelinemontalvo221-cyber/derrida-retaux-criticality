"""(Q1) 结果汇总与作图：读 results/q1_light.jsonl、q1_heavy.jsonl 与 q1_series_*.npy。"""
import json, math, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})
import os
_NPZ = np.load('results/q1_series.npz') if os.path.exists('results/q1_series.npz') else None
def load_series(i):
    return _NPZ[i] if _NPZ is not None else np.load(f'results/q1_series_{i}.npy')
L = [json.loads(l) for l in open('results/q1_light.jsonl')]; H = [json.loads(l) for l in open('results/q1_heavy.jsonl')]
L.sort(key=lambda r: r['id']); H.sort(key=lambda r: (r['alpha'], r['K0']))
out = dict(light=L, heavy=H, summary={})
print('=== 轻尾 ===')
for m in sorted(set(r['m'] for r in L)):
    R = [r for r in L if r['m'] == m]; n0 = [r['n0'] for r in R]
    dev = [r['nG1_end'] - r['g1_theory'] for r in R]
    s = dict(count=len(R), n0_max=max(n0), n0_median=float(np.median(n0)), all_below=all(r['Gamma_end'] < 1 for r in R),
             nG1_end_min=min(r['nG1_end'] for r in R), nG1_end_max=max(r['nG1_end'] for r in R), g1=R[0]['g1_theory'],
             max_abs_delta=max(r['max_abs_delta'] for r in R))
    out['summary'][f'light_m{m}'] = s
    print(f"m={m}: {len(R)} 个；n0 = {sorted(n0)}；末端 Γ<1: {s['all_below']}；n(Γ-1)∈[{s['nG1_end_min']:.3f},{s['nG1_end_max']:.3f}]，g1={s['g1']:.4f}；max|δ|={s['max_abs_delta']:.1e}")
print('=== 多项式尾（m=2）===')
fits = {}
for r in H:
    S = load_series(r['id']); G, neps, n2q = S[0], S[1], S[2]; N = G.size - 1; n = np.arange(N + 1)
    g1 = r['g1_theory']; Rn = G - 1 - g1 / np.maximum(n, 1); E = neps - 1
    idx = np.unique(np.round(np.exp(np.linspace(math.log(300), math.log(N), 40))).astype(int))
    fit = {}
    for name, y in [('Gamma', Rn), ('neps', E)]:
        yy = y[idx]
        if np.all(yy > 0):
            p = np.polyfit(np.log(idx), np.log(yy), 1); fit[name] = float(p[0])
        else:
            fit[name] = None
    fits[r['id']] = fit
    pts = {k: float(G[k] - 1) for k in [100, 1000, N]}
    r.update(dict(fit_slope_Gamma_minus_g1=fit['Gamma'], fit_slope_neps=fit['neps'], Gm1=pts))
    print(f"α={r['alpha']:<5} K0={r['K0']:<6} n0={r['n0']:<5} Γ-1: n=100 {pts[100]:+.2e}, 1000 {pts[1000]:+.2e}, {N} {pts[N]:+.2e} | "
          f"拟合斜率 (Γ-1-g1/n): {fit['Gamma'] if fit['Gamma'] is None else round(fit['Gamma'],3)}，(nε/c-1): {fit['neps'] if fit['neps'] is None else round(fit['neps'],3)}；4-α={4-r['alpha']:+.2f} | max|δ|={r['max_abs_delta']:.1e}")
json.dump(out, open('results/q1_summary.json', 'w'), indent=1, ensure_ascii=False)
# 图 1：轻尾 n(Γ_n-1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cols = {2: 'C0', 3: 'C1', 4: 'C2', 5: 'C3', 6: 'C4'}
for r in L:
    S = load_series(r['id']); G = S[0]; n = np.arange(G.size)
    ax[0].semilogx(n[5:], n[5:] * (G[5:] - 1), color=cols[r['m']], lw=0.7, alpha=0.7)
for m, cc in cols.items():
    ax[0].axhline(-5 * (m + 1) / (12 * (m - 1)), color=cc, ls='--', lw=1, label=f'm={m}: $g_1$')
ax[0].set_ylim(-3, 1); ax[0].set_xlabel('n'); ax[0].set_ylabel(r'$n(\Gamma_n-1)$'); ax[0].legend(fontsize=7); ax[0].set_title('light tails (30 random critical laws)')
for r in H:
    S = load_series(r['id']); G = S[0]; n = np.arange(G.size); y = G - 1
    ls = '-' if r['K0'] == 50000 else ':'
    ax[1].loglog(n[10:], np.abs(y[10:]), ls, lw=1, label=f"α={r['alpha']}, K0={r['K0']}")
ax[1].loglog(n[10:], 1.25 / n[10:], 'k--', lw=0.8, label=r'$1.25/n$ (light-tail $|g_1|/n$)')
ax[1].set_xlabel('n'); ax[1].set_ylabel(r'$|\Gamma_n-1|$'); ax[1].legend(fontsize=6); ax[1].set_title('polynomial tilted tails, m=2')
fig.tight_layout(); fig.savefig('figs/fig9_q1.png', dpi=130)

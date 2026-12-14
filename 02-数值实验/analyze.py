"""分析 results/*.npz：极限常数拟合、D(n)、标度函数、对数周期残差。输出 figs/*.png 与 results/summary.json。"""
import json, math, glob, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import lombscargle
os.makedirs('figs', exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})

def load(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['info'] = json.loads(str(d['info']))
    return d

def logspaced_idx(lo, hi, num=400):
    return np.unique(np.round(np.exp(np.linspace(math.log(lo), math.log(hi), num))).astype(int))

def fit_const(n, y, lo, hi, basis='a'):
    """在 [lo,hi] 上按对数均匀取点，拟合 y = C + a/n + b log n/n + d/n^2，返回系数与残差。"""
    idx = logspaced_idx(lo, hi)
    nn = n[idx].astype(float); yy = y[idx]
    cols = [np.ones_like(nn), 1/nn, np.log(nn)/nn, 1/nn**2]
    A = np.vstack(cols).T
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    res = yy - A @ coef
    return coef, float(np.abs(res).max()), idx

def basic(d):
    m = d['info']['m']; c = 2.0/(m-1)
    n = np.arange(d['eps'].size)
    out = dict(m=m, c=c, n=n,
               A_eps = n*d['eps'] / c,                         # 应 -> 1 （C4b）
               A_q   = n**2*d['q'] / (4.0/(m-1)**2),           # 应 -> 1 （C1）
               A_EX  = n**2*d['EX'] / (4.0*m/(m-1)**3),        # 应 -> 1 （C3）
               tv = d['tv'])
    # D(n) = sum_{k<n} eps_k - c log n
    cs = np.concatenate([[0.0], np.cumsum(d['eps'][:-1])])
    with np.errstate(divide='ignore'):
        out['D'] = cs - c*np.log(np.maximum(n, 1))
    # W 不变量检查
    G = d['G']
    logP = np.concatenate([[0.0], np.cumsum((m-1)*np.log(G[:-1]))])
    out['Wchk'] = d['W'] / (d['W'][0]*np.exp(logP)) - 1
    out['logP'] = logP
    return out

summary = {}
# ---------- 主算例 dd2 与 tp3 ----------
for name in ['dd2_n20000_cK20', 'dd2_n6000_cK40', 'tp3_n10000_cK20']:
    p = f'results/{name}.npz'
    if not os.path.exists(p): continue
    d = load(p); B = basic(d); n = B['n']; N = n[-1]
    s = dict(desc=d['info']['desc'], nmax=int(N), max_abs_delta=float(np.abs(d['delta']).max()),
             max_abs_Wchk=float(np.abs(B['Wchk'][1:]).max()), max_lost=float(np.abs(d['lost']).max()))
    for lab, y in [('n_eps/c', B['A_eps']), ('n2_q/C1', B['A_q']), ('n2_EX/C3', B['A_EX'])]:
        s[lab+'_at'] = {str(k): float(y[k]) for k in [100, 1000, 3000, 10000, 20000] if k <= N}
        for lo in [300, 1000]:
            coef, rmax, _ = fit_const(n, y, lo, N)
            s[f'{lab}_fit_from_{lo}'] = dict(C=float(coef[0]), a=float(coef[1]), b_logn=float(coef[2]), d=float(coef[3]), maxres=rmax)
    s['tv_at'] = {str(k): float(B['tv'][k]) for k in [100, 1000, 10000, 20000] if k <= N}
    s['n_tv_at'] = {str(k): float(k*B['tv'][k]) for k in [100, 1000, 10000, 20000] if k <= N}
    s['D_at'] = {str(k): float(B['D'][k]) for k in [100, 1000, 3000, 10000, 20000] if k <= N}
    summary[name] = s

# 截断对照
if os.path.exists('results/dd2_n6000_cK40.npz') and os.path.exists('results/dd2_n20000_cK20.npz'):
    a = load('results/dd2_n20000_cK20.npz'); b = load('results/dd2_n6000_cK40.npz')
    k = np.arange(1, 6001)
    summary['truncation_check'] = dict(max_abs_diff_n_eps=float(np.abs(k*a['eps'][1:6001]-k*b['eps'][1:6001]).max()),
                                       max_rel_diff_q=float(np.abs(a['q'][1:6001]/b['q'][1:6001]-1).max()))

# ---------- 图 1：dd2 的三个比值 ----------
if 'dd2_n20000_cK20' in summary:
    d = load('results/dd2_n20000_cK20.npz'); B = basic(d); n = B['n']
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sl = slice(10, None)
    ax[0].semilogx(n[sl], B['A_eps'][sl], label=r'$n\varepsilon_n/2$  (C4b)')
    ax[0].semilogx(n[sl], B['A_q'][sl], label=r'$n^2q_n/4$  (C1)')
    ax[0].semilogx(n[sl], B['A_EX'][sl], label=r'$n^2E(X_n)/8$  (C3)')
    ax[0].axhline(1, color='k', lw=0.8); ax[0].set_ylim(0.95, 1.12); ax[0].set_xlabel('n'); ax[0].legend()
    ax[0].set_title(r'$m=2$, $X_0=\frac{4}{5}\delta_0+\frac{1}{5}\delta_2$')
    ax[1].loglog(n[sl], B['A_eps'][sl]-1, label=r'$n\varepsilon_n/2-1$')
    ax[1].loglog(n[sl], B['A_q'][sl]-1, label=r'$n^2q_n/4-1$')
    ax[1].loglog(n[sl], B['A_EX'][sl]-1, label=r'$n^2E(X_n)/8-1$')
    ax[1].loglog(n[sl], B['tv'][sl], label='TV to geometric (C2)')
    ax[1].loglog(n[sl], 1.0/n[sl], 'k--', lw=0.8, label='1/n')
    ax[1].set_xlabel('n'); ax[1].legend(fontsize=8); ax[1].set_title('distance to conjectured limits')
    fig.tight_layout(); fig.savefig('figs/fig1_dd2_limits.png', dpi=130); plt.close(fig)

    # ---------- 图 2：标度函数 n^2 2^k P(X_n=k) vs k/n ----------
    fig, ax = plt.subplots(figsize=(6, 4))
    for N in [300, 1000, 3000, 10000, 20000]:
        if f'coarse_{N}' not in d: continue
        st = int(d[f'stride_{N}'][0]); bb = d[f'coarse_{N}']; kk = 1 + st*np.arange(bb.size)
        ax.semilogy(kk/N, N**2*bb, lw=1, label=f'n={N}')
    x = np.linspace(0, 20, 400); ax.semilogy(x, 4*np.exp(-2*x), 'k--', lw=1, label=r'$4e^{-2x}$ (C5)')
    ax.set_xlim(0, 15); ax.set_ylim(1e-12, 10); ax.set_xlabel(r'$x=k/n$'); ax.set_ylabel(r'$n^2\,2^kP(X_n=k)$'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig('figs/fig2_dd2_scaling.png', dpi=130); plt.close(fig)

# ---------- 图 3：D(n) ----------
fig, ax = plt.subplots(figsize=(6, 4))
for name, lab in [('dd2_n20000_cK20', 'm=2'), ('tp3_n10000_cK20', 'm=3')]:
    p = f'results/{name}.npz'
    if not os.path.exists(p): continue
    B = basic(load(p)); n = B['n']; ax.semilogx(n[10:], B['D'][10:], label=lab)
ax.set_xlabel('n'); ax.set_ylabel(r'$D(n)=\sum_{k<n}\varepsilon_k-\frac{2}{m-1}\log n$'); ax.legend()
fig.tight_layout(); fig.savefig('figs/fig3_D.png', dpi=130); plt.close(fig)

# ---------- 重尾与对数周期调制 ----------
ht = sorted(glob.glob('results/ht_*.npz'))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
lomb = {}
for p in ht:
    d = load(p); B = basic(d); n = B['n']; N = n[-1]; tag = os.path.basename(p)[:-4]
    info = d['info']; nE = n*d['eps']; nq = n**2*d['q']
    s = dict(desc=info['desc'], max_abs_delta=float(np.abs(d['delta']).max()), delta_end=float(d['delta'][-1]),
             n_eps_at={str(k): float(nE[k]) for k in [100, 1000, 3000, 10000] if k <= N},
             n2q_at={str(k): float(nq[k]) for k in [100, 1000, 3000, 10000] if k <= N})
    # 平滑拟合后的残差（对 log n 均匀取样），再看给定频率的振幅
    lo = 200
    idx = logspaced_idx(lo, N, 600); nn = n[idx].astype(float); L = np.log(nn)
    for lab, y in [('n_eps', nE), ('n2q', nq)]:
        yy = y[idx]
        # 平滑基：1, 1/n, log n/n, 1/log n, 1/log^2 n（重尾时修正可能是对数型）
        A = np.vstack([np.ones_like(nn), 1/nn, np.log(nn)/nn, 1/L, 1/L**2]).T
        coef, *_ = np.linalg.lstsq(A, yy, rcond=None); res = yy - A @ coef
        om = info.get('omega', None); amp_fit = None
        w = float(json.loads(json.dumps(info.get('desc'))).split('omega=')[1].split(',')[0]) if 'omega=' in info['desc'] else None
        if w:
            A2 = np.vstack([A.T, np.cos(w*L), np.sin(w*L)]).T
            c2, *_ = np.linalg.lstsq(A2, yy, rcond=None)
            amp_fit = float(math.hypot(c2[-2], c2[-1]))
        freqs = np.linspace(0.5, 30, 600)
        pg = lombscargle(L, res - res.mean(), freqs, normalize=False)
        s[lab+'_smooth_fit'] = [float(v) for v in coef]
        s[lab+'_res_max'] = float(np.abs(res).max())
        s[lab+'_amp_at_omega'] = amp_fit
        s[lab+'_peak_freq'] = float(freqs[np.argmax(pg)])
        lomb[(tag, lab)] = (freqs, pg, L, res)
    summary[tag] = s
    if 'n_eps' in [k[1] for k in lomb]:
        ax[0].semilogx(n[20:], nE[20:], lw=1, label=info['desc'].replace('m=2, heavy tail ', ''))
ax[0].set_xlabel('n'); ax[0].set_ylabel(r'$n\varepsilon_n$'); ax[0].legend(fontsize=7); ax[0].set_title('heavy / modulated tails (m=2)')
for (tag, lab), (freqs, pg, L, res) in lomb.items():
    if lab != 'n_eps': continue
    ax[1].plot(L, res, lw=1, label=tag.replace('ht_', '').replace('_n10000', ''))
ax[1].set_xlabel(r'$\log n$'); ax[1].set_ylabel(r'residual of $n\varepsilon_n$ after smooth fit'); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig('figs/fig4_heavy_tails.png', dpi=130); plt.close(fig)

# dd2 的对数周期检验
if os.path.exists('results/dd2_n20000_cK20.npz'):
    d = load('results/dd2_n20000_cK20.npz'); n = np.arange(d['eps'].size); N = n[-1]
    idx = logspaced_idx(300, N, 800); nn = n[idx].astype(float); L = np.log(nn); yy = (n*d['eps'])[idx]
    A = np.vstack([np.ones_like(nn), 1/nn, np.log(nn)/nn, 1/nn**2, np.log(nn)/nn**2]).T
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None); res = yy - A @ coef
    freqs = np.linspace(0.5, 30, 600); pg = lombscargle(L, res - res.mean(), freqs, normalize=False)
    best = freqs[np.argmax(pg)]
    A2 = np.vstack([A.T, np.cos(best*L), np.sin(best*L)]).T; c2, *_ = np.linalg.lstsq(A2, yy, rcond=None)
    summary['dd2_logperiodic'] = dict(fit_coef=[float(v) for v in coef], res_max=float(np.abs(res).max()),
                                      peak_freq=float(best), amp_at_peak=float(math.hypot(c2[-2], c2[-1])))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(L, res); ax[0].set_xlabel(r'$\log n$'); ax[0].set_title(r'dd2: residual of $n\varepsilon_n$ after 5-term smooth fit')
    ax[1].plot(freqs, pg); ax[1].set_xlabel(r'frequency $\omega$ in $\log n$'); ax[1].set_title('Lomb–Scargle periodogram')
    fig.tight_layout(); fig.savefig('figs/fig5_dd2_logperiodic.png', dpi=130); plt.close(fig)

json.dump(summary, open('results/summary.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1, ensure_ascii=False)[:6000])

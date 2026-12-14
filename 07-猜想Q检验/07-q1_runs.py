"""
(Q1) 猜想 Q 的数值稳健性检验：随机临界初值下 Γ_n = q_n/ε_n^2 是否最终 < 1。
用法：python3 07-q1_runs.py light   # 轻尾随机初值（m=2..6）
      python3 07-q1_runs.py heavy   # 多项式倾斜尾 b(k) ∝ k^{-α}（m=2，split 卷积）
每个算例一行 JSON 追加到 results/q1_<kind>.jsonl，序列 [Γ_n, nε_n/c, n²q_n/C1, δ_n] 存到 results/q1_series_<id>.npy
（交付版把它们打包成 results/q1_series.npz，见 07-q1_analyze.py）。
复用 02-数值实验/dr_numerics.py 的 step()（FFT + 精确 r0 项 + 归一化定 r0）。
"""
import sys, json, math, time, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '02-数值实验'))  # 用 02-数值实验/dr_numerics.py
import dr_numerics as dn

def critical_from_shape(m, shape):
    """shape(k), k=1..K 为倾斜权重的形状；返回临界的 (r0, b)：r0 = Σ((m-1)k-1) b(k)，r0 + Σ m^{-k} b(k) = 1。"""
    k = np.arange(1, shape.size + 1, dtype=np.float64)
    L = min(shape.size, 1100 if m == 2 else 700)
    Z = float(np.sum(np.exp(-k[:L] * math.log(m)) * shape[:L]))
    S1 = float(np.sum(((m - 1) * k - 1.0) * shape))
    lam = 1.0 / (1.0 + S1 / Z)
    return 1.0 - lam, (lam / Z) * shape

def make_light(m, fam, rng):
    if fam == 'fin':                          # 有限支撑：2–6 个取值，P(X0=k) ∝ Dirichlet 权重
        kmax = 12 if m <= 3 else 8
        while True:
            s = int(rng.integers(2, 7)); sup = np.sort(rng.choice(np.arange(1, kmax + 1), size=min(s, kmax), replace=False))
            if m > 2 or sup.max() >= 2: break
        w = rng.dirichlet(np.ones(sup.size)); shape = np.zeros(int(sup.max()))
        shape[sup - 1] = w * np.exp(sup * math.log(m))
        desc = f'fin support={sup.tolist()}'
    elif fam == 'geo':                        # 几何尾：倾斜比 t ∈ [0.3,0.98]，前 5 项随机扰动
        t = float(rng.uniform(0.3, 0.98)); K = int(min(6000, math.ceil(70 / -math.log(t))))
        k = np.arange(1, K + 1); shape = t**k.astype(float)
        shape[:5] *= 1 + 0.6 * rng.uniform(-1, 1, size=min(5, K))
        desc = f'geo t={t:.3f} K={K}'
    else:                                     # 混合：有限支撑 + 几何尾
        _, _, a = make_light(m, 'fin', rng); _, _, g = make_light(m, 'geo', rng)
        sa, sg = a['shape'], g['shape']; K = max(sa.size, sg.size); shape = np.zeros(K)
        u = float(rng.uniform(0.1, 0.9))
        shape[:sa.size] += u * sa / sa.sum(); shape[:sg.size] += (1 - u) * sg / sg.sum()
        desc = f'mix u={u:.2f} [{a["desc"]}] + [{g["desc"]}]'
    return None, None, dict(shape=shape, desc=desc)

def run_traj(m, r0, b, nmax, cK, split, Kmin=64):
    L = 1100 if m == 2 else 700
    K_init = b.size
    eps = np.zeros(nmax + 1); q = np.zeros(nmax + 1); dl = np.zeros(nmax + 1); EX = np.zeros(nmax + 1)
    for n in range(nmax + 1):
        Kt = max(Kmin, K_init + int(cK * (n + 10)), b.size)
        if Kt > b.size: b = np.concatenate([b, np.zeros(Kt - b.size)])
        kk = np.arange(1, b.size + 1, dtype=np.float64); LL = min(L, b.size)
        pk = np.exp(-kk[:LL] * math.log(m)) * b[:LL]
        Sb = float(b.sum()); qq = float(pk.sum())
        eps[n] = Sb - qq; q[n] = qq; EX[n] = float(np.dot(kk[:LL], pk))
        dl[n] = (m - 1) * float(np.dot(kk, b)) - (r0 + Sb)
        if n == nmax: break
        r0, b, _, _ = dn.step(m, r0, b, split)
    return eps, q, dl, EX

def task(spec):
    t0 = time.time()
    m = spec['m']
    if spec['kind'] == 'light':
        rng = np.random.default_rng(spec['seed'])
        _, _, d = make_light(m, spec['fam'], rng); shape = d['shape']; desc = d['desc']
    else:
        K0 = spec['K0']; k = np.arange(1, K0 + 1, dtype=np.float64); shape = k**(-spec['alpha'])
        desc = f'poly alpha={spec["alpha"]} K0={K0}'
    r0, b = critical_from_shape(m, shape)
    eps, q, dl, EX = run_traj(m, r0, b, spec['nmax'], spec['cK'], spec['split'])
    n = np.arange(eps.size); G = np.full(eps.size, np.nan); G[1:] = q[1:] / eps[1:]**2
    ge = np.where(G[1:] >= 1)[0]; n0 = int(ge[-1] + 1) if ge.size else 0
    N = spec['nmax']; g1 = -5 * (m + 1) / (12 * (m - 1)); c = 2 / (m - 1)
    np.save(f"results/q1_series_{spec['id']}.npy", np.vstack([G, n * eps / c, n * n * q / c**2, dl]))
    out = dict(spec, desc=desc, r0=r0, n0=n0, Gamma_end=float(G[N]), nG1_end=float(N * (G[N] - 1)),
               nG1_half=float((N // 2) * (G[N // 2] - 1)), g1_theory=g1, neps_end=float(N * eps[N] / c),
               n2q_end=float(N * N * q[N] / c**2), max_abs_delta=float(np.abs(dl).max()), seconds=round(time.time() - t0, 1))
    with open(f"results/q1_{spec['kind']}.jsonl", 'a') as f: f.write(json.dumps(out) + '\n')
    return out

if __name__ == '__main__':
    kind = sys.argv[1]
    if kind == 'light':
        specs = []; i = 0
        for m in [2, 3, 4, 5, 6]:
            for fam in ['fin', 'fin', 'geo', 'geo', 'mix', 'mix']:
                specs.append(dict(kind='light', id=f'L{i:02d}', m=m, fam=fam, seed=1000 + i, nmax=2000, cK=15, split=0)); i += 1
    else:
        specs = [dict(kind='heavy', id=f'H_a{a}_K{K0}', m=2, alpha=a, K0=K0, nmax=5000, cK=20, split=64)
                 for a in [4.25, 4.5, 4.75, 5.0, 5.5, 6.0, 7.0] for K0 in [50000]]
        specs += [dict(kind='heavy', id=f'H_a4.5_K{K0}', m=2, alpha=4.5, K0=K0, nmax=5000, cK=20, split=64) for K0 in [2000, 10000]]
    # 重的先跑（大 m / 大 K0），便于两核均衡
    specs.sort(key=lambda s: -(s['m'] * 10 + s.get('K0', 0) / 1e4))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 1) as pool:
        for r in pool.imap_unordered(task, specs):
            print(r['id'], r['m'], r['desc'][:60], 'n0=', r['n0'], 'Γ_end=%.6f' % r['Gamma_end'],
                  'n(Γ-1)=%.3f (g1=%.3f)' % (r['nG1_end'], r['g1_theory']), '|δ|max=%.1e' % r['max_abs_delta'], r['seconds'], 's', flush=True)

"""
(Q2) 倾斜体部的形状检验。记 b_n(k)=m^k P(X_n=k)（k>=1），B=Σb=ε+q，归一化 X̃ 的分布 b/B，均值 μ=Σk b/B=(1+ε)/((m-1)B)。
检验：(i) 引理 8 的恒等式 q-ε^2 = (1+2ε+q)·B(1-1/m)^2·Σ_{s>=0} m^{-s}[R(s+1)-R_G(s+1)]，R(t)=E(X̃-t)^+，R_G(t)=μθ^t，θ=1-1/μ；
(ii) NBUE：R(t+1) <= θ R(t) 对所有 t；(iii) 对数凹：b(k)^2 >= b(k-1)b(k+1)（k>=2，只在可靠范围内检查）。
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_HERE, '..', '02-数值实验'))       # dr_numerics.py
_Q1 = _os.path.join(_HERE, '..', '07-猜想Q检验', '07-q1_runs.py')       # critical_from_shape()

import sys, os, json, math, numpy as np
import dr_numerics as dn
import importlib.util
spec = importlib.util.spec_from_file_location('q1', _Q1); q1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(q1)

def shape_stats(m, r0, b):
    k = np.arange(1, b.size + 1, dtype=np.float64)
    B = float(b.sum()); L = min(b.size, 1100 if m == 2 else 700)
    q = float(np.sum(np.exp(-k[:L] * math.log(m)) * b[:L])); eps = B - q
    p = b / B; mu = float(np.dot(k, p)); th = 1 - 1 / mu
    T = np.cumsum(p[::-1])[::-1]                 # T[j-1] = P(X̃ >= j)
    R = np.cumsum(T[::-1])[::-1]                 # R[t] = Σ_{j>=t+1} P(X̃>=j) = E(X̃-t)^+，t=0..K-1
    t = np.arange(R.size); RG = mu * th**t
    s = np.arange(0, min(400, R.size - 1)); W = float(np.sum(np.exp(-s * math.log(m)) * (R[s + 1] - RG[s + 1])))
    ident = (1 + 2 * eps + q) * B * (1 - 1 / m)**2 * W
    # 可靠范围：p(k) > 1e-12 * max p
    good = np.where(p > 1e-12 * p.max())[0]; kmax = int(good[-1]) if good.size else 0
    tt = np.arange(0, min(kmax, R.size - 1))
    nbue_ratio = R[tt + 1] / R[tt] - th           # NBUE 要求 <= 0
    lc = b[1:kmax-1]**2 - b[:kmax-2] * b[2:kmax]   # 对数凹要求 >= 0（k=2..kmax-1）
    lc_rel = lc / np.maximum(b[1:kmax-1]**2, 1e-300)
    return dict(B=B, q=q, eps=eps, mu=mu, Gamma=q / eps**2, q_minus_eps2=q - eps**2, ident_rhs=ident,
                W=W, defect_s1=float(p[0] - 1 / mu) if p.size else 0.0,
                nbue_max=float(nbue_ratio.max()) if tt.size else float('nan'),
                nbue_argmax=int(tt[nbue_ratio.argmax()]) if tt.size else -1,
                lc_min_rel=float(lc_rel.min()) if lc_rel.size else float('nan'),
                lc_viol_count=int(np.sum(lc_rel < -1e-9)), kmax=kmax,
                stoploss_max=float(np.max((R[tt] - RG[tt]) / RG[tt])) if tt.size else float('nan'))

def follow(m, r0, b, snaps, cK=15, split=0):
    out = {}; K_init = b.size
    for n in range(max(snaps) + 1):
        Kt = max(64, K_init + int(cK * (n + 10)), b.size)
        if Kt > b.size: b = np.concatenate([b, np.zeros(Kt - b.size)])
        if n in snaps: out[n] = shape_stats(m, r0, b)
        r0, b, _, _ = dn.step(m, r0, b, split)
    return out

cases = []
m, r0, b, _ = dn.init_case('dd2'); cases.append(('m=2,{0,2}', m, r0, b, 0))
m, r0, b, _ = dn.init_case('tp3'); cases.append(('m=3,{0,2}', m, r0, b, 0))
m, r0, b, _ = dn.init_case('tp', mm=5, aa=2); cases.append(('m=5,{0,2}', m, r0, b, 0))
m, r0, b, _ = dn.init_case('geo2'); cases.append(('m=2,geometric', m, r0, b, 0))
sh = np.zeros(9); sh[[1, 3, 6, 8]] = np.array([0.25, 0.25, 0.25, 0.25]) * 3.0**np.array([2, 4, 7, 9]); r0x, bx = q1.critical_from_shape(3, sh)
cases.append(('m=3,fin{2,4,7,9}', 3, r0x, bx, 0))
for a in [4.5, 6.0]:
    k = np.arange(1, 20001, dtype=np.float64); r0h, bh = q1.critical_from_shape(2, k**(-a)); cases.append((f'm=2,poly α={a}', 2, r0h, bh, 64))
snaps = [5, 20, 50, 200, 1000]
res = {}
for name, m, r0, b, split in cases:
    o = follow(m, r0, b.copy(), set(snaps), cK=20 if split else 15, split=split); res[name] = {str(k): v for k, v in o.items()}
    for n in snaps:
        v = o[n]
        print(f"{name:18s} n={n:5d} Γ={v['Gamma']:.5f} q-ε²={v['q_minus_eps2']:+.3e} 恒等式右边={v['ident_rhs']:+.3e} | "
              f"p1-1/μ={v['defect_s1']:+.2e} NBUE: max[R(t+1)/R(t)-θ]={v['nbue_max']:+.2e}(t={v['nbue_argmax']}) "
              f"max(R/R_G-1)={v['stoploss_max']:+.2e} | 对数凹违反数={v['lc_viol_count']} (min rel {v['lc_min_rel']:+.1e}) kmax={v['kmax']}", flush=True)
json.dump(res, open('08-shape_check_out.json', 'w'), indent=1, ensure_ascii=False)

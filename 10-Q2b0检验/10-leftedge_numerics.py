#!/usr/bin/env python3
"""10-leftedge_numerics.py —— (Q2b-0′) 左端缺陷的数值检验（2026-11-26，纽约时间）

记 b_n(k)=m^k P(X_n=k)，B=Σb，p=b/B（归一化倾斜体部），mu=Σ k p_k，a=1/mu，
g_k=a(1-a)^{k-1}（同均值几何分布），delta_k=p_k-g_k，u=mu*delta_1（相对左端缺陷）。

(A) 沿轨道：mu^2 delta_k（k=1..6）与预测 e=-5(m+1)/(24(m-1))；
    mu^3(delta_k-delta_1) 与预测 (k-1)*13(m+1)/(16(m-1))（10-leftedge_sympy 的 a^3 项）。
(B) 均值增量：mu_{n+1}-mu_n-1/2-u_n 与 a_n[(m+1)/(12(m-1))+u_n+u_n^2] 比较（精确公式的展开）。
(C) 扰动的传递（m=2）：在 n0 时刻对倾斜体部做保持归一化、均值与临界性的扰动，
    跟踪左端量 mu^2 delta_1 的差，看扰动是否、何时、以多大幅度到达左端。

依赖：../02-数值实验/dr_numerics.py（step、init_case），../07-猜想Q检验/07-q1_runs.py（critical_from_shape）。
运行：python3 10-leftedge_numerics.py > 10-leftedge_numerics_out.txt
"""
import os as _os, sys as _sys, math, importlib.util
import numpy as np

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_cands_dn = [_os.path.join(_HERE, '..', '02-数值实验'), '/home/claude/dr_num']
_cands_q1 = [_os.path.join(_HERE, '..', '07-猜想Q检验', '07-q1_runs.py'), '/home/claude/dr_q1/07-q1_runs.py']
for d in _cands_dn:
    if _os.path.exists(_os.path.join(d, 'dr_numerics.py')):
        _sys.path.insert(0, d); break
import dr_numerics as dn
_q1p = next(p for p in _cands_q1 if _os.path.exists(p))
spec = importlib.util.spec_from_file_location('q1', _q1p); q1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(q1)

KMAX_EDGE = 8


def left_stats(m, r0, b):
    k = np.arange(1, b.size + 1, dtype=np.float64)
    B = float(b.sum()); p = b / B
    mu = float(np.dot(k, p)); a = 1.0 / mu
    kk = np.arange(1, KMAX_EDGE + 1)
    g = a * (1.0 - a) ** (kk - 1)
    delta = p[:KMAX_EDGE] - g
    L = min(b.size, 1100 if m == 2 else 700)
    q = float(np.sum(np.exp(-k[:L] * math.log(m)) * b[:L])); eps = B - q
    return dict(mu=mu, a=a, delta=delta, u=mu * delta[0], Gamma=q / eps**2, eps=eps, q=q)


def grow(b, K):
    return np.concatenate([b, np.zeros(K - b.size)]) if K > b.size else b


def run(m, r0, b, nmax, snaps, cK, split, hook=None):
    K_init = b.size; out = {}; prev = None; incs = []
    for n in range(nmax + 1):
        b = grow(b, max(64, K_init + int(cK * (n + 10)), b.size))
        st = left_stats(m, r0, b)
        if prev is not None:
            incs.append((n - 1, prev, st['mu'] - prev['mu']))
        prev = st
        if n in snaps:
            out[n] = st
        if hook is not None:
            hook(n, r0, b, st)
        if n == nmax:
            break
        r0, b, _, _ = dn.step(m, r0, b, split)
    return out, incs


def pred(m):
    e = -5.0 * (m + 1) / (24.0 * (m - 1))
    slope = 13.0 * (m + 1) / (16.0 * (m - 1))
    return e, slope


cases = []
m_, r0_, b_, _ = dn.init_case('dd2'); cases.append(('m=2,{0,2}', m_, r0_, b_, 0, 20))
m_, r0_, b_, _ = dn.init_case('geo2'); cases.append(('m=2,geometric', m_, r0_, b_, 0, 20))
kk_ = np.arange(1, 20001, dtype=np.float64); r0h, bh = q1.critical_from_shape(2, kk_**(-6.0)); cases.append(('m=2,poly α=6', 2, r0h, bh, 64, 25))
m_, r0_, b_, _ = dn.init_case('tp3'); cases.append(('m=3,{0,2}', m_, r0_, b_, 0, 20))
sh = np.zeros(9); sh[[1, 3, 6, 8]] = np.array([0.25, 0.25, 0.25, 0.25]) * 3.0**np.array([2, 4, 7, 9])
r0x, bx = q1.critical_from_shape(3, sh); cases.append(('m=3,fin{2,4,7,9}', 3, r0x, bx, 0, 20))
m_, r0_, b_, _ = dn.init_case('tp', mm=5, aa=2); cases.append(('m=5,{0,2}', m_, r0_, b_, 0, 20))

snaps = [50, 100, 200, 500, 1000, 2000]
print("== (A) 左端缺陷 ==", flush=True)
for name, m, r0, b, split, cK in cases:
    e, slope = pred(m)
    out, incs = run(m, r0, b.copy(), max(snaps), set(snaps), cK, split)
    print(f"\n{name}：预测 e={e:+.5f}，mu^3(delta_k-delta_1) 的斜率={slope:.5f}", flush=True)
    for n in snaps:
        st = out[n]; mu = st['mu']; d = st['delta']
        s2 = " ".join(f"{mu**2 * d[j]:+.4f}" for j in range(6))
        s3 = " ".join(f"{mu**3 * (d[j] - d[0]) / j:+.4f}" for j in range(1, 6))
        print(f"  n={n:5d} mu={mu:9.3f} | mu^2 delta_k(k=1..6): {s2} | mu^3(delta_k-delta_1)/(k-1)(k=2..6): {s3} | n(Γ-1)={n * (st['Gamma'] - 1):+.4f}", flush=True)
    # (B) 均值增量
    print("  (B) 均值增量：n, [mu_{n+1}-mu_n-1/2-u_n], a_n[(m+1)/(12(m-1))+u_n+u_n^2], 差/a_n^2", flush=True)
    for (n, st, inc) in incs:
        if n in (50, 200, 1000, 1999):
            a = st['a']; u = st['u']
            lhs = inc - 0.5 - u; rhs = a * ((m + 1) / (12.0 * (m - 1)) + u + u * u)
            print(f"     n={n:5d}: {lhs:+.6e}  {rhs:+.6e}  {(lhs - rhs) / a**2:+.4f}", flush=True)


# ---------------------------------------------------------------- (C) 扰动的传递（m=2）
print("\n== (C) 扰动的传递（m=2，{0,2}，n0=200） ==", flush=True)
m = 2; r0, b, _ = dn.init_case('dd2')[1:]
n0 = 200; cK = 20
# 先走到 n0
K_init = b.size
for n in range(n0):
    b = grow(b, max(64, K_init + int(cK * (n + 10)), b.size)); r0, b, _, _ = dn.step(m, r0, b, 0)
b = grow(b, max(64, K_init + int(cK * (n0 + 10)), b.size))
B0 = float(b.sum()); p0 = b / B0; k = np.arange(1, b.size + 1, dtype=np.float64); mu0 = float(np.dot(k, p0))
kk = k


def critical_state(p, m):
    """给定归一化倾斜体部 p（下标 0 <-> k=1），返回临界状态的 (r0, b)（命题 10(b)(ii)）。"""
    kk = np.arange(1, p.size + 1, dtype=np.float64)
    mu = float(np.dot(kk, p)); L = min(p.size, 1100)
    s = float(np.sum(np.exp(-kk[:L] * math.log(m)) * p[:L]))
    B = 1.0 / ((m - 1) * mu - 1.0 + s); r = ((m - 1) * mu - 1.0) / ((m - 1) * mu - 1.0 + s)
    return r, B * p


def run_from(p, nsteps):
    """从临界状态（倾斜体部 p）出发走 nsteps 步，返回 mu^2 delta_1 与 mu 的序列。"""
    r, bb = critical_state(p, m)
    o, _ = run(m, r, bb, nsteps, set(range(nsteps + 1)), cK, 0)
    return (np.array([o[j]['mu']**2 * o[j]['delta'][0] for j in range(nsteps + 1)]),
            np.array([o[j]['mu'] for j in range(nsteps + 1)]))


NST = 800
base_d, base_mu = run_from(p0, NST)
offs = [0, 1, 2, 3, 4, 5, 6, 10, 30, 55, 58, 59, 60, 61, 62, 63, 65, 70, 100, 150, 205, 207, 208, 209, 210, 211, 212, 215, 220, 300, 500, 800]
print(f"n0={n0}，mu0={mu0:.3f}。表中是 n-n0 与 [扰动后 - 未扰动] 的 mu^2 delta_1，除以相对扰动幅度 1e-3。", flush=True)
# (C1) 局部三阶差分扰动：在 k=K0..K0+3 上加 c*(1,-3,3,-1)，c=1e-3*p_{K0}；它自动保持总质量、均值（与二阶矩）
for K0 in (2, 60, 210):
    q = p0.copy(); c = 1e-3 * p0[K0 - 1]
    q[K0 - 1:K0 + 3] += c * np.array([1.0, -3.0, 3.0, -1.0])
    d, _ = run_from(q, NST)
    resp = (d - base_d) / 1e-3
    print(f"  局部扰动 K0={K0}：" + "  ".join(f"{j}:{resp[j]:+.2e}" for j in offs), flush=True)
# (C2) 光滑的“振幅”扰动：phi(y)=1-2y+y^2/2（y=k/mu0，Laguerre L_2），再减去 alpha+beta*k 使总质量、均值不变
y = kk / mu0
phi = 1.0 - 2.0 * y + 0.5 * y * y
A = np.array([[np.sum(p0), np.sum(kk * p0)], [np.sum(kk * p0), np.sum(kk * kk * p0)]])
al, be = np.linalg.solve(A, np.array([np.sum(p0 * phi), np.sum(kk * p0 * phi)]))
phi = phi - al - be * kk
q = p0 * (1.0 + 1e-3 * phi)
print(f"  （光滑扰动的修正系数 alpha={al:+.3e}，beta={be:+.3e}；q 的最小值相对 max p：{q.min() / p0.max():+.1e}）", flush=True)
d, mus = run_from(q, NST)
resp = (d - base_d) / 1e-3
print("  光滑扰动 L_2：" + "  ".join(f"{j}:{resp[j]:+.2e}" for j in offs), flush=True)
print("  光滑扰动 L_2 的衰减：n-n0、mu_n/mu0、响应、响应×(mu_n/mu0)^2", flush=True)
for j in (0, 50, 100, 200, 400, 800):
    rr = base_mu[j] / mu0
    print(f"     {j:4d}  {rr:7.3f}  {resp[j]:+.4e}  {resp[j] * rr**2:+.4e}", flush=True)

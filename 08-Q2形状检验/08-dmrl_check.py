"""(Q2) 补充：DMRL（平均剩余寿命 e(t)=E[X̃-t | X̃>t] 关于 t 不增）是否沿轨道最终成立；只在可靠范围（P(X̃>t) > 1e-12）内检查。"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_HERE, '..', '02-数值实验'))       # dr_numerics.py
_Q1 = _os.path.join(_HERE, '..', '07-猜想Q检验', '07-q1_runs.py')       # critical_from_shape()

import sys, math, numpy as np
import dr_numerics as dn
import importlib.util
spec = importlib.util.spec_from_file_location('q1', _Q1); q1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(q1)
def dmrl(b):
    p = b / b.sum(); T = np.cumsum(p[::-1])[::-1]; R = np.cumsum(T[::-1])[::-1]
    # P(X̃ > t) = T[t]（T[j-1]=P(X̃>=j) ⇒ P(X̃>t)=P(X̃>=t+1)=T[t]）；e(t) = R[t]/T[t]
    good = np.where(T > 1e-12)[0]; tmax = int(good[-1]) if good.size else 0
    e = R[:tmax] / T[:tmax]; d = np.diff(e)
    return float(d.max()), int(d.argmax()), tmax, float(e[0])
cases = []
m, r0, b, _ = dn.init_case('dd2'); cases.append(('m=2,{0,2}', m, r0, b, 0))
m, r0, b, _ = dn.init_case('tp3'); cases.append(('m=3,{0,2}', m, r0, b, 0))
m, r0, b, _ = dn.init_case('geo2'); cases.append(('m=2,geometric', m, r0, b, 0))
sh = np.zeros(9); sh[[1, 3, 6, 8]] = 0.25 * 3.0**np.array([2, 4, 7, 9]); r0x, bx = q1.critical_from_shape(3, sh); cases.append(('m=3,fin{2,4,7,9}', 3, r0x, bx, 0))
k = np.arange(1, 20001, dtype=np.float64); r0h, bh = q1.critical_from_shape(2, k**(-6.0)); cases.append(('m=2,poly α=6', 2, r0h, bh, 64))
snaps = {20, 200, 1000}
for name, m, r0, b, split in cases:
    K_init = b.size; cK = 20 if split else 15
    for n in range(max(snaps) + 1):
        Kt = max(64, K_init + int(cK * (n + 10)), b.size)
        if Kt > b.size: b = np.concatenate([b, np.zeros(Kt - b.size)])
        if n in snaps:
            dmax, at, tmax, e0 = dmrl(b)
            print(f'{name:18s} n={n:5d}  max_t [e(t+1)-e(t)] = {dmax:+.3e} (t={at}, 检查到 t={tmax})，e(0)=μ={e0:.2f}', flush=True)
        r0, b, _, _ = dn.step(m, r0, b, split)

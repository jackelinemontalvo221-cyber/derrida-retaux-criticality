#!/usr/bin/env python3
"""09-prop10_check.py —— 命题 10 的核对（(Q2c)，2026-11-26，纽约时间）

命题 10(b)：对 m>=2、mu>=2，取倾斜体部
    P(X~=2)=1/(mu-1)；在 X~>=3 上，X~-2 服从 {1,2,...} 上均值 mu-1 的几何分布。
它是 DMRL；以它为倾斜体部的临界状态唯一存在；下一代倾斜体部满足 p_1' > 1/mu'，
因而不是 HNBUE（也不是 NBUE、DMRL）。

三部分核对：
(1) 符号部分：P_m(x)=m x^2[(1+x)^m+m-1]-(1-(m-2)x)((1+x)^m-1)^2，m=2..40。
    检查最低次是 4、x^4 系数等于 m^2(m-1)(5m-7)/12，以及 P_m/x^4 在 [0,oo) 上没有实根
    （sympy 的精确实根计数）。
(2) 精确有理数：用 x=1/((m-1)mu-1) 的公式算 d_1'=p_1'-1/mu'；同时从 X 的分布
    直接算出 B/r，核对它等于 x。
(3) 精确有理数，不用引理 9 的表示：有限支撑的 DMRL 例子（几何尾截断在 L，取
    b=1/EU，于是 mu=1+EU、b=1/(mu-1)）。直接用 DR 递推
    X'=(X^(1)+...+X^(m)-1)^+ 算下一代，检查：输入 DMRL、临界；输出 R'(2)>R'_G(2)，
    且 d_1' 与 (2) 的公式值完全相等。

运行：python3 09-prop10_check.py > 09-prop10_check_out.txt
"""
from fractions import Fraction as F
from math import comb

import sympy as sp


def out(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- (1)
out("== (1) P_m(x) 的展开与实根计数 ==")
x = sp.symbols('x')
assert sp.Poly(x - 1, x).count_roots(0, None) == 1      # 确认 count_roots(0, None) 指 [0, oo)
assert sp.Poly(x + 1, x).count_roots(0, None) == 0
all_ok = True
for m in range(2, 41):
    y = (1 + x) ** m
    P = sp.Poly(sp.expand(m * x**2 * (y + m - 1) - (1 - (m - 2) * x) * (y - 1) ** 2), x)
    c = P.all_coeffs()[::-1]                                # c[i] 是 x^i 的系数
    low = next(i for i, ci in enumerate(c) if ci != 0)
    neg = [i for i, ci in enumerate(c) if ci < 0]
    Q = sp.Poly(sp.cancel(P.as_expr() / x**low), x)
    nroots = Q.count_roots(0, None)
    pred = sp.Rational(m * m * (m - 1) * (5 * m - 7), 12)
    ok = (low == 4) and (c[4] == pred) and (nroots == 0) and (Q.eval(0) > 0)
    all_ok = all_ok and ok
    if m <= 6 or not ok:
        out(f"m={m}: 最低次={low}，x^4 系数={c[4]}（预测 {pred}），负系数的次数={neg[:8]}{'…' if len(neg) > 8 else ''}，"
            f"P/x^4 在 [0,oo) 的实根数={nroots}")
    elif m in (10, 20, 40):
        out(f"m={m}: 最低次={low}，x^4 系数={c[4]}（预测 {pred}），负系数个数={len(neg)}，P/x^4 在 [0,oo) 的实根数={nroots}")
out(f"m=2..40 全部满足（最低次 4、首项系数如预测、P/x^4 在 [0,oo) 上无实根）：{all_ok}")

# 系数的闭式：n>=3 时 a_n = m C(m,n-2) - C(2m,n) + 2C(m,n) + (m-2)C(2m,n-1) - 2(m-2)C(m,n-1)
def a_closed(m, n):
    C = lambda a, k: comb(a, k) if 0 <= k <= a else 0
    return m * C(m, n - 2) - C(2 * m, n) + 2 * C(m, n) + (m - 2) * C(2 * m, n - 1) - 2 * (m - 2) * C(m, n - 1)
ok_closed = True
for m in range(2, 41):
    y = (1 + x) ** m
    c = sp.Poly(sp.expand(m * x**2 * (y + m - 1) - (1 - (m - 2) * x) * (y - 1) ** 2), x).all_coeffs()[::-1]
    c = c + [0] * (2 * m + 3 - len(c))
    ok_closed &= all(c[n] == a_closed(m, n) for n in range(3, 2 * m + 2)) and c[0] == c[1] == c[2] == 0
out(f"系数闭式 a_n（n>=3）与 sympy 展开一致、且 a_0=a_1=a_2=0（m=2..40）：{ok_closed}")
out("m=2 的展开：", sp.factor(sp.expand(2 * x**2 * ((1 + x)**2 + 1) - ((1 + x)**2 - 1) ** 2)))
out("m=3 的展开：", sp.expand(3 * x**2 * ((1 + x)**3 + 2) - (1 - x) * ((1 + x)**3 - 1) ** 2))


# ---------------------------------------------------------------- (2)
def left_edge(m, mu, p1, p2):
    """临界流形上一步之后的 d_1' = p_1' - 1/mu'（只用到 m, mu, p1, p2）。"""
    xx = F(1) / ((m - 1) * mu - 1)
    D = (1 + xx) ** m - 1
    w = [F(comb(m, j)) * xx**j / D for j in range(1, m + 1)]
    EJ = sum(j * w[j - 1] for j in range(1, m + 1))
    PS_ge2 = 1 - w[0] * p1
    PS_eq2 = w[0] * p2 + w[1] * p1 * p1
    mu_new = (mu * EJ - 1) / PS_ge2
    p1_new = PS_eq2 / PS_ge2
    return p1_new - 1 / mu_new, p1_new, mu_new, xx


out("\n== (2) 精确：d_1' 的公式值（p_1=0，p_2=1/(mu-1)） ==")
for m in (2, 3, 4, 5, 8):
    for mu in (F(2), F(5, 2), F(3), F(10), F(100), F(1000)):
        b = 1 / (mu - 1)
        d1n, p1n, mun, xx = left_edge(m, mu, F(0), b)
        nu = mu - 1                                          # 几何部分的均值
        s = (b + (1 - b) / ((m - 1) * nu + 1)) / F(m) ** 2   # s = E m^{-X~}
        B = 1 / ((m - 1) * mu - 1 + s)
        r = 1 - B * s
        assert r > 0 and B / r == xx, (m, mu)
        assert d1n > 0, (m, mu)
        out(f"m={m} mu={str(mu):>5s}: d_1'={float(d1n):+.6e}  mu'*d_1'={float(mun * d1n):+.4e}  （B/r=x 核对通过）")
out("以上全部 d_1' > 0。")


# ---------------------------------------------------------------- (3)
def conv(a, b):
    res = [F(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    return res


def stoploss(p):
    """p[k]=P(Y=k)（k=0..K）；返回 R[t]=E(Y-t)^+，t=0..K。"""
    K = len(p) - 1
    return [sum((k - t) * p[k] for k in range(t + 1, K + 1)) for t in range(K + 1)]


def check_example(m, theta, L):
    # U 在 {1..L} 上，P(U=u) ∝ theta^(u-1)
    wu = [theta ** (u - 1) for u in range(1, L + 1)]
    Z = sum(wu)
    pu = [w / Z for w in wu]
    EU = sum(u * pu[u - 1] for u in range(1, L + 1))
    b = 1 / EU
    K = L + 2
    p = [F(0)] * (K + 1)                                     # 倾斜体部 X~，下标即取值
    p[2] = b
    for u in range(1, L + 1):
        p[2 + u] += (1 - b) * pu[u - 1]
    assert sum(p) == 1
    mu = sum(k * p[k] for k in range(K + 1))
    assert mu == 1 + EU and b == 1 / (mu - 1)
    # 输入 DMRL：e(t)=R(t)/P(X~>t) 不增
    R = stoploss(p)
    tail = [sum(p[k] for k in range(t + 1, K + 1)) for t in range(K + 1)]
    e = [R[t] / tail[t] for t in range(K) if tail[t] > 0]
    dmrl = all(e[i + 1] <= e[i] for i in range(len(e) - 1))
    # 临界状态 X
    s = sum(p[k] / F(m) ** k for k in range(1, K + 1))
    B = 1 / ((m - 1) * mu - 1 + s)
    r = 1 - B * s
    X = [r] + [B * p[k] / F(m) ** k for k in range(1, K + 1)]
    assert sum(X) == 1 and r > 0
    crit = (m - 1) * sum(k * F(m) ** k * X[k] for k in range(K + 1)) - sum(F(m) ** k * X[k] for k in range(K + 1))
    # DR 递推：X' = (X^(1)+...+X^(m)-1)^+
    Ssum = X
    for _ in range(m - 1):
        Ssum = conv(Ssum, X)
    Xn = [Ssum[0] + Ssum[1]] + Ssum[2:]                      # Xn[k]=P(X'=k)
    assert sum(Xn) == 1
    crit_n = (m - 1) * sum(k * F(m) ** k * Xn[k] for k in range(len(Xn))) - sum(F(m) ** k * Xn[k] for k in range(len(Xn)))
    bt = [F(0)] + [F(m) ** k * Xn[k] for k in range(1, len(Xn))]
    Bn = sum(bt)
    pn = [v / Bn for v in bt]
    mun = sum(k * pn[k] for k in range(len(pn)))
    Rn = stoploss(pn)
    RG2 = mun - 2 + 1 / mun                                  # R_G(2)=mu θ^2
    d1_direct = pn[1] - 1 / mun
    d1_formula = left_edge(m, mu, F(0), b)[0]
    # 引理 8 的符号（仅供参考）：q'-eps'^2
    qn = 1 - Xn[0]
    epsn = sum(F(m) ** k * Xn[k] for k in range(len(Xn))) - 1
    q0 = 1 - X[0]
    eps0 = sum(F(m) ** k * X[k] for k in range(K + 1)) - 1
    out(f"m={m} theta={theta} L={L}: mu={float(mu):.4f}，输入 DMRL={dmrl}，输入临界={crit == 0}，输出临界={crit_n == 0}；"
        f"R'(2)-R'_G(2)={float(Rn[2] - RG2):+.4e}（>0：{Rn[2] > RG2}）；d_1' 直接={float(d1_direct):+.4e}，"
        f"与公式相等={d1_direct == d1_formula}；q-eps^2={float(q0 - eps0**2):+.3e} → q'-eps'^2={float(qn - epsn**2):+.3e}")
    return dmrl and crit == 0 and crit_n == 0 and Rn[2] > RG2 and d1_direct == d1_formula


out("\n== (3) 精确：有限支撑 DMRL 例子，直接用 DR 递推 ==")
ok3 = True
ok3 &= check_example(2, F(1), 1)            # L=1：X~=δ_2（mu=2）
for m in (2, 3, 4):
    for theta, L in ((F(1, 2), 12), (F(4, 5), 30)):
        ok3 &= check_example(m, theta, L)
out(f"(3) 全部通过：{ok3}")

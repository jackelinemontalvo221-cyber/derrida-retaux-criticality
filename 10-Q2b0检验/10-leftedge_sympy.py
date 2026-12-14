#!/usr/bin/env python3
"""10-leftedge_sympy.py —— (Q2b-0′) 左端的形式展开（2026-11-26，纽约时间）

记号同命题 10：临界流形上 a=1/mu，x=B/r=1/((m-1)mu-1)=a/(M-a)，M=m-1；
权重 w_j = C(m,j) x^j / ((1+x)^m-1)；倾斜体部一步：
    p'_k = [ w_1 p_{k+1} + w_2 (p*p)_{k+1} + w_3 (p*p*p)_{k+1} + ... ] / (1 - w_1 p_1),
    mu'  = (mu E J - 1) / (1 - w_1 p_1)                         （命题 10(a)，精确）。

准静态拟设（形式的，这一步没有证明）：左端分布是 a 的幂级数，
    p_k(a) = a(1-a)^{k-1} + e a^2 + f_k a^3 + O(a^4)，
并且下一代就是把 a 换成 a'=1/mu'。本脚本：
 (1) 验证 a^2 阶的左端方程对任意常数 e 自动成立（e_k 必须与 k 无关，且 e 不被左端方程确定）；
 (2) 算出 a^3 阶的方程 f_k - f_{k+1} = Q(k)，给出 delta_k - delta_1 的 a^3 项；
 (3) 展开精确的均值增量：mu'-mu = 1/2 + u + a*(...) + ...，其中 u = mu*d_1 = mu p_1 - 1；
 (4) 由 mu_n = n/2 - (beta/2) log n + O(1)（N1）推出 e 与 beta 的关系，代入 04 的 beta_m；
 (5) 由引理 8 的恒等式与 (1)，推出 n(Gamma_n - 1) -> 2e，与 06 的 g_1 公式对照。

运行：python3 10-leftedge_sympy.py > 10-leftedge_sympy_out.txt
"""
import sympy as sp

a, k, e, f1 = sp.symbols('a k e f_1')
m = sp.symbols('m', positive=True)
M = m - 1
ORDER = 4                                    # 展开到 a^3（余项 O(a^4)）


def ser(expr, n=ORDER):
    return sp.series(expr, a, 0, n).removeO()


def coeff(expr, j):
    return sp.simplify(sp.expand(expr).coeff(a, j))


x = a / (M - a)
# N(t) = ((1+t)^m - 1)/(m t) = sum_{j>=1} C(M, j-1)/j * t^(j-1)；只需要到 t^3
t = sp.symbols('t')
N = lambda tt: 1 + M / 2 * tt + M * (M - 1) / 6 * tt**2 + M * (M - 1) * (M - 2) / 24 * tt**3
w1 = ser(1 / N(x))
w2 = ser((M / 2) * x / N(x))
EJ = ser(1 + x * sp.diff(N(t), t).subs(t, x) / N(x))
mu = 1 / a

out_lines = []
def out(*s):
    line = " ".join(str(v) for v in s)
    print(line, flush=True); out_lines.append(line)

out("== 权重的展开 ==")
out("w_1 =", sp.factor(coeff(w1, 0)), "+", sp.factor(coeff(w1, 1)), "a +", sp.factor(coeff(w1, 2)), "a^2 + O(a^3)")
out("w_2 =", sp.factor(coeff(w2, 1)), "a +", sp.factor(coeff(w2, 2)), "a^2 + O(a^3)")
out("E J =", sp.factor(coeff(EJ, 0)), "+", sp.factor(coeff(EJ, 1)), "a +", sp.factor(coeff(EJ, 2)), "a^2 + O(a^3)")

# ---------------------------------------------------------------- (3) 均值增量（精确公式的展开）
u = sp.symbols('u')                          # u = mu*d_1，p_1 = (1+u) a
p1_gen = (1 + u) * a
mu_new = (mu * EJ - 1) / (1 - w1 * p1_gen)
inc = ser(sp.expand(mu_new - mu), 2)          # 到 a^1
out("\n== (3) 均值增量：mu'-mu（精确公式按 a 展开，u=mu d_1 视为 O(1)） ==")
out("a^0 项：", sp.factor(coeff(inc, 0)))
out("a^1 项：", sp.factor(coeff(inc, 1)))

# ---------------------------------------------------------------- 准静态拟设
def p_ans(j, aa):
    return aa * (1 - aa)**(j - 1) + e * aa**2 + sp.Function('f')(j) * aa**3

# a' 由精确公式给出：p_1 = a + e a^2 + f_1 a^3
p1 = a + e * a**2 + f1 * a**3
mu_new_ans = (mu * EJ - 1) / (1 - w1 * p1)
a_new = ser(1 / mu_new_ans)
out("\n== a' = 1/mu' 的展开（p_1 = a + e a^2 + f_1 a^3） ==")
gam = coeff(a_new, 3)
out("a' = a", sp.factor(coeff(a_new, 2)), "a^2 + gamma a^3 + O(a^4)，gamma =", sp.factor(gam))

# 左边：p_k(a')，右边：[w_1 p_{k+1} + w_2 (p*p)_{k+1}]/(1 - w_1 p_1)
# (p*p)_{k+1} = sum_{i=1}^{k} p_i p_{k+1-i} = k a^2 + O(a^3)；乘 w_2 = O(a) 后到 a^3 只需首项
f = sp.Function('f')
lhs = ser(sp.exp((k - 1) * sp.log(1 - a_new)) * a_new + e * a_new**2 + f(k) * a_new**3)
conv = k * a**2
rhs = ser((w1 * (a * sp.exp(k * sp.log(1 - a)) + e * a**2 + f(k + 1) * a**3) + w2 * conv) / (1 - w1 * p1))
diff = sp.expand(lhs - rhs)
out("\n== (1)(2) 左端方程 ==")
out("a^1 项（应为 0）：", sp.simplify(coeff(diff, 1)))
out("a^2 项（应为 0，对任意 e）：", sp.simplify(coeff(diff, 2)))
c3 = sp.simplify(coeff(diff, 3))
Q = sp.factor(sp.simplify(-(c3 - f(k) + f(k + 1))))    # c3 = f(k) - f(k+1) - Q(k)
out("a^3 项：f(k) - f(k+1) - Q(k) = 0，其中 Q(k) =", Q)
assert sp.simplify(c3 - (f(k) - f(k + 1) - Q)) == 0
j = sp.symbols('j', integer=True, positive=True)
Fk = sp.factor(sp.summation(Q.subs(k, j), (j, 1, k - 1)))
out("于是 f(k) = f_1 - sum_{j<k} Q(j)，sum_{j=1}^{k-1} Q(j) =", Fk)

# ---------------------------------------------------------------- (4) e 与 beta
beta = sp.symbols('beta')
# mu_{n+1}-mu_n = 1/2 + (1/4-gamma) a + O(a^2)，mu_n = n/2 + 2(1/4-gamma) log n + O(1)；N1 给出 mu_n = n/2 - (beta/2) log n + O(1)
e_of_beta = sp.solve(sp.Eq(2 * (sp.Rational(1, 4) - gam), -beta / 2), e)[0]
out("\n== (4) 由 N1 的对数项定出 e ==")
out("e =", sp.factor(e_of_beta))
beta_m = (m + 1) / (2 * (m - 1))
e_pred = sp.factor(e_of_beta.subs(beta, beta_m))
out("代入 04 的 beta_m=(m+1)/(2(m-1))：e =", e_pred, " 数值：",
    {mm: float(e_pred.subs(m, mm)) for mm in (2, 3, 4, 5)})

# ---------------------------------------------------------------- (5) 引理 8 + (1) => g_1 = 2e
# Sum_{s>=1} m^{-s} d_s，d_s = sum_{i<=s}(s+1-i) delta_i，delta_i = e a^2 + O(a^3) => e a^2 sum_s m^{-s} s(s+1)/2
sv = sp.symbols('s', integer=True, positive=True)
W = m**2 / (m - 1)**3                            # = sum_{s>=1} m^{-s} s(s+1)/2（m>1）
for mm in (2, 3, 7):                               # 用具体的 m 核对闭式
    assert sp.simplify(sp.summation(sv * (sv + 1) / 2 * sp.Integer(mm)**(-sv), (sv, 1, sp.oo)) - W.subs(m, mm)) == 0
out("\n== (5) 引理 8 ==")
out("sum_{s>=1} m^{-s} s(s+1)/2 =", sp.factor(W))
# Gamma-1 = (1+2eps+q)(B/eps^2)(1-1/m)^2 * e a^2 W；B ~ eps，a ~ (m-1) eps，eps ~ 2/((m-1)n)
eps_n = 2 / ((m - 1) * sp.symbols('n'))
g1_from_e = sp.factor(sp.limit(sp.symbols('n') * (1 / eps_n) * (1 - 1 / m)**2 * e * ((m - 1) * eps_n)**2 * W, sp.symbols('n'), sp.oo))
out("n(Gamma_n - 1) -> ", g1_from_e)
kap = (m - 1) / 2; g3 = (m - 1) * (m - 2) / 6
g1_06 = sp.factor(g3 / (2 * kap**2) - sp.Rational(1, 2) - beta / 2)
out("06 的 g_1 = gamma_3/(2 kappa^2) - 1/2 - beta/2 =", g1_06)
out("两式相减（代入 e(beta)）：", sp.simplify(g1_from_e.subs(e, e_of_beta) - g1_06), "（为 0 即对任意 beta 都一致）")

# ---------------------------------------------------------------- 预测表
out("\n== 预测：lim mu^2 delta_k = e（k 无关）；mu^3 (delta_k - delta_1) -> -sum_{j<k} Q(j) ==")
for mm in (2, 3, 5):
    ee = e_pred.subs(m, mm)
    vals = [float(-Fk.subs({m: mm, e: ee, k: kk})) for kk in range(1, 7)]
    out(f"m={mm}: e={float(ee):+.6f}；mu^3(delta_k-delta_1)，k=1..6：", ", ".join(f"{v:+.4f}" for v in vals))

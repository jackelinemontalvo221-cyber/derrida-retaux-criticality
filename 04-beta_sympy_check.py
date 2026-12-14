"""
04-β的微扰推导 的符号核验（sympy，一般 m）。
从精确的一步映射出发，重做 04 文件里的每一步展开，并检查：
  (1) 首阶：G = A0/(2+λ), A0 = 4/(m-1) 使 1/T^2 阶残差恒为 0；
  (2) 1/T^3 阶：读出源项 S(λ)，与 04 文件 §3 的闭式比较；
  (3) 2κG = 4/(2+λ)；L0[H_shift] = 2A0；齐次解 λ^4 e^λ/(2+λ)^2；
  (4) Taylor 系数 S_j, E_j (j<=4)，S_1 = 6 c1^2（临界性自动成立）；
  (5) j=4 可解性条件 => σ1 = -1/2 - c1，β = -σ1 = (m+1)/(2(m-1))；
  (6) 等价的积分形式：[μ^4]{ f(μ)(2+μ)^2 e^{-μ} } = 0 给出同一 σ1；常数强迫不共振；
  (7) 大 λ：S/λ -> A0(1/2+c1)，与外区准静态解的常数项 -A0(1/2+c1) 匹配。
这只核验代数/展开的正确性，不构成对渐近展开存在性的证明。
"""
import sympy as sp

lam, s, e, m, mu, p = sp.symbols('lambda s epsilon m mu p', positive=True)
H0, Hl, Hs, Bs, sig1 = sp.symbols('H0 H_l H_s B sigma1')
A0 = 4/(m - 1); c1 = 1/(m - 1)
kap = (m - 1)/2; gam3 = (m - 1)*(m - 2)/6
G = lambda x: A0/(2 + x)

# ---- 精确映射：Z' = e^p[(1+Z)^m - 1]/m - (m - e^p) A/(m-1)；(1+Z)^m 只需展开到 Z^3（Z^4 = O(e^4)）
def binom_part(Z):
    return Z + kap*Z**2 + gam3*Z**3
pp = lam*e                                   # p = λ/T, e = 1/T
Zt = e*G(lam) + e**2*H0                      # Z_n
e1 = e/(1 + e)                               # 1/(T+1)
# Z_{n+1}: λ' = p(T+1) = λ(1+e), s' = s + log(1+e)；H(λ', s') = H0 + e(λ H_l + H_s) + O(e^2)
Zt1 = e1*G(lam*(1 + e)) + e1**2*(H0 + e*(lam*Hl + Hs))
A = A0*e**2 + Bs*e**3
R = Zt1 - (sp.exp(pp)*binom_part(Zt) - (m - sp.exp(pp))*A/(m - 1))
Rser = sp.series(R, e, 0, 4).removeO()
R2 = sp.simplify(Rser.coeff(e, 2)); R3 = sp.expand(Rser.coeff(e, 3))
print('(1) 1/T^2 阶残差 =', R2)

# ---- (2) 读出 S： R3 = [λH_l + H_s - 2H] - [λH + 2κG H - B + S]
S_read = sp.simplify(lam*Hl + Hs - 2*H0 - lam*H0 - 2*kap*G(lam)*H0 + Bs - R3)
print('    S 中是否还含 H0,H_l,H_s,B：', [S_read.has(x) for x in (H0, Hl, Hs, Bs)])
S_closed = (A0*lam**2/(2*(2 + lam)) + 2*A0*lam/(2 + lam)**2 + gam3*A0**3/(2 + lam)**3
            + A0*lam/(m - 1) - A0*(3*lam**2 + 6*lam + 4)/(2 + lam)**3)
print('(2) S_read - S_closed =', sp.simplify(S_read - S_closed))

# ---- (3) 线性算子
print('(3) 2κG - 4/(2+λ) =', sp.simplify(2*kap*G(lam) - 4/(2 + lam)))
L0 = lambda h: sp.simplify(lam*sp.diff(h, lam) - (2 + lam + 4/(2 + lam))*h)
Hshift = sp.simplify(lam*sp.diff(G(lam), lam) - G(lam))
print('    H_shift =', sp.factor(Hshift), ';  L0[H_shift] - 2A0 =', sp.simplify(L0(Hshift) - 2*A0))
Hhom = lam**4*sp.exp(lam)/(2 + lam)**2
print('    L0[λ^4 e^λ/(2+λ)^2] =', sp.simplify(L0(Hhom)))

# ---- (4) Taylor 系数
def taylor(f, n=5):
    ser = sp.series(f, lam, 0, n).removeO()
    return [sp.simplify(ser.coeff(lam, j)) for j in range(n)]
Sj = taylor(S_closed); Ej = taylor(Hshift)
print('(4) S_j =', [sp.factor(x) for x in Sj])
print('    E_j =', [sp.factor(x) for x in Ej])
print('    S_1 - 6 c1^2 =', sp.simplify(Sj[1] - 6*c1**2))
print('    2+λ+4/(2+λ) 的 Taylor 系数:', taylor(2 + lam + 4/(2 + lam)))

# ---- (5) 逐阶求解 L0[H_p] = f = -B_p + S - σ1 H_shift，Taylor 递推，j=4 为可解性条件
Bp, h0 = sp.symbols('B_p h0')
f = [(-Bp if j == 0 else 0) + Sj[j] - sig1*Ej[j] for j in range(5)]
cL = taylor(2 + lam + 4/(2 + lam))           # 4, 0, 1/2, -1/4, 1/8
h = [sp.Symbol(f'h{j}') for j in range(5)]
eqs = [sp.Eq(j*h[j] - sum(cL[k]*h[j - k] for k in range(j + 1)), f[j]) for j in range(5)]
sol = sp.solve(eqs[:4], [Bp, h[1], h[2], h[3]], dict=True)[0]   # h0 自由（与 B_p 一一对应）
cond = sp.simplify((eqs[4].lhs - eqs[4].rhs).subs(sol))
print('(5) h1 =', sp.factor(sol[h[1]]), ' (应为 -2 c1^2 =', sp.factor(-2*c1**2), ')')
print('    j=4 可解性条件（h4 系数为 0）:', sp.factor(cond), '= 0；是否含 h0:', cond.has(h[0]))
s1 = sp.solve(cond, sig1)[0]
print('    σ1 =', sp.factor(s1), ';  β = -σ1 =', sp.factor(-s1), ';  β - (m+1)/(2(m-1)) =', sp.simplify(-s1 - (m + 1)/(2*(m - 1))))

# ---- (6) 积分形式：H_p = -H_hom ∫_λ^∞ f/(μ H_hom) dμ，λ^4 log λ 项系数 ∝ [μ^4]{ f(μ)(2+μ)^2 e^{-μ} }
w = (2 + mu)**2*sp.exp(-mu)
fmu = (S_closed - sig1*Hshift).subs(lam, mu)
res = sp.series(fmu*w, mu, 0, 5).removeO().coeff(mu, 4)
print('(6) [μ^4]{(2+μ)^2 e^{-μ}} =', sp.series(w, mu, 0, 5).removeO().coeff(mu, 4), '（常数强迫不共振）')
print('    积分形式给出 σ1 =', sp.factor(sp.solve(sp.simplify(res), sig1)[0]))

# ---- (7) 大 λ 与外区匹配
print('(7) lim S/λ =', sp.factor(sp.limit(S_closed/lam, lam, sp.oo)), ';  A0(1/2+c1) =', sp.factor(A0*(sp.Rational(1, 2) + c1)))
Z2 = (m - sp.exp(p))*A0/((m - 1)*(sp.exp(p) - 1))
print('    外区 Z2(p) 在 p->0 的展开:', sp.series(Z2, p, 0, 1).removeO().collect(p), ' -> 常数项 =', sp.factor(sp.series(Z2, p, 0, 1).removeO().coeff(p, 0)))
print('    G 的大 λ 展开 (前两项):', sp.series(G(lam), lam, sp.oo, 3))
for mv in [2, 3, 4, 5]:
    print(f'    m={mv}: β = {sp.nsimplify(-s1.subs(m, mv))} = {float(-s1.subs(m, mv)):.6f}')

# ---- (8) 一般参数：Z' = e^p[Z + κZ^2 + γ3 Z^3] - (1 - θ(e^p - 1)) A，A0 = 2/κ
#      （确定性 m 叉：κ=(m-1)/2, γ3=(m-1)(m-2)/6, θ=1/(m-1)；Li–Zhang 几何后代模型：κ=m-1, γ3=(m-1)^2, θ=1/(m-1)）
k_, g_, th_ = sp.symbols('kappa gamma3 theta', positive=True)
A0g = 2/k_
Gg = lambda x: A0g/(2 + x)
Ztg = e*Gg(lam) + e**2*H0
Zt1g = e1*Gg(lam*(1 + e)) + e1**2*(H0 + e*(lam*Hl + Hs))
Ag = A0g*e**2 + Bs*e**3
Rg = Zt1g - (sp.exp(pp)*(Ztg + k_*Ztg**2 + g_*Ztg**3) - (1 - th_*(sp.exp(pp) - 1))*Ag)
Rgs = sp.series(Rg, e, 0, 4).removeO()
print('(8) 一般参数：1/T^2 阶残差 =', sp.simplify(Rgs.coeff(e, 2)))
R3g = sp.expand(Rgs.coeff(e, 3))
Sg = sp.simplify(lam*Hl + Hs - 2*H0 - lam*H0 - 2*k_*Gg(lam)*H0 + Bs - R3g)
print('    S 中是否还含 H0,H_l,H_s,B：', [Sg.has(x) for x in (H0, Hl, Hs, Bs)], '；2κG - 4/(2+λ) =', sp.simplify(2*k_*Gg(lam) - 4/(2 + lam)))
Eg = sp.simplify(lam*sp.diff(Gg(lam), lam) - Gg(lam))
fg = sp.simplify(Sg - sig1*Eg)
resg = sp.series(fg.subs(lam, mu)*w, mu, 0, 5).removeO().coeff(mu, 4)
s1g = sp.solve(sp.simplify(resg), sig1)[0]
print('    σ1 =', sp.simplify(s1g), ';  β = -σ1 =', sp.simplify(-s1g))
print('    β - (17/6 - 7γ3/(2κ^2) - 4θ/3) =', sp.simplify(-s1g - (sp.Rational(17, 6) - 7*g_/(2*k_**2) - 4*th_/3)))
bdet = sp.simplify((-s1g).subs({k_: (m - 1)/2, g_: (m - 1)*(m - 2)/6, th_: 1/(m - 1)}))
bgeo = sp.simplify((-s1g).subs({k_: m - 1, g_: (m - 1)**2, th_: 1/(m - 1)}))
print('    确定性 m 叉：β =', sp.factor(bdet), ';  几何后代（Li–Zhang 模型）：β =', sp.factor(bgeo))

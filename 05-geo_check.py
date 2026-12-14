"""
05（E′）的核验：Li–Zhang [14] 几何后代模型的严格二阶渐近。
(1) sympy：由 [14] 式 (1.7) 推出 (z,w) 系统；近似守恒量 J、J2 的精确增量；σ；1/z 的展开；β'。
(2) 数值（mpmath）：反向迭代 (z,w) 系统得到临界轨道，检查 J_n/z_n^3、J2_n/z_n^4 有界，以及定理的渐近式。
"""
import sympy as sp, mpmath as mp
m, z, w, r, p = sp.symbols('m z w r p', positive=True)
b = m - 1
# ---- (1a) 从 (1.7) 推出 (z,w) 系统：z = m/b - 1/r（= m/(m-1) - E[Y|Y>=1]），w = (1-p)/r（= E Y）
r1 = r/(m - (m - 1)*p)
p1 = 1 - (1 - r1)*(1 - r1*p/r)
z_of = lambda rr: m/b - 1/rr
w_of = lambda rr, pp: (1 - pp)/rr
z0, w0 = z_of(r), w_of(r, p); z1, w1 = z_of(r1), w_of(r1, p1)
h = lambda x: (1 - b*x)/(1 - b*x/m)
print('(1a) z1 - (z0 - b w0) =', sp.simplify(z1 - (z0 - b*w0)), ';  w1 - w0 h(z1) =', sp.simplify(w1 - w0*h(z1)))
# 观测量：E m^Y - 1 = w/z；P(Y>=1) = w r；r = 1/(m/b - z)
EmY = p + (1 - p)*r*m/(1 - m*(1 - r))
print('     E(m^Y)-1 - w/z =', sp.simplify((EmY - 1) - w0/z0))
# ---- (1b) J = w - R z^2 的精确增量
R = b/(2*m); k0 = b**2/m
zp = z - b*w; wp = w*h(zp)
dJ = sp.simplify((wp - R*zp**2) - (w - R*z**2))
dJ_claim = (b*k0/2)*w**2 - (b*k0/m)*w*zp**2/(1 - b*zp/m)
print('(1b) ΔJ - 公式 =', sp.simplify(dJ - dJ_claim))
# ---- (1c) σ：J2 = w - R z^2 - σ z^3 的增量在 w = R z^2 + σ z^3 + τ z^4 上为 O(z^5)
sig, tau, t = sp.symbols('sigma tau t')
J2 = lambda zz, ww: ww - R*zz**2 - sig*zz**3
W = R*z**2 + sig*z**3 + tau*z**4
dJ2 = (J2(zp, wp) - J2(z, w)).subs(w, W)
ser = sp.series(dJ2.subs(z, t), t, 0, 6).removeO()
c4 = sp.simplify(ser.coeff(t, 4)); s_val = sp.solve(c4, sig)[0]
print('(1c) ΔJ2 的 z^4 系数 = 0  =>  σ =', sp.factor(s_val), '；z^0..z^3 系数:', [sp.simplify(ser.coeff(t, j)) for j in range(4)])
# ---- (1d) 1/z' - 1/z = α + (α^2 + bσ) z + O(z^2)，β' = -(α^2+bσ)/α^2
al = b**2/(2*m)
inc = sp.series((1/zp - 1/z).subs(w, R*z**2 + s_val*z**3).subs(z, t), t, 0, 2).removeO()
print('(1d) 1/z\'-1/z 的展开:', sp.factor(inc.coeff(t, 0)), '+', sp.factor(inc.coeff(t, 1)), '* z',
      '；α =', sp.factor(al), '；α^2+bσ =', sp.factor(al**2 + b*s_val))
beta = sp.factor(-(al**2 + b*s_val)/al**2)
print('     β\' =', beta, '；与 -2(m+1)/(3(m-1)) 之差 =', sp.simplify(beta + 2*(m + 1)/(3*(m - 1))))
print('     R*/α =', sp.simplify(R/al), '（ε_n ~ 1/(b n)）；(b/m)R/α^2 =', sp.simplify((b/m)*R/al**2), '（u_n ~ 2/(b^2 n^2)）；R/α^2 =', sp.simplify(R/al**2), '（E Y_n ~ 2m/(b^3 n^2)）')

# ---- (2) 数值：反向迭代 (z,w)
mp.mp.dps = 50
for mv in [2, 3, 5]:
    M = mp.mpf(mv); B = M - 1; Rs = B/(2*M); A = B**2/(2*M); S = B**2*(4 - B)/(12*M**2)
    hh = lambda x: (1 - B*x)/(1 - B*x/M)
    N0 = 300000; zz = 1/(A*N0); ww = Rs*zz**2
    Z = {N0: zz}; Wd = {N0: ww}
    for n in range(N0 - 1, 0, -1):
        ww = ww/hh(zz); zz = zz + B*ww          # 反向：w = w'/h(z')，z = z' + b w
        Z[n] = zz; Wd[n] = ww
    bp = -2*(M + 1)/(3*(M - 1))
    out = []
    for n in [1000, 10000, 30000]:
        zn, wn = Z[n], Wd[n]
        J1 = (wn - Rs*zn**2)/zn**3; J2v = (wn - Rs*zn**2 - S*zn**3)/zn**4
        Yn = 1/zn; Lc = (A**2 + B*S)/A
        out.append((n, float(J1), float(J2v), float(Yn - A*n - Lc*mp.log(n))))
    # 前向一步自检
    zf = Z[1000] - B*Wd[1000]; wf = Wd[1000]*hh(zf)
    print(f'(2) m={mv}: 前向一步残差 {float(abs(zf/Z[1001]-1)):.1e},{float(abs(wf/Wd[1001]-1)):.1e}；(n, J/z^3, J2/z^4, 1/z_n - αn - L log n):',
          [(a, round(c1, 6), round(c2, 4), round(c3, 6)) for a, c1, c2, c3 in out], f'；σ={float(S):.6f}')

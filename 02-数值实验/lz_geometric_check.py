"""
用 Li–Zhang (JSP 2025, arXiv:2411.13068) 的几何后代 DR 模型做独立检验。
他们的 (1.7)：r_{n+1} = r_n/(m-(m-1)p_n),  p_{n+1} = 1-(1-r_{n+1})(1-r_{n+1}p_n/r_n)。
改写成 x = r - (1-1/m), u = 1-p（无相消）：
  前向  x' = (x - (m-1)u r*)/(1+(m-1)u),  u' = (1 - m x') u/(1+(m-1)u)
  反向  u = u'/(1 - m x' - (m-1)u'),      x = x'(1+(m-1)u) + (m-1)u r*
临界轨道是反向迭代的吸引集，所以从 n=N0 的首阶渐近值出发反向迭代，即得（时间平移意义下）精确的临界轨道。
量：eps_n = E m^{Y_n} - 1 = (m-1)u/(m x)，q_n = P(Y_n>=1) = u，E Y_n = u/r。
"""
import math, sys, json
import mpmath as mp
mp.mp.dps = 40
def backward(m, N0):
    m = mp.mpf(m); rs = 1 - 1/m
    x = 2/(m*N0); u = 2/((m-1)**2*mp.mpf(N0)**2)
    X = {N0: x}; U = {N0: u}
    for n in range(N0-1, 0, -1):
        un = u/(1 - m*x - (m-1)*u)
        xn = x*(1 + (m-1)*un) + (m-1)*un*rs
        x, u = xn, un
        X[n] = x; U[n] = u
    return X, U
def fwd_check(m, X, U, n):   # 检查前向一步
    m = mp.mpf(m); rs = 1 - 1/m
    x1 = (X[n] - (m-1)*U[n]*rs)/(1 + (m-1)*U[n]); u1 = (1 - m*x1)*U[n]/(1 + (m-1)*U[n])
    return float(abs(x1/X[n+1]-1)), float(abs(u1/U[n+1]-1))
OUT = {}
for m in [2, 3, 4]:
    N0 = 400000
    OUT[m] = {}
    X, U = backward(m, N0)
    M = mp.mpf(m); rs = 1 - 1/M
    print(f'=== m={m}: 前向一步残差 at n=1000:', fwd_check(m, X, U, 1000))
    # 局部斜率：y(n) = n*(n*f_n/f_lead - 1)，s(n) = (y(2n)-y(n))/log 2 -> 对数系数（相对）
    def rel(n):
        x, u = X[n], U[n]; r = rs + x
        eps = (M-1)*u/(M*x)
        return dict(eps=n*eps*(M-1), q=n*n*u*(M-1)**2/2, EY=n*n*(u/r)*(M-1)**3/(2*M), x=n*x*M/2)
    for name in ['eps', 'q', 'EY', 'x']:
        sl = []
        for n in [1000, 4000, 16000, 32000]:
            y1 = n*(rel(n)[name]-1); y2 = 2*n*(rel(2*n)[name]-1)
            sl.append(float((y2-y1)/mp.log(2)))
        OUT[m][name] = dict(lead_ratio_32000=float(rel(32000)[name]), local_slopes=dict(zip(['1000','4000','16000','32000'], sl)))
        print(f'   {name:3s}: n*f/lead at n=32000 -> {float(rel(32000)[name]):.8f}; 局部斜率(对数系数, 相对) n=1000,4000,16000,32000: {[round(v,5) for v in sl]}')
    print(f'   我的预测 beta\' = -2(m+1)/(3(m-1)) = {-2*(m+1)/(3*(m-1)):.5f}；q、EY 应为 2beta\' = {-4*(m+1)/(3*(m-1)):.5f}；由 (1.7) 推出 x = r_n - r* 的相对系数也应为 beta\'')
    print(f'   LZ 印刷版: eps 相对系数 2(m+1)/(m-1) = {2*(m+1)/(m-1):.5f}; q 相对系数 4(m+1)/(3(m-1)) = {4*(m+1)/(3*(m-1)):.5f}; r_n: x 相对系数 -2(m+1)/(3(m-1)) = {-2*(m+1)/(3*(m-1)):.5f}')
OUT['prediction'] = {m: -2*(m+1)/(3*(m-1)) for m in [2, 3, 4]}
OUT['LZ_printed_rel_eps'] = {m: 2*(m+1)/(m-1) for m in [2, 3, 4]}
OUT['LZ_printed_rel_q'] = {m: 4*(m+1)/(3*(m-1)) for m in [2, 3, 4]}
OUT['LZ_printed_rel_x'] = {m: -2*(m+1)/(3*(m-1)) for m in [2, 3, 4]}
json.dump(OUT, open('results/lz_check.json', 'w'), indent=1)

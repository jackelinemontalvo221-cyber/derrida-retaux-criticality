"""被 make_report.py 调用：生成报告的 §7（(A2) 与 Li–Zhang 模型检验）。"""
import json, os
def section_A2(A):
    if not os.path.exists('results/summary_A2.json'):
        return
    S = json.load(open('results/summary_A2.json', encoding='utf-8'))
    LZ = json.load(open('results/lz_check.json')) if os.path.exists('results/lz_check.json') else None
    order = ['dd2_n20000_cK20', 'tp2a3_n10000', 'geo2_n10000', 'tp3_n10000_cK20', 'tp4_n10000', 'tp5_n10000']
    desc = {'dd2_n20000_cK20': '$m=2$，$X_0\\in\\{0,2\\}$', 'tp2a3_n10000': '$m=2$，$X_0\\in\\{0,3\\}$',
            'geo2_n10000': '$m=2$，几何型 $P(X_0=k)\\propto3^{-k}$', 'tp3_n10000_cK20': '$m=3$，$X_0\\in\\{0,2\\}$',
            'tp4_n10000': '$m=4$，$X_0\\in\\{0,2\\}$', 'tp5_n10000': '$m=5$，$X_0\\in\\{0,2\\}$'}
    A('## 7. (A2)：$\\beta_m$ 的检验与初值无关性（2026-11-25）')
    A('')
    A('**做法。** 求解器推广到一般的 $m$（$m\\ge4$ 时用 FFT 求倾斜数组的 $j$ 次卷积幂，$j=2,\\dots,m$）。新增两类初值：')
    A('')
    A('- 一般 $m$ 的临界两点分布 $X_0\\in\\{0,a\\}$，$P(X_0=a)=\\frac{1}{1+m^a((m-1)a-1)}$。本次用 $m=4,5$、$a=2$（$P(X_0=2)=\\frac1{81}$、$\\frac1{176}$），以及 $m=2$、$a=3$（$\\frac1{17}$）。')
    A('- $m=2$ 的几何型初值：$P(X_0=k)\\propto3^{-k}$（$k=1,\\dots,300$），再把 $P(X_0=0)$ 调到临界。')
    A('')
    mx = max(S[k]['max_abs_delta'] for k in order if k in S)
    ex = f'{mx:.0e}'; mant, ex2 = ex.split('e'); ex2 = int(ex2)
    A(f'验证（`validate_A2.py`，输出 `results/validate_A2_out.txt`）：$m=4,5$ 与直接卷积逐步对照到 $n=150$，相对差不超过 $10^{{-11}}$；各算例全程 $\\max_n\\lvert\\delta_n\\rvert$ 约为 ${mant}\\times10^{{{ex2}}}$ 或更小。')
    A('')
    A('**估计量。** 令 $y(n)=n\\big(\\frac{n\\varepsilon_n}{c}-1\\big)$。若 $\\frac{n\\varepsilon_n}c=1+\\beta\\frac{\\log n}n+\\frac an+\\cdots$，则局部斜率 $s(n)=\\frac{y(2n)-y(n)}{\\log2}=\\beta+O\\big(\\frac{\\log n}n\\big)$，不依赖拟合基。另用 6 项基 $C+\\frac an+b\\frac{\\log n}n+\\frac d{n^2}+e\\frac{\\log n}{n^2}+f\\frac{\\log^2n}{n^2}$ 从 $n=1000$ 拟合；以及 $n^2q_n$ 的局部斜率除以 2。')
    A('')
    A('| 算例 | $n_{\\max}$ | 局部斜率 $s(n)$ | 6 项拟合 | 由 $q_n$ | 预测 $\\frac{m+1}{2(m-1)}$ | 旧猜测 $\\frac3m$ |')
    A('|---|---|---|---|---|---|---|')
    for k in order:
        if k not in S: continue
        r = S[k]; ls = r['local_slope']; kk = max(ls, key=lambda t: int(t)); lq = r['local_slope_q_half'][kk]
        A(f"| {desc[k]} | {r['nmax']} | {ls[kk]:.4f}（$n={kk}$） | {r['ext_lo1000']['beta']:.4f} | {lq:.4f} | {r['beta_theory']:.4f} | {r['three_over_m']:.4f} |")
    A('')
    t5 = S['tp5_n10000']['tail_check']
    A('**结论（数值证据，不是证明）。**')
    A('')
    A('- 所有算例的局部斜率与 $\\beta_m=\\frac{m+1}{2(m-1)}$ 相差不超过 0.5%；6 项拟合参数多、较不稳定，偏差不超过 1.3%。$m=2$ 双点分布的局部斜率随 $n$ 单调爬向 1.5（$n=500$ 到 $10^4$：1.478、1.482、1.488、1.492、1.493），符合 $O(\\frac{\\log n}n)$ 的偏差。')
    A(f"- **$\\frac3m$ 被否定。** 以 $m=5$ 为例，$y(n)-\\frac34\\log n$ 在 $n=10^3,3\\times10^3,10^4$ 处为 {t5['1000']:.4f}、{t5['3000']:.4f}、{t5['10000']:.4f}，一个数量级内只漂移约 0.002；若 $\\beta_5=\\frac35$，应漂移 $0.15\\log10\\approx0.35$（图 8）。")
    a2 = [S[k]['tail_check'][str(S[k]['nmax'])] for k in ['dd2_n20000_cK20', 'tp2a3_n10000', 'geo2_n10000']]
    A(f"- **与初值无关。** $m=2$ 的三种初值给出相同的 $\\beta$（相差不超过 0.5%），而 $\\frac1n$ 项的系数 $a\\approx y(n)-\\beta\\log n$ 明显依赖初值（约 {a2[0]:.2f}、{a2[1]:.2f}、{a2[2]:.2f}）。这与 `04-β的微扰推导.md` 的图像一致：$a$ 含时间平移 $t_0$，不普适；$\\beta$ 普适。")
    A('- $n^2q_n$、$n^2E(X_n)$ 的对数系数在 $m=4,5$ 也约为 $2\\beta_m$（表中“由 $q_n$”一列已除以 2）。')
    A(f"- 条件分布到几何分布的全变差：$n\\cdot\\mathrm{{TV}}\\to\\frac2m$（$m=4$：{S['tp4_n10000']['n_tv_end']:.4f}；$m=5$：{S['tp5_n10000']['n_tv_end']:.4f}），与 $\\sum_{{k\\ge1}}(m-1)m^{{-k}}\\big\\lvert k-\\frac m{{m-1}}\\big\\rvert=\\frac2m$ 一致（我的计算）。")
    A('')
    A('![beta vs m](figs/fig7_beta_vs_m.png)')
    A('')
    A('![flatness](figs/fig8_beta_flatness.png)')
    A('')
    if LZ:
        A('### 7.1 独立检验：Li–Zhang 几何后代模型（[14]）')
        A('')
        A('[14]（JSP 2025，arXiv:2411.13068 v3）研究后代数为均值 $m$ 的几何分布的推广 DR 模型。几何型边缘分布 $G(r_n,p_n)$ 在递推下保持（[14] 式 (1.7)），临界时 [14] Thm 1.3(3) 给出带 $\\log n$ 的二阶展开。用 `lz_geometric_check.py` 把 (1.7) 改写成无相消的变量 $x_n=r_n-(1-\\frac1m)$、$u_n=1-p_n$，从 $n=4\\times10^5$ 用首阶渐近值出发**反向**迭代（临界轨道对反向迭代是吸引的），mpmath 40 位精度。由此 $\\varepsilon_n=E(m^{Y_n})-1=\\frac{(m-1)u_n}{mx_n}$，$P(Y_n\\ge1)=u_n$。')
        A('')
        A('相对对数系数（局部斜率，$n=32000$）：')
        A('')
        A('| $m$ | $\\varepsilon_n$ | $P(Y_n\\ge1)$ | $E(Y_n)$ | $r_n-r_\\ast$ | 04 的预测 $\\beta\'=-\\frac{2(m+1)}{3(m-1)}$（$q$、$EY$ 为 $2\\beta\'$） | [14] 印刷值：$\\varepsilon$ / $P(Y\\ge1)$ / $r_n$ |')
        A('|---|---|---|---|---|---|---|')
        for m in ['2', '3', '4']:
            d = LZ[m]; g = lambda nm: d[nm]['local_slopes']['32000']
            A(f"| {m} | {g('eps'):.4f} | {g('q'):.4f} | {g('EY'):.4f} | {g('x'):.4f} | {LZ['prediction'][m]:.4f}（{2*LZ['prediction'][m]:.4f}） | {LZ['LZ_printed_rel_eps'][m]:+.4f} / {LZ['LZ_printed_rel_q'][m]:+.4f} / {LZ['LZ_printed_rel_x'][m]:+.4f} |")
        A('')
        A('- 数值与 04 的预测（同一方法，参数换成几何后代的 $\\kappa=m-1$、$\\gamma_3=(m-1)^2$）一致，偏差不超过 0.3%，且随 $n$ 增大而减小；也与 [14] 印刷的 $r_n$ 展开一致。')
        A('- 但 [14] 印刷的 $p_n$ 展开及推论 (1.11)(1.13)(1.14)(1.15) 的对数项，与 [14] 自己的递推 (1.7) 加 $r_n$ 展开**不相容**：$P(Y_n\\ge1)$、$E(Y_n)$ 的对数项符号应为负，$E(m^{Y_n})$ 的对数系数应为 $-\\frac{2(m+1)}{3(m-1)^2}$ 而非 $+\\frac{2(m+1)}{(m-1)^2}$。这是我的核验（代数推导 + 上表数值），细节见 `04-β的微扰推导.md` §9。我看过 PDF 第 4–5 页的排版，符号确实如此印刷，不是文本抽取的问题；期刊正式版是否已更正，未核实。')
        A('')

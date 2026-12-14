# H69 附录　标准二叉临界响应的一阶普通剖面

取 \(a=a_n=1/\mu_n,\ u=1-a,\ x=ak\)，\(\ell(x)=(1+x)^{-4}\)。以下 \(*\) 表示半轴连续卷积，格点卷积标作 \(*_{\rm lat}\)。记 \(e(x)=e^{-x}\)，\(b=4v/3,\ v=25/16\)。H31 的临界形状函数为 \(f_c(x)=-2c e(x)[(2+x)^{-1}+2(2+x)^{-2}+2(2+x)^{-3}]\)，这里 \(c=1/4\)。定义
\[
 h_*=(\delta_0-e)^{*2}*f_c,\qquad H_0(x)=b(1+x)e(x).
\]
真实临界尾 \(T_n(k)=2^kP_{p_c}(X_n>k)\) 和关于 \(p\) 的导数 \(H_n(k)\) 满足全格点估计
\[
\begin{aligned}
 T_n(k)&=a^2e(x)+a^3[h_*(x)-xe(x)/2]+O(a^4\ell(x)),\\
 H_n(k)&=H_0(x)+aH_1(x)+O\big(a^2(1+\log n)\ell(x)\big).
\end{aligned}
\]
普通剖面 \(H_1\) 以下列积分明确给出：
\[
\begin{aligned}
 F(x)&=\tfrac{13}8 b e(x)+\tfrac{17}{16}H_0(x)
                   +H_0*(\partial_x+1)^2h_*(x),\\
 \psi(x)&=(1+x/2)^{-3}\int_x^\infty(1+y/2)^2 F(y)\,dy,\\
 P(x)&=(xe^{-x})*\psi(x),\qquad A=-3b-\int_0^\infty yP(y)\,dy,\\
 H_1(x)&=P(x)+e(x)[A/2+x(A/4+b/2)-bx^2/2].
\end{aligned}
\]
所有这些函数的各阶导数都有指数衰减。下面只用临界数据与精确的一次变分恒等式。[H31 临界形状](../43-H31-有限支撑的均值与曲率普通常数.md) · [H54 几何差分与通量](../68-H54-临界扰动响应的定量入口.md)

## 正格点核

令 \(D_n(k)=2^kP_{p_c}(X_n=k)\) 于 \(k\ge1\)，\(B_n=\sum D_n,\ \rho_n=P_{p_c}(X_n=0)\)。H31 §2 将 \(K_n(k)-a^2 f_c(a(k-1))\) 及其 \(r=0,1,2\) 次差分界在 \(Cn^2/(n+k)^{5+r}\)。用 \(p_n-v=(1-v)^2K_n,\ v(k)=a u^{k-1}\)，得到
\[
 D_n(k)=B_na u^{k-1}+a^3 h_*(a(k-1))+E_n(k),\quad
 |\nabla^r E_n(k)|\le C a^{4+r}(1+ak)^{-4},\quad 0\le r\le2 .
\]
确实，\(B_n=a+a^2+O(a^4)\)。将 \(v,v^{*2}\) 按 \(a\) 分别换为普通指数核及其卷积，以单位格积分误差计，每次卷积的相对误差为 \(O(a)\)。具体地，对光滑指数衰减输入 \(L,G\)，每个单位格的误差可用其上 \(|(L(a\,\cdot)G(a(k-\cdot)))'|\) 的积分约束，加两个端点的乘积后为 \(O((1+ak)^C e^{-\eta ak})\)；相对于总共有 \(1/a\) 的尺度多一幂 \(a\)。对一、二阶差分用 H31 §2 的精确端点卷积公式，端点项是相应半轴卷积导数的端点项。对 \(K_n\) 余项的差分也用这些公式，或把差分放到指数核，并用强权的卷积界。对 \(D_n(k+l)\) 按 \(2^{-l}, l\ge1\) 求和，几何项给 \(B_na u^k/(1+a)\)，普通项给 \(a^3h_*(ak)+O(a^4\ell(ak))\)。展开 \(u^k\) 即为第一式。

## 双差随纯平移传播

记 \(a'=a_{n+1},u'=1-a',\delta=a'-a\)，\(D_u=S-u,\ Sg(k)=g(k+1)\)。写 \(Z_n=D_u^2H_n,\ Y_n=D_u H_n\)。H54 (54.7) 及其通量计算给
\[
 Z_n=O(a^3\ell),\quad H_n=H_0(x)+O(a\ell),\quad
 Y_n(k)=ab e(x)+O(a^2\ell).
\]
最后一式由 \(Y_n(0)=ab+O(a^2)\) 和 \(Y_n(k)=u^kY_n(0)+\sum_{j<k}u^{k-1-j}Z_n(j)\) 得到。这里 H54 用的 \(w_n=n-\tfrac32\log n\) 满足 \(2/a=w_n+O(1)\)，可将主项写成 \(x=ak\) 的函数。

在 H54 (54.6) 中保留首个非零输运源。当 \(n\) 足够大时，H31 给 \(\delta=-a^2/2+5a^3/8+O(a^4)\)，且 \(\rho_n=1-a^2+O(a^3)\)。记 \(E=f_c(0)=-5/8,\ f_c'(0)=19/16\)。有
\[
\begin{aligned}
 2\rho_n\delta+D_n(1)&=(13/8)a^3+O(a^4),\\
 \rho_n\delta^2+\delta D_n(1)+(D_{u'}D_n)(1)&=(17/16)a^4+O(a^5),\\
 D_{u'}^2D_n(j)&=a^5(\partial+1)^2h_*(a(j-1))+O(a^6\ell(aj)).
\end{aligned}
\]
第一行用 \(D_n(1)=a^2+(1+E)a^3+O(a^4)\)。第二行的几何核给 \((1/4-1/2-1/2)a^4\)，形状给 \((h_*'(0)+h_*(0))a^4=(f_c'(0)-E)a^4\)。第三行中几何项为 \(\delta^2 B_na u^{j-1}=O(a^6\ell)\)。其余项由 \(D_{u'}=\nabla+a'\) 作用于前一节的核展开得到。将三式用于 (54.6)，末项卷积的 Riemann 误差按上一节估计，可得
\[
 Z_{n+1}(k)=\rho_n Z_n(k+1)+a^4 F(ak)+O(a^5\ell(ak)).
\]
\(\psi\) 满足 \(-(1+x/2)\psi'-3\psi/2=F\)。将 \(a^3\psi(ak)\) 代入同一输运式，一阶 Taylor 项恰给 \(a^4F\)，其余为 \(O(a^5\ell)\)。从任意固定大代迭代差，初始项指数衰减，因为有限支撑。对第 \(i\) 代源取 \(k+n-i-1\) 的坐标，利用 \(\rho_i\le1,\ a_i\asymp1/i\)，其绝对值至多 \(C i^{-1}(n+k)^{-4}\)。由此
\[
 Z_n(k)=a^3\psi(ak)+O(a^4(1+\log n)\ell(ak)).
\]

## 通量与两个边界值

置 \(x_n=H_n(0), y_n=Y_n(0)\)。空间上反演双差得
\[
 H_n(k)=u^kx_n+ku^{k-1}y_n+aP(ak)+O(a^2(1+\log n)\ell(ak)).
\]
具体地，卷积核是 \((k-1-j)u^{k-2-j}\) 于 \(0\le j\le k-2\)。其带四次空间权的总量为 \(O(a^{-2})\)，作用在双差余项后即给所示界。对于主项，几何核的一阶展开与单位格 Riemann 误差至多 \(O(a^2\ell)\)。

精确通量为 \(\sum(k+1)H_n(k)=5\Pi_n\)。\(G_n=\rho_n+B_n=1+a+O(a^3)\)，故 \(G_n(a'/a)^2=1+a^2/2+O(a^3)\)。由 \(\sum_{i\ge n}a_i^2=2a+O(a^2)\)（逐项求和 \(a_i-a_{i+1}=a_i^2/2+O(a_i^3)\)）及 \(\Pi_na^2\to4P_*\)，知 \(5\Pi_na^2=3b(1-a+O(a^2))\)。把上式对 \(a^2(k+1)\) 求和给
\[
 x_n+2y_n/a=3b+Aa+O(a^2(1+\log n)).
\]
\(\rho_nu+D_n(1)=1-a+O(a^3)\)，所以根格精确式 \(x_{n+1}=(\rho_nu+D_n(1))x_n+\rho_ny_n\) 变为
\[
 x_{n+1}-b=(1-3a/2)(x_n-b)+Aa^2/2+O(a^3(1+\log n)).
\]
取 \(Aa/2\) 为试解，单代差至多 \(O(a^3(1+\log n))\)。由 \(a=2/n+O((\log n)/n^2)\)，从 \(i\) 至 \(n\) 的乘积至多 \(C(i/n)^3\)；乘回源并求和得到 \(x_n=b+Aa/2+O(a^2(1+\log n))\)。因此 \(y_n=ab+Aa^2/4+O(a^3(1+\log n))\)。代回空间反演，展开 \(u^k\) 和 \(ku^{k-1}\)，得到声称的 \(H_1\)。

## 与连续方程的独立常数核算

上述 \(A\) 精确为零。先交换积分得 \(\int xP=\int(2+x)\psi=\int(2x+x^2)F\)。记 \(m_j(g)=\int_0^\infty x^jg(x)\,dx\)，H31 给 \(m_0(f_c)=-3c/2\)，于是 \(m_0(h_*)=m_1(h_*)=0,\ m_2(h_*)=2m_0(f_c)=-3/4\)。又有 \(h_*(0)=-5/8,\ h_*'(0)=39/16\)，故分部积分给
\[
 (m_0,m_1,m_2)((\partial+1)^2h_*)=(-19/16,-5/8,-3/4).
\]
用 \((m_0,m_1,m_2)(H_0/b)=(2,3,8)\)，\(F/b\) 三项对 \(2m_1+m_2\) 的贡献依次为 \(104/16,238/16,-390/16\)。其和为 \(-3\)。特别是 \(H_n(0)=b+O(a^2(1+\log n))\)。

同一抵消可直接从 H51 连续方程独立读出。置 \(\lambda=v\varepsilon\)，\(A_\lambda=4\lambda\csc^2(t\sqrt\lambda),\ b_\lambda=2\sqrt\lambda\cot(t\sqrt\lambda)\)。设 \(C(t)=u_\lambda(t,0)\)，\(V=\partial_{yy}u_\lambda(t,0)\)。在 H51 (51.4) 中用 \(w=t/s\)；展开首阶，有
\[
 V=-\frac4{t^3}\int_1^\infty e^{2(1-w)}
 \big[w^4+\tfrac{\lambda t^2}3(w^2+2w^3-w^4)\big]dw+O(\lambda^2t)
 =-21/t^3-\lambda/t+O(\lambda^2t).
\]
该展开由入口的指数权控制。又 \(b_\lambda A_\lambda=8/t^3+O(\lambda^2t)\)。在 \(C''-A_\lambda C/2=V+3b_\lambda A_\lambda/2\) 中逐项比较，正则解满足
\[
 C(t)=(3\log t+K_{\rm in})/t-\lambda t(\log t+K_{\rm in}/3)
               +O(\lambda^2t^3(1+|\log t|)).
\]
因此 \(\partial_\lambda[A_\lambda C(t)]|_{\lambda=0}=0\)。在各固定正格点移动 \(j\) 格与作几何尾求和，产生至多 \(O((1+\log t)/t^2)\) 的误差：主项的导数为 \(\tfrac43(1+2j/t)e^{-2j/t}=\tfrac43+O(j^2/t^2)\)，修正的响应每次空间平移在这一阶也多一幂 \(1/t\)。这与由真实离散轨道得出的 \(H_1(0)=0\) 符合。

## 在中间入口的应用

H56 §3 的真实非线性剩余界给
\[
 T_n^\varepsilon
 =T_n^0+\varepsilon H_n+
 [f_\varepsilon-f_0-\varepsilon\partial_\varepsilon f_0](w_n,\cdot)
 +O_{\|\cdot\|_n}(\varepsilon^2 n)
\]
其中 \(n\le b_0N\)、\(\varepsilon=N^{-2}\)、\(f_s\) 取 H56 记法，\(\partial_\varepsilon f_0\) 指在参数零处的导数。把上文两条全格点结论代入，三项范数误差至多 \(C[n^{-4}+N^{-2}n^{-2}(1+\log n)+N^{-4}n]\)。选择 \(n=\lfloor N^{7/8}\rfloor\)，误差乘 \(N^3\) 后为 \(O(N^{-1/8}+(1+\log N)N^{-1/2})\)。此项识别入口；从该层到内层的强迫方程传播需要另外验证。

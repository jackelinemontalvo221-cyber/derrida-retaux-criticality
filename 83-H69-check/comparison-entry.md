# H69　把临界匹配误差传到固定时间窗

使用 H55 的有符号临界传递估计与 H56 的真实非线性剩余。此处给出一个定量传递引理，列明所调用的两项临界匹配精度；单凭 H54 给出的较弱精度不能作此传递。记 \(\varepsilon=N^{-2},v=25/16,\lambda=v\varepsilon\)，\(f_\varepsilon(t,x)=A(t)e^{-b(t)x}\)，\(A=4\lambda\csc^2(t\sqrt\lambda),b=2\sqrt\lambda\cot(t\sqrt\lambda)\)，\(w_n=n-\tfrac32\log n\)。记 \(\|\cdot\|_n\) 为 H56 的上确界、归一化总量与归一化一阶矩之和。

## 1. 定量传递引理

设 \(P^\varepsilon(t,k)=f_\varepsilon(t,k)+\ell_\varepsilon(t,k)\) 是正格点倾斜点质量的完整一阶试探，\(\ell_\varepsilon=f_\varepsilon u_\varepsilon\)，\(u_\varepsilon\) 满足 H51 的 (51.2)，\(S=-5A/4+bAx/4-A^2x^2/8\)。将其改写为倾斜尾
\[
 B^\varepsilon_n(k)=\sum_{j\ge1}2^{-j}P^\varepsilon(n,k+j).
\]
假定在临界与临界一次变分上已经得到
\[
 \|T_n^0-B_n^0\|_n\le C(1+\log n)^p n^{-4},\qquad
 \|H_n-\partial_\varepsilon B_n^\varepsilon|_0\|_n
 \le C(1+\log n)^p n^{-2}.
 \tag{1}
\]
这里 \(H_n=\partial_\varepsilon T_n^\varepsilon|_0\)，\(p\) 是固定常数。第 3 节给出该试探所需的标度解析性与微分界。

对充分小、固定的 \(b_0>0\)，若 \(n_0=\lfloor N^{4/5}\rfloor\)，则
\[
 \sup_{n_0\le n\le b_0N}\|T_n^\varepsilon-B_n^\varepsilon\|_n
 \le C N^{-16/5}(1+\log N)^{C_1}.
 \tag{2}
\]
在任意固定的 \(b_0<a<t_*=4\pi/5\) 及固定 \(K>0\)，(2) 的同阶上界延续到 \(n=\lfloor aN\rfloor,\ 0\le k\le KN\) 的上确界。此处结论对 (1) 是条件性的。

**匹配时刻。** H56 的精确分解给 \(T_n^\varepsilon=T_n^0+\varepsilon H_n+R_\varepsilon(w_n)+O_{\|\cdot\|_n}(\varepsilon^2 n)\)，其中 \(R_\varepsilon=f_\varepsilon-f_0-\varepsilon\partial_\varepsilon f_\varepsilon|_0\)，范围 \(n\le b_0N\)。置 \(D^\varepsilon_n=B^\varepsilon_n-f_\varepsilon(w_n,\cdot)\)。在 \(|\varepsilon|\le c/n^2\) 的全复盘上有 \(\|D^\varepsilon_n\|_n\le Cn^{-3}(1+\log n)^p\)。其三部分分别来自一次修正、从 \(n\) 到 \(w_n\) 的有界导数乘 \(\log n\)，以及点质量转倾斜尾的平移差 \(O(n^{-3})\)。该几何求和在复盘上绝对收敛。取 \(b_0\) 使 \(b_0^2<c/2\)。参数 Taylor 余项的 Cauchy 估计于是给
\[
 \|D_n^\varepsilon-D_n^0-\varepsilon\,\partial_\varepsilon D_n^\varepsilon|_0\|_n
 \le C\varepsilon^2 n (1+\log n)^p .
\]
两式相减并代入 (1)，在 \(n_0\) 得误差 \(O((n_0^{-4}+\varepsilon n_0^{-2}+\varepsilon^2n_0)(1+\log n_0)^p)\)，即 (2) 的右端。

**累积误差。** 对 \(n_0\le n\le b_0N\)，第 2 节的试探单步尾误差为 \(E_n=O_{\|\cdot\|_{n+1}}((1+\log n)^p n^{-5})\)，可调大 \(p\)。令 \(Y=T^\varepsilon-B^\varepsilon,\ g=T^\varepsilon-T^0,\ \widetilde g=B^\varepsilon-T^0\)。H56 的二次尾递推精确给
\[
 Y_{n+1}=L_nY_n+Q(g_n,Y_n)+Q(Y_n,\widetilde g_n)+E_n .
\]
\(L_n\) 是真实临界轨道的正线性核。H56 已证 \(\|g_n\|_n\le C\varepsilon\)。试探在 \(|\varepsilon|\le c/n^2\) 的模为 \(O(n^{-2})\)，故 \(\|B_n^\varepsilon-B_n^0\|_n\le C\varepsilon\)。由 (1) 及 \(n_0^{-4}(1+\log n_0)^p=o(\varepsilon)\)，亦有 \(\|\widetilde g_n\|_n\le C\varepsilon\)。因 \(\|Q(a,b)\|_{n+1}\le C(n+1)\|a\|_n\|b\|_n\)，用 H55 (55.9) 在每个源产生后传播，再用离散 Grönwall，
\[
 \|Y_n\|_n
 \le C\left(\|Y_{n_0}\|_{n_0}
       +\sum_{i=n_0}^{n-1}(1+\log i)^p i^{-5}\right)
       \exp(C\varepsilon n^2).
\]
误差和为 \(O((1+\log n_0)^p n_0^{-4})\)，指数因子统一有界，得 (2)。从 \(b_0N\) 到 \(aN\)，在反向锥 \(k\le KN+\lfloor aN\rfloor-n\) 上，参考尾与真尾均为 \(O_{b_0,a,K}(N^{-2})\)（H56 固定窗估计）。二次更新的差在一步的上确界模至多放大 \(1+C/N\)，同一锥内试探的单步误差为 \(O((1+\log N)^p N^{-5})\)。两种误差传 \(O(N)\) 步得目标估计。在这段允许 \(b(t)<0\)，若试探大空间坐标作截断，可在 \(k\ge (K+a+2)N\) 才截断；倾斜尾几何和的影响呈指数小，局部倒锥的结论相同。

## 2. 误差的单步计算

记 \(n\) 为早段时间。以 \(k\ge1\) 的倾斜正质量计算，更新是
\[
 \rho P(k+1)+\tfrac12\sum_{j=1}^{k} P(j)P(k+1-j),\qquad
 \rho=1-\sum_{j\ge1}2^{-j}P(j).
\]
对 \(P=f\)，H51 式 (51.1) 的有限代 Taylor 计算给 \(\mathcal Tf-f(n+1,k)=fS+O(n^{-5}(1+k/n)^{-4})\)。可直接取 \(\rho=1-A+O(n^{-3})\) 并利用 \(\sum_{j=1}^kf(j)f(k+1-j)=k A f(k+1)\)。时间 Taylor 的三阶导数和被乘以 \(f\) 的三次空间项均按此权有界。

对 \(\ell=fu\)，第 3 节给 \(\partial_t^l\partial_x^k\ell=O((1+\log n)n^{-3-l-k}(1+x/n)^{-8})\)（固定阶）。更新关于 \(\ell\) 的线性部等于 \(\ell+\ell_x+f\star\ell+O(n^{-5}(1+\log n)(1+k/n)^{-4})\)。这是因为 \(\rho_f-1=O(n^{-2})\)，零原子对 \(\ell\) 的响应为 \(O(n^{-3}(1+\log n))\)。交叉卷积的求积与上端平移误差可由单个端点乘积及 \(\int_0^k|\partial_y[f(y)\ell(k-y)]|\,dy\) 包住，均为 \(O(n^{-5}(1+\log n)(1+k/n)^{-4})\)。纯二次卷积也至多 \(Cn\cdot n^{-6}(1+\log n)^2(1+k/n)^{-4}\)。用 \(\ell_t=\ell_x+f\star\ell+fS\) 消主项，得倾斜正质量的单步缺陷 \(O(n^{-5}(1+\log n)^2(1+k/n)^{-4})\)。将此式按 \(2^{-j}\) 作尾和即得所用尾误差。固定紧窗情形在 \(O(N)\) 格倒锥上作相同计算，把 \(n\) 换成 \(N\)；收缩锥内空间多项式因子有界。

## 3. 早段所用的解析形状

设 \(z=\lambda t^2,\ \xi=x/t,\ \widehat A(z)=4z/\sin^2\sqrt z,\ \widehat b(z)=2\sqrt z\cot\sqrt z\)。则 \(A=t^{-2}\widehat A,\ b=t^{-1}\widehat b\)。由 H51 的特征式，\(u_{xx}=t^{-3}V(z,\xi)\)，其中
\[
 V(z,\xi)=-\frac1{4\widehat A(z)}
  \int_0^1 w^{-6}\widehat A(zw^2)^3
  \exp\!\left[\left(\widehat b(z)-\widehat b(zw^2)/w\right)\xi
                 -(1-w)\widehat b(zw^2)/w\right]\,dw.
\]
在足够小的固定复盘，\(\operatorname{Re}\widehat b(z)>1\)，且 \(\operatorname{Re}[\widehat b(zw^2)/w-\widehat b(z)]\ge c(1/w-1)\)。后一式由 \(z\mapsto\widehat b(z)=2+O(z)\) 的导数界，对 \(\widehat b(zw^2)/w\) 关于 \(w\) 积分得到。积分中的 \(w\downarrow0\) 端由 \(e^{-c/w}\) 控制。固定阶 \(z,\xi\) 导数的额外多项式因子在较小复盘给至多 \(\xi\) 的多项式增长。由 \(u(t,0)=C(t)\) 及 \(u_x(t,0)=C'(t)+5A/4\) 可恢复全部 \(u\)。

在 \(z=0\) 正则的解取 \(C(t)=t^{-1}[a(z)\log t+c(z)]\)、\(a=3\widehat b/2\)。H51 的零点方程对 \(c(z)\) 给解析 Euler 方程，算子为 \((2z\partial_z-2)(2z\partial_z-1)-\widehat A/2\)，次数 \(k\) 的对角元是 \(2k(2k-3)\)。在常数度，(51.5) 的二叉入口值给相容；\(c(0)\) 由临界正质量入口选定。所有正整数次数的对角元均不为零。为说明解析收敛，在足够小的半径 \(r\) 上使 \((\widehat A-\widehat A(0))/2\) 的绝对系数 \(r\)-范数小于 \(1\)；零常数项级数的对角逆范数至多 \(1/2\)。其余源均解析，故 Neumann 级数在该范数收敛。两次积分恢复 \(u\)，知 \(u=t^{-1}\) 乘解析于 \(z\)、在 \(\xi\) 至多多项式增长且至多线性依赖 \(\log t\) 的函数。乘以 \(f\) 的 \(e^{-\operatorname{Re}\widehat b\,\xi}\) 给第 2 节使用的所有固定阶加权界。这同时说明 \(u\) 的构造不引入 \(\varepsilon^{3/2}\) 齐次模。

入口两项匹配的证明须针对 (1) 中指定的同一个试探，比仅知道 \(H_n=h(w_n)+O(n^{-1})\) 多一阶。本文的传递不以实轴的 \(O(n^{-1})\) 误差替代该匹配。[H51 的修正方程](../65-H51-近临界单步缺陷与两端对数共振.md) · [H54 临界响应](../68-H54-临界扰动响应的定量入口.md) · [H55 临界半群](../69-H55-单点尾概率控制中间代远尾均值.md) · [H56 非线性早窗](../70-H56-真实扰动的固定时间窗对数相位.md)

## 4. 一次变分的另一种匹配证明

若临界点质量与试探已经连同两次空间差分匹配，即真正核 \(D_n(k)=2^kP_{p_c}(X_n=k)\) 与 \(P^0(n,k)\) 对于 \(j=0,1,2\) 满足
\[
 |\nabla^j(D_n(k)-P^0(n,k))|\le C n^{-4-j}(1+\log n)^p(1+k/n)^{-4},\qquad k\ge1,
 \tag{3}
\]
则不用比较两个一阶响应剖面的显式积分，就能推出 (1) 的第二项。以下令 \(\mathcal E_n=H_n-\partial_\varepsilon B^\varepsilon_n|_0\)。由 H54 和第 3 节有 \(|\mathcal E_n(k)|\le Cn^{-1}(1+\log n)^p(1+k/n)^{-4}\)。

先求单步强迫 \(\mathcal E_{n+1}=L_n\mathcal E_n+F_n\)。一部分是单步缺陷的参数导数，在半径 \(c/n^2\) 的复盘上求 Cauchy 估计；第 2 节的光滑 Taylor 和求积估计作空间差分 \(j\) 次时，每次再多一幂 \(n^{-1}\)。求积的端点项也有该幂：对连续上限和离散上限各移动一格，将新加入的右端值与同一单位格的积分相减，对核用一阶导数；余下各项均为原有求积误差对光滑因子的差分。再次移动时作同样相减。另一部分是 \(L_n-L_n^{\rm trial}\) 作用于 \(H^{\rm app}_n=\partial_\varepsilon B^\varepsilon_n|_0\)。零点核之差为 \(O(n^{-4}\log^p n)\)，与光滑的 \(H_n^{\rm app}\) 相乘；正核之差由 (3) 控制。卷积作一次向前差时，多出 \(H_n^{\rm app}(k)\,(D_n(1)-P^0(n,1))\) 的端点项及正核的一次差；作二次差时，多出 \(H_n^{\rm app}\) 的一次差乘前端点，以及 \(H_n^{\rm app}\) 乘正核的一次端点差。由全格点加权卷积界及 \(\partial_x^l H_n^{\rm app}=O(n^{-l}(1+k/n)^{-8}\log^p n)\)，合并得
\[
 |\nabla^jF_n(k)|\le Cn^{-3-j}(1+\log n)^p(1+k/n)^{-4},\qquad j=0,1,2.
 \tag{4}
\]

真临界线性核的归一化一阶通量是守恒量。设 \(\Pi_n=\prod_{i<n}G_i\asymp n^2,\ M_n=\Pi_n^{-1}\sum(k+1)\mathcal E_n(k)\)。粗界给 \(M_n\to0\)，而 (4) 给 \(|M_{n+1}-M_n|\le Cn^{-3}(1+\log n)^p\)。从无穷远求和，\(|M_n|\le Cn^{-2}(1+\log n)^p\)；这个步骤固定了通量模。

沿用 H54 的 \(a_n=1/\mu_n,\ u_n=1-a_n,\ Y_n=(S-u_n)\mathcal E_n,\ Z_n=(S-u_n)^2\mathcal E_n\)。H54 的几何差分递推除相应的 \((S-u_{n+1})^jF_n\) 外不变。H54 §3 给几何核的一、二阶差分分别为 \(O(n^{-4})\)、\(O(n^{-5})\) 带权，以及 \(2\rho_n(a_{n+1}-a_n)+D_n(1)=O(n^{-3})\)。由 \(\mathcal E_n=O(n^{-1}\log^p n)\) 带权，一次几何差分的非平移源是 \(O(n^{-3}\log^p n)\) 带权。沿特征 \(k+n-i\) 求和得到 \(Y_n=O(n^{-2}\log^p n)\) 带权。代入二次几何差分的精确式 H54 (54.6)，非平移源为 \(O(n^{-5}\log^p n)\) 带权。这里交叉项 \(Y_n\) 的系数用了上述 \(O(n^{-3})\) 抵消；强迫的二次几何差可由 (4) 控制。从固定代出发沿特征求和，固定代初始差为有限支撑与指数尾之差，最终得
\[
 |Z_n(k)|\le C n^{-4}(1+\log n)^{p+1}(1+k/n)^{-4};
\]
总和中的因子 \(\sum_{i\le n}i^{-1}\) 仅增加一幂对数。

置 \(X_n=\mathcal E_n(0),Y_n^0=Y_n(0)\)。空间反演二次几何差给
\[
 \mathcal E_n(k)=u_n^k X_n+k u_n^{k-1}Y_n^0+O(n^{-2}(1+\log n)^{p+1}(1+k/n)^{-4}).
\]
以 \(a_n^2(k+1)\) 求和，并用 \(M_n\) 的尾界，得到 \(X_n+2Y_n^0/a_n=O(n^{-2}\log^{p+1} n)\)。根格递推遂为
\[
 X_{n+1}=(1-3a_n/2+O(a_n^2))X_n+O(n^{-3}(1+\log n)^{p+1}).
\]
由 \(a_n=2/n+O(\log n/n^2)\)，从 \(i\) 到 \(n\) 的乘数不超过 \(C(i/n)^3\)。求和得 \(X_n=O(n^{-2}\log^{p+1}n)\)，再将通量给出的 \(Y_n^0=O(n^{-3}\log^{p+1}n)\) 代回全空间式，即为 (1) 的第二项。此证明只额外调用 (3)，无需先解出 \(H_1(k/n)\)。

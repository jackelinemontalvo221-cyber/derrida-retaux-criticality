# Finite-generation enclosure for the critical binary law

Codex, 2026-12-02. The earlier project research through 2026-11-26 is due to Claude Opus 5.5. The interval argument here is a project derivation.

For the deterministic binary Derrida–Retaux chain with initial mass $4/5$ at zero and $1/5$ at two, set

$$
b_k=2^k P(X=k)\quad(k\ge1),\qquad r=P(X=0),\qquad
F(R)=r+\sum_{k\ge1} b_kR^k.
$$

Let $B=F(1)-r$, $p_k=b_k/B$, $a=B/F(1)$. The latter identity follows from binary criticality $\sum k b_k=F(1)$. If $a$ and $K=P_a(p-g_a)$ refer to generation 1000, the output of `certificate_binary.py` proves

$$
a\le 0.002014298899,\qquad
\sup_{k\ge1}\left(1+\tfrac{ak}{2}\right)^4 |K_k|/a
\le0.001277330441.
$$

The input is the exact rational initial law. All recorded upper endpoints are rounded up in base ten. The verifier uses integer operations for the bounds and exact integer multiplication for the polynomial squares.

## Enclosing the finite cone

At generation $i$, retain degrees through $L_i=C+N-i$, with terminal cutoff $C$ and horizon $N$. Let $\ell_k$ be lower bounds for the retained $b_k$, and $e$ a bound for $\sum_{k=1}^{L_i}(b_k-\ell_k)$. They are dyadic multiples of $1/S$, with $S=2^{127}$ in the default run. Initializing $\ell_2=\lfloor4S/5\rfloor/S$ and $e=1/S$ encloses the initial law.

Binary criticality also gives $\sum_{k\ge2}(k-1)b_k=r\le1$, and $b_1\le2$, so $\sum_{k\ge1}b_k\le3$. For $H\le L_i$, put $Q=\sum_{1\le k\le H}2^{-k}\ell_k$. Normalization yields

$$
1-Q-e/2-3\cdot2^{-H}\le r\le1-Q.
$$

Indeed each retained positive index in $Q$ has weight at most $1/2$ and the omitted true weights are bounded by $2^{-H}$. The implementation rounds outward, and clamps the lower endpoint at zero. Write the resulting interval as $[r_L,r_H]$.

For $1\le k\le L_i-1$, $b'_k$ is the coefficient at $z^{k+1}$ of $F(z)^2/2$. Squaring $r_L+\sum_{j\le L_i}\ell_jz^j$, dividing by two, then rounding each retained coefficient down to a multiple of $1/S$ constructs $\ell'_k$. Coefficients above $L_i$ cannot contribute to these degrees. If $T=\sum \ell_j$, then

$$
e'\le (r_H+T)e + e^2/2 +(r_H-r_L)T + d/S,
$$

where $d$ bounds the number of potentially positive lower coefficients rounded in this step. To obtain the bound, expand the quadratic in its positive part as $r b + b*b/2$. The difference of the linear terms has total mass at most $r_H e+(r_H-r_L)T$. Positivity bounds the total difference in the quadratic terms by $Te+e^2/2$. Dropping coordinates outside the next cone only decreases the sum. The implemented $e'$ rounds the right side upward.

The polynomial square is computed by packing coefficients of $S(r_L+\sum\ell_kz^k)$ in radix $2^{32(2h+1)}$, with $S=2^{32h-1}$. The sum of packed input coefficients before radix evaluation is at most $4S$, so each coefficient of the square is at most $16S^2$, strictly below the radix. Division by $2S=2^{32h}$ and truncation yield the desired dyadic lower value at each degree. The GMP and Python integer backends perform this same exact square.

## Normalizing constants and the full tail

At both $R=1$ and $R=1+3/(2N)$, use the scalar identity

$$
F'(R)=\frac{F(R)^2+(2R-1)r^2}{2R}.
$$

Here the prime means one generation later. This follows directly from $X'=(X^{(1)}+X^{(2)}-1)^+$. The right side increases in both its nonnegative inputs. With $F_0(R)=4(1+R^2)/5$, scalar interval iteration encloses $F(1)$ on both sides and bounds $F(R)$ above. Interval arithmetic then encloses $B=F(1)-r$ and $a=1-r/F(1)$.

For $1\le k\le C$, expand the generating series
$P_a(p-g_a)=(1+az/(1-z))^2(p-g_a)$. The normalized result is

$$
\frac{K_k}{a}=\frac{b_k}{Ba}
 +\frac{2}{B}\sum_{j<k}b_j
 +\frac{a}{B}\sum_{j<k}(k-1-j)b_j-1-a(k-1).
$$

The three positive numerators can be enclosed from the lower prefix with respective extra errors $e,e,(k-2)_+e$, before multiplying by their prefactors. At each $k$ multiply the interval absolute upper bound by $(1+a_H k/2)^4$, where $a_H$ is the upper bound for $a$.

For $k>C$, the exact zero-mass and zero-first-moment identities for $p-g_a$ give a right-tail form. The three geometric terms cancel, leaving

$$
K_k=p_k-2a\sum_{j\ge k}p_j
   +a^2\sum_{j\ge k}(j+1-k)p_j.
$$

For $d\ge0$, $(d+1)R^{-d}\le\sum_{t=0}^dR^{-t}\le R/(R-1)$, so

$$
|K_k|\le \frac{F(R)-r}{B}R^{-k}
\left(1+2a+a^2\frac{R}{R-1}\right).
$$

The ratio of successive values of $R^{-k}(1+a_Hk/2)^4$ decreases with $k$. The verifier checks this ratio is at most one at $C+1$ by exact cross multiplication. The full tail bound therefore requires evaluating only the envelope at $k=C+1$. Powers of $R^{-1}$ are bounded above by dyadic upward rounding at each square and multiplication.

## Reproducing the result

Run in this directory, with Python 3 and NumPy. A shared GMP library accelerates the large integer squares. The pure-Python backend can be forced with `--gmp-library python`.

```
python -B certificate_binary.py --generation 1000 --cutoff 32000 --lanes 4
python -B certificate_binary.py --generation 1000 --cutoff 35000 --lanes 5
python -B certificate_selfcheck.py
```

The first two commands give the same phase and full-norm bounds to twelve decimal places. The tail part is bounded by $4\cdot10^{-12}$ at cutoff 32000 and by $10^{-12}$ at cutoff 35000. In each run the largest computed head bound occurs at $k=133$. The self-check updates the original probability masses as exact fractions for generations 1–7 and, for two different cutoffs in each generation, checks the phase and the head, tail and full norm enclosures.

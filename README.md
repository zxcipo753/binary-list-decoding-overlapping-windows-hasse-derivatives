# Binary list decoding with overlapping windows and Hasse derivatives

Qian Peng and Peiwei Wu  
Release 1.1.1 · December 31, 2026 · [Zenodo record for all releases](https://doi.org/10.5281/zenodo.25840880)

## Binary linear codes

For every fixed rational $0<p<1/2$ and all sufficiently large block lengths $n$, the construction produces a full row rank binary generator matrix $G_n$. It encodes every $m\in\mathbb F_2^{K_n}$ as $mG_n$. For every received word $y$, the decoder returns exactly the messages satisfying $d_{\mathrm H}(mG_n,y)\le\lfloor pn\rfloor$.

The list size depends only on $p$. Matrix construction, encoding and exact list decoding are deterministic. Each takes at most $F(p)(1+n)^c$ bit operations for a computable $F$ and an absolute exponent $c$. The constants and the starting length can be very large.

Let $h$ be binary entropy, $\delta=1-2p$, $D=p h'(p)$ and $B(p)=\int_p^{1/2}(1-p/a)h'(a)\,da$. The linear family has rate $R(p)=\liminf_{n\to\infty}K_n/n$ with

$$
R(p)>B(p)+\frac{D\delta^2}{2^{26}},\qquad
\lim_{\delta\downarrow0}\frac{R((1-\delta)/2)}{\delta^3}=\frac{1}{3\ln 2}.
$$

The length limit comes first. The high-noise coefficient is twice that of the Blokh–Zyablov bound. The proof of the matching upper estimate $2B(p)$ concerns the pass rules and bit allocation of these constructions.

A random binary linear projection preserves additive relations among its inputs. To control the projected lists, the proof exposes the map along nested affine subspaces. Products of separators give independent Hasse derivative spaces at multiple orders. The decoder chooses an interpolation degree using the Hilbert function of the remaining solutions. Frobenius parity completion, the outer evaluations and the inverse binary matrix preserve linearity.

## Comparing the rate guarantees

The manuscript also gives a general binary injection with rate $R_{\mathrm{gen}}(p)>B(p)+D\delta^2/3200>(1+p/800)B(p)$ and the same high-noise coefficient. This second construction uses a separate sampling argument.

| Radius | Enclosure of $B(p)$ | Linear rate strictly above | General rate strictly above |
| ---: | ---: | ---: | ---: |
| $1/10$ | [0.252405594055, 0.252405594056] | 0.252405597078 | 0.25272 |
| $1/5$ | [0.080802996522, 0.080802996523] | 0.080802998668 | 0.08116 |
| $1/4$ | [0.042255279093, 0.042255279094] | 0.042255280569 | 0.04258 |

The linear column rounds the uniform lower bound down. The general column uses a separate choice of windows at each threshold. Both sets of proofs, the numerical certificates and the bibliography are in `main.tex`.

## Reproducing the finite checks

From the directory containing `verify.py`, run the following command with Python 3.9 or later.

```sh
python3 -I -B -W error verify.py
```

The program uses only the standard library. It reads no input files, needs no network connection and ends with `PASS` and exit status 0 on success.

- Exact rational inequalities check the constants in the all-radius comparison. Independent interval computations test 55 rational radii for the linear construction and 516 for the general construction, including the three examples above.
- The small binary encoder has 8 message bits and 119 output bits. The checks compare the generator with direct encoding, test additivity on all 65,536 input pairs and compare exact radius-three lists at 29 centers with exhaustive enumeration. This example reconstructs candidates from six clean blocks.
- The projection checks cover every subset of $\mathbb F_4^2$, Hasse rejection sets, products across cuts, collisions and all 512 center and prefix choices of an eight-bit example.
- Other tests include 1,758 probability laws, folded interpolation against all 4,096 messages on four inputs, local modules with torsion, parity constraints, short codes, tower places and the one-point space filter.

The asymptotic existence, rate and complexity proofs are mathematical. The program tests inequalities and finite instances. It does not construct tables at the asymptotic thresholds or implement the general decoder.

## Formalization in Lean 4

The companion archive `binary-list-decoding-hasse-lean4-v111.tar.gz` formalizes Lemmas 10, 13, 18, and 19 together with supporting algebraic and combinatorial lemmas used in the paper. The main binary coding-rate theorems (Theorems 1 and 2) and uniform bit-complexity bounds remain proved in the manuscript.

Because the archive uses a flat layout containing its own `README.md` and `SCOPE.md`, unpack it into a dedicated subdirectory to avoid overwriting files in this repository:

```sh
mkdir -p lean4 && tar -xzf binary-list-decoding-hasse-lean4-v111.tar.gz -C lean4
(cd lean4 && shasum -a 256 -c SHA256SUMS && python3 -IB -W error audit.py && python3 -IB -W error verify_bundle.py)
```

## Citation and license

`CITATION.cff` gives the citation metadata for this release. The manuscript and verification program are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

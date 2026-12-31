# Binary list decoding with overlapping windows and Hasse derivatives

Qian Peng and Peiwei Wu  
Version 1.0.0 · December 31, 2026

For every fixed rational error fraction $0<p<1/2$, the manuscript gives a deterministic construction of binary codes at all sufficiently large lengths. The decoder returns exactly the messages within Hamming distance $\lfloor pn\rfloor$ of the received word. The list bound depends only on $p$. Construction, encoding and decoding each take at most $F(p)(1+n)^c$ bit operations, with a computable $F$ and an absolute exponent $c$.

Writing $B$ for the Blokh–Zyablov bound and $h$ for binary entropy, the achieved rate satisfies

$$
R(p)> B(p)+\frac{p h'(p)(1-2p)^2}{3200} > (1+p/800)B(p).
$$

At high noise, with $\delta=1-2p$, the lower limit of $R(p)/\delta^3$ is at least $1/(3\ln 2)$, twice the leading coefficient of $B(p)$. The length tends to infinity first. The encoder uses a general binary injection. The dependence on $p$ can be large.

## Manuscript

`main.tex` contains the complete argument, the numerical tables and the bibliography. It requires only standard LaTeX packages. All references are included in the source.

## Reproducing the checks

Run the following command from the directory containing `verify.py` with Python 3.8 or later. The program uses only the standard library and needs no input files or network access.

```sh
python3 -I -B -W error verify.py
```

A successful run ends with `PASS` and exits with status 0. The program uses rational arithmetic and outward rounding to enclose the Blokh–Zyablov integral and the gains in the three numerical examples. The final column below gives strict rate targets after allowing for the losses in passing to finite constructions.

| Error fraction | Enclosure of the limiting rate certificate | Rate strictly above |
| ---: | ---: | ---: |
| 1/10 | [0.252724914824, 0.252724914825] | 0.25272 |
| 1/5 | [0.081167550824, 0.081167550825] | 0.08116 |
| 1/4 | [0.042586547489, 0.042586547490] | 0.04258 |

The checks cover 516 rational radii and 1,758 probability laws. They also compare folded interpolation with exhaustive enumeration of 4,096 messages on four inputs. Smaller examples test the derivative spaces, local interpolation equations, parity constraints and function field calculations.

The manuscript proves the uniform bounds and the asymptotic existence and running time statements. The program checks finite examples and numerical certificates. It does not construct the large tables in the proof or implement the general decoder.

## Citation and license

`CITATION.cff` gives the citation metadata for this release. The manuscript and verification program are distributed under the Creative Commons Attribution 4.0 International license (CC BY 4.0). The full terms appear in `LICENSE`.

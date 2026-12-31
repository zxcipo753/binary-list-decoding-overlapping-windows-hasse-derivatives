#!/usr/bin/env python3
"""Checks for Binary list decoding with overlapping windows and Hasse derivatives.

Python 3.9+, standard library only. Rational bounds and finite examples
cover both families. The asymptotic proofs are in the manuscript.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb


def check(ok, name):
    if not ok:
        raise AssertionError(name)


def ceildiv(n, d):
    return -((-n) // d)


def plus(x, y):
    return (x[0] + y[0], x[1] + y[1])


def minus(x, y):
    return (x[0] - y[1], x[1] - y[0])


def times(x, f):
    f = F(f)
    a, b = f.numerator, f.denominator
    left, right = x[0] * a, x[1] * a
    return min(left, right) // b, ceildiv(max(left, right), b)


class Dyadic:
    """Closed intervals with integer endpoints in units of 2^-bits."""

    def __init__(self, bits):
        self.bits = bits
        self.one = 1 << bits
        self.ln2 = self.atanh_twice(1, 3)
        self.half_dilog = None

    def point(self, x):
        return times((self.one, self.one), x)

    def product(self, x, y):
        ll, lh = x[0] * y[0], x[0] * y[1]
        hl, hh = x[1] * y[0], x[1] * y[1]
        return (min(ll, lh, hl, hh) >> self.bits,
                -((-max(ll, lh, hl, hh)) >> self.bits))

    def binary_units(self, x):
        check(x[0] >= 0 and self.ln2[0] > 0, "nonnegative log conversion")
        return ((x[0] << self.bits) // self.ln2[1],
                ceildiv(x[1] << self.bits, self.ln2[0]))

    def atanh_twice(self, n, d):
        # Sum of 2 z^(2i+1)/(2i+1). Tail <= 3 times the first omitted power.
        check(0 <= 3*n <= d, "log series domain")
        low, high = (n << self.bits) // d, ceildiv(n << self.bits, d)
        left = right = 0
        odd = 1
        while high > 4:
            left += (2*low) // odd
            right += ceildiv(2*high, odd)
            low = (low*n*n) // (d*d)
            high = ceildiv(high*n*n, d*d)
            odd += 2
        return left, right + 3*high

    def ln(self, f):
        a, b = f.numerator, f.denominator
        check(a > 0, "log argument")
        shift = a.bit_length() - b.bit_length()
        if shift >= 0:
            b <<= shift
        else:
            a <<= -shift
        # Normalize close to 1 from either side.
        if 3*a < 2*b:
            a <<= 1
            shift -= 1
        if 2*a > 3*b:
            b <<= 1
            shift += 1
        tail = self.atanh_twice(abs(a-b), a+b)
        return plus(times(self.ln2, shift), times(tail, 1 if a >= b else -1))

    def dilog(self, f):
        # Sum x^i / i^2. Tail <= 2 times the first omitted power.
        check(0 <= f <= F(1, 2), "dilog domain")
        low, high = self.point(f)
        a, b = f.numerator, f.denominator
        left = right = 0
        i = 1
        while high > 4:
            left += low // (i*i)
            right += ceildiv(high, i*i)
            if a == 1 and b == 2:
                low >>= 1
                high = (high+1) >> 1
            else:
                low = (low*a) // b
                high = ceildiv(high*a, b)
            i += 1
        return left, right + 2*high

    def capacity(self, f):
        z = plus(times(self.ln(f), f), times(self.ln(1-f), 1-f))
        return self.binary_units(plus(self.ln2, z))

    def integral_log(self, p, v):
        # C(v) - p/ln2 * [(ln^2 v - ln^2(1/2))/2 + Li2(v) - Li2(1/2)].
        if self.half_dilog is None:
            self.half_dilog = self.dilog(F(1, 2))
        logv = self.ln(v)
        squares = minus(self.product(logv, logv), self.product(self.ln2, self.ln2))
        term = plus(times(squares, F(1, 2)), minus(self.dilog(v), self.half_dilog))
        return minus(self.capacity(v), times(self.binary_units(term), p))

    def integral_power(self, p, v):
        # Integrate (delta-z) * atanh(z)/(1-z) on [0, u], u=1-2v.
        # The coefficient c_j in atanh(z)/(1-z) is sum_{odd i<=j} 1/i.
        # After degree j-1 the tail in the integral is <= delta*u^(j+1)/(1-u).
        delta, u = 1-2*p, 1-2*v
        check(0 < u <= delta <= F(1, 2), "power domain")
        base, delta_i = self.point(u), self.point(delta)
        coeff = value = (0, 0)
        power = self.product(base, base)
        j = 1
        while power[1] > 4:
            if j % 2:
                coeff = plus(coeff, self.point(F(1, j)))
            bracket = minus(times(delta_i, F(1, j+1)), times(base, F(1, j+2)))
            value = plus(value, self.product(coeff, self.product(power, bracket)))
            power = self.product(power, base)
            j += 1
        return self.binary_units((value[0], value[1]+power[1]))

    def integral(self, p, v):
        if p >= F(1, 4):
            return self.integral_power(p, v)
        return self.integral_log(p, v)


# The rate certificates use dyadic intervals, with no binary floating point.
AR = Dyadic(112)
S = AR.one
LN2LO, LN2HI = (F(t, S) for t in AR.ln2)


def log2_interval(x):
    check(x >= 1, "log2 domain")
    return AR.binary_units(AR.ln(x))


def grid_constants():
    check(F(69, 100) < LN2LO <= LN2HI < F(694, 1000), "ln 2")
    check(AR.capacity(F(14, 100))[0] > S*F(37, 100)
          and AR.capacity(F(16, 100))[0] > S*F(364, 1000)
          and log2_interval(F(150, 101))[0] > 26*S*F(2, 100),
          "two-threshold example")
    check(F(24044, 100000) < 1/(6*LN2HI) <= 1/(6*LN2LO) < F(24045, 100000),
          "Blokh-Zyablov leading coefficient")
    # Geometric tail and size of the spare logarithmic margin.
    check(2**13 // 256 == 32 and F(2*33, 2**32) < F(1, 1000), "truncation")
    check(AR.ln(F(255*101, 257*100))[0]*1000 > S, "jet slack")
    check(F(511, 2) > 255 and F(1023, 4)-F(511, 2) == F(1, 4)
          and 256-F(1023, 4) == F(1, 4), "three linear degrees")
    # Average Lambda. At k=0 use the integral, otherwise the upper half.
    coef = F(3, 4)*F(AR.ln(F(300, 101))[0], S)-F(199, 400)
    check(coef / LN2HI / 28 > F(1, 64), "average at P=1/4")
    check(2-F(1, 2) > F(101, 100), "half interval ratio")
    check(F(1, 2) > F(30, 64) and F(1, 2) > F(2, 64), "affine lower bound")
    check(F(2, 2**14-1) < F(1, 2*4095), "genus with dyadic k")
    check(F(1, 2)-F(1, 12) == F(5, 12), "slope integral")
    margin = F(5, 12*64)-F(4, 3)*F(4, 4095)
    check(margin > F(1, 200) and 200*16 == 3200 and 3200 == 4*800, "all-p gain")
    check(F(1, 2) < 1-F(1, 4), "window cap")
    # k >= 24, I >= k - 3/2. The terms k*2^-k decrease.
    check(F(24, 2**24) + (1+F(AR.ln(F(101, 100))[1], S))/LN2LO < F(3, 2),
          "integral loss")
    check(F(4, 2**10-1) < F(1, 250), "high noise genus")
    check(2*(1+F(1, 24)) == F(25, 12) and 2*(10-1) == 18, "k bound")
    ave = (24-F(3, 2))/(F(25, 12)*24+18)
    check(ave == F(45, 136) and 18+F(3, 2)*F(25, 12) > 0, "average monotonicity")
    scale = F(249, 250)**3/(6*LN2HI*(1-ave))
    check((1-F(1, 24**2))*scale > F(35, 100) and 2*(F(1, 2**24))**2 < 1,
          "high noise target with finite-design slack")
    check(1/(3*LN2HI) > F(48089, 100000) and 1/(3*LN2LO) < F(48090, 100000),
          "limiting coefficient enclosure")
    # A coordinate subspace as an arbitrary list.  The bound e<3 follows by ln(3)>1.
    check(AR.ln(F(3))[0] > S and 3*(1 + 767*100) < 2**18, "subspace size")
    check(256+F(511,2)*2 == 767 and F(100*log2_interval(F(200, 101))[0], S) > 26,
          "admissible scale and exponent of the subspace")
    check(comb(76700+1,1) == 76701 and 26-18 == 8, "subspace rank bound")
    # The general inequality I/b<1/2 follows from 1/P<=sqrt(q).
    for k in list(range(24, 201)) + [255, 512, 1024, 4096]:
        c = 10+(k//24).bit_length()-1
        check(24*2**(c-10) <= k < 24*2**(c-9) and c <= 10+F(k-24, 24),
              "high noise field")
        frac = (k-F(3, 2))/(2*(k+c))
        check(ave <= frac < F(1, 2), "dyadic coefficient")
        # Strictly below the limiting rate by a factor (1-1/k^2).
        cert = (1-F(1, k*k))*(1-F(4, 2**c-1))**3/(6*LN2HI*(1-frac))
        check(cert > F(35, 100), "attainable high-noise constant")
    print("Symbolic constants and high-noise lower bound passed")


def rate_grid():
    # Numerical cross-checks, separate from the analytic uniform bounds.
    samples = set(F(j, 1000) for j in range(1, 500))
    for k in [1, 2, 5, 16, 23, 24, 25, 48, 96, 200]:
        samples.update([F(1, 2**(k+2)), (1-F(1, 2**k))/2])
    for p in sorted(samples):
        delta = 1-2*p
        k = (delta.denominator//delta.numerator).bit_length()-1
        check(F(1, 2**(k+1)) < delta <= F(1, 2**k), "k range")
        bits = 124+4*k+max(0, p.denominator.bit_length()-p.numerator.bit_length())
        ar = Dyadic(bits)
        unit = ar.one
        base = ar.integral(p, p)
        check(base[0] > 0, "positive baseline")
        if p >= F(1, 4):
            rr = ar.integral_log(p, p)
            check(max(base[0], rr[0]) <= min(base[1], rr[1]), "independent integrals")
        P, b = delta/4, 28+2*k
        D = times(ar.binary_units(ar.ln((1-p)/p)), p)
        gamma = F(2, 2**(b//2)-1)
        weight = minus(times(ar.ln((1-P)/(P*F(101, 100))), 1-P),
                       ar.point(1-F(201, 100)*P))
        av = times(ar.binary_units(weight), F(1, b))
        check(F(unit, 64) < av[0] <= av[1] < unit//2 and gamma < delta/4095, "window")
        W = minus(ar.capacity(p), ar.capacity(p/(1-P)))
        check(W[0] > 0 and W[1] <= D[1]*P/(1-P), "width")
        gain = minus(times(ar.product(av, D), P*P*F(5, 12)), times(W, gamma))
        check(gain[0] > D[1]*delta**2/3200 and D[0]*delta**2/3200 > p*base[1]/800, "relative and absolute")
    check(len(samples) == 516, 'grid sample count')
    print("All-p interval cross-checks:", len(samples), "radii")


def window_slack(t):
    return F(17, 2000)*(1-t/F(9, 25))**2+F(1, 4000)


def menu():
    rows = []
    check(2*F(17, 2000) < F(9, 25), "increasing pole cap")
    for i in range(1, 192):
        beta = F(i, 192)
        row = []
        for k in range(1, 37):
            t = F(k, 100)
            cap = t+window_slack(t)
            r = (beta/cap-1)*F(100, 101)
            if r <= 1:
                continue
            check(F(201, 100)*cap < beta and beta/cap <= 2**13, "joint pole condition")
            ell = log2_interval(r)[0]//26
            check(0 < ell < S//2, "positive exponent")
            row.append((k*10, ell))
        rows.append(row)
    return rows


def show(value, digits=12):
    def decimal(n):
        return str(n//10**digits)+"."+str(n%10**digits).zfill(digits)
    return "["+decimal(value[0]*10**digits//S)+", "+decimal(ceildiv(value[1]*10**digits, S))+"]"


def check_printed_bounds(interval, lower):
    """Check both endpoints of a width-10^-12 enclosure from the tables."""
    check(lower*S < interval[0]*10**12 <= interval[1]*10**12 < (lower+1)*S,
          "printed enclosure")


def sample_certificate(p, target, rows):
    # The poles t+z_j vary continuously within each of 360 cells.
    # All intervals use integer endpoints in units 2^-112.
    ts = [F(j, 1000) for j in range(361)]
    aa = [p/(1-t) for t in ts]
    xx = [AR.capacity(a) for a in aa]
    baseline = AR.integral_log(p, p)
    if p == F(1, 4):
        other = AR.integral_power(p, p)
        check(max(baseline[0], other[0]) <= min(baseline[1], other[1]), "baseline crosscheck")
    gamma = F(2, 8191)
    check(gamma == F(2, 2**13-1), "joint genus")
    gain = (0, 0)
    for j in range(360):
        right = j+1
        den = times(log2_interval((1-aa[j])/aa[j]), aa[right])[1]
        width = minus(xx[j], xx[right])
        check(width[0] > 0 and den > 0 and aa[right] < F(1, 2), "cell width / derivative")
        # Each term has scale S^2. Compare all 36 window ends.
        xv = xx[right][0]
        total = sum(max([0]+[lam*(xv-xx[k][1]) for k, lam in row if k > right])
                    for row in rows)
        u = AR.point(window_slack(ts[right]))[0]
        z = min(u, total//(192*den))
        check(z >= 0 and z*192*den <= total and F(z, S) <= window_slack(ts[right]),
              "certified bump")
        check(ts[right]+F(z, S) <= ts[right]+window_slack(ts[right]) < 1, "pole bound")
        gain = plus(gain, times(width, F(z, S)))
    gain = minus(gain, times(minus(xx[0], xx[-1]), gamma))
    result = plus(baseline, gain)
    check(result[0] > S*target and gain[0] > 0, "explicit target")
    gain_floor, rate_floor = {
        F(1, 10): (319320768, 252724914824),
        F(1, 5): (364554302, 81167550824),
        F(1, 4): (331268396, 42586547489),
    }[p]
    check_printed_bounds(gain, gain_floor)
    check_printed_bounds(result, rate_floor)
    print("p =", p, " B", show(baseline), " certified gain", show(gain), " sum", show(result))
    return result

# Finite-field examples. GF(16) uses X^4+X+1, with the GF(4) subfield.
def raw_mul(a, b):
    c = 0
    while b:
        if b & 1:
            c ^= a
        a <<= 1
        if a & 16:
            a ^= 19
        b >>= 1
    return c


GF = range(16)
MUL = [[raw_mul(row_num, col_num) for col_num in GF] for row_num in GF]
INV = [0] + [MUL[element].index(1) for element in range(1, 16)]


@lru_cache(None)
def power(a, n):
    c = 1
    while n:
        if n & 1:
            c = MUL[c][a]
        a = MUL[a][a]
        n >>= 1
    return c


SMALL = tuple(z for z in GF if power(z, 4) == z)
TRANSLATE = tuple(bytes(table)+bytes(240) for table in MUL)


def dot(v, w):
    assert len(v) == len(w)
    value = 0
    for a, b in zip(v, w):
        value ^= MUL[a][b]
    return value


def eval16(poly, x):
    value = 0
    for c in reversed(poly):
        value = MUL[value][x] ^ c
    return value


def echelon(rows):
    # Store one field entry per byte. Translation scales each entry and
    # integer XOR adds two vectors over this characteristic-two field.
    basis = {}
    for row in rows:
        data = bytes(row)
        v = int.from_bytes(data, "little")
        while v:
            idx = ((v & -v).bit_length()-1)//8
            elt = (v >> (8*idx)) & 255
            if idx not in basis:
                basis[idx] = v.to_bytes(len(data), "little").translate(TRANSLATE[INV[elt]])
                break
            v ^= int.from_bytes(basis[idx].translate(TRANSLATE[elt]), "little")
    return basis


def kernel(rows, width):
    basis = echelon(rows)
    out = []
    for free in range(width):
        if free not in basis:
            v = [0]*width
            v[free] = 1
            for idx in sorted(basis, reverse=True):
                v[idx] = dot(basis[idx], v)
            check(all(dot(row, v) == 0 for row in basis.values()), "nullspace")
            out.append(v)
    return out


def rank(rows):
    return len(echelon(rows))


@lru_cache(None)
def monomials(degree):
    return [(i, total-i) for total in range(degree+1) for i in range(total+1)]


@lru_cache(None)
def lift2(x, y, degree):
    return tuple(MUL[power(x, i)][power(y, j)] for i, j in monomials(degree))


def lift3(x, y, z):
    return (1, x, y, z, MUL[x][x], MUL[x][y], MUL[x][z], MUL[y][y], MUL[y][z], MUL[z][z])


def split_and_graph():
    # The ideal (Z^2*(X+1), Z^2*(Y+1)) has a thick plane and a line.
    # On localizing at X,Y we have Z^2=0. At X,Z or Y,Z the ideal is
    # the unit ideal. The normal forms of 16th powers leave only X,Y terms.
    generators = ((1, 0, 2), (0, 1, 2))
    exps = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0),
            (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2))
    killed = [col_num for col_num, triple in enumerate(exps) if 16*triple[2] >= 2]
    check(killed == [3, 6, 8, 9], "localized radicals")
    for idx in killed:
        exp = tuple(16*component for component in exps[idx])
        # The cleared XY identity for Z^(16e) uses X+1. Clearing
        # XZ and YZ uses the two generating polynomials themselves.
        check(exp[2] >= 2 and all(exp[2] >= term[2] for term in generators),
              "cleared monomial divisibility")
    high, low, graph = set(), set(), set()
    for x, y, z in product(GF, repeat=3):
        zsq = MUL[z][z]
        gx, gy = MUL[zsq][x ^ 1], MUL[zsq][y ^ 1]
        pt = (x, y, z)
        if power(x, 8) ^ power(y, 64) ^ power(z, 512) == 0:
            graph.add(pt)
        if gx == gy == 0:
            col = lift3(x, y, z)
            if all(power(col[term_index], 16) == 0 for term_index in killed):
                high.add(pt)
            if x == 1 and gx == gy == 0:
                low.add(pt)
            check(pt in high or pt in low, "joint algebraic branches")
    check(rank(lift3(*entry) for entry in high) == 6 and len(high) == 256, "high rank")
    check(len(graph) == len({(a, b) for a, b, _ in graph}) == 256, "parity graph")
    check(len(low & graph) <= 2 and low & graph, "exceptional graph intersection")
    check(all((1, 1, v) in low for v in GF), "entire exceptional line covered")
    # An example with dependencies on the removed line and all plane hits kept.
    dictionary = {(1, 1, a) for a in range(1, 8)} | {(0, 1, 0), (2, 3, 0)}
    check(len(high & dictionary) == 2 and (dictionary-high) <= low, "pruning split")
    deficit = len(dictionary) - rank(lift3(*entry) for entry in dictionary)
    check(deficit == 4, "unavoidable dependent columns")
    for size in range(len(dictionary)+1):
        for subset in combinations(dictionary, size):
            check(size-rank(lift3(*entry) for entry in subset) <= deficit, "hereditary deficit")
    # Normalize the minimum-valuation minor at a local parameter 0.
    for point in range(1, 16):
        old = [[point, 1, 0], [0, point, MUL[point][point]]]
        new = [[1, 0, 1], [0, 1, point]]
        check(rank(old+new) == 2, "simultaneous row normalization")
    check(kernel([[1, 0, 1], [0, 1, 0]], 3) == [[1, 0, 1]], "specialization")
    # Distinct weights after the leading-term tie.
    for size in range(2, 6):
        weights = [8**offset for offset in range(size)]
        orders = {sum(weights[axis] for axis in word) for length in range(4)
                  for word in combinations_with_replacement(range(size), length)}
        check(len(orders) == comb(size+3, 3), "graph monomial separation")
    print("Dimension-two localization, exceptional line, specialization and graph passed")

# Binary polynomials (bits, lowest coefficient first) for exact identities.
def bmul(a, b):
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
    return result


def bpow(a, n):
    result = 1
    while n:
        if n & 1:
            result = bmul(a, result)
        n >>= 1
        a = bmul(a, a)
    return result


def bdivide(a, b):
    quot = 0
    while a.bit_length() >= b.bit_length():
        shift = a.bit_length()-b.bit_length()
        quot ^= 1 << shift
        a ^= b << shift
    return quot, a


def beval(a, v):
    return eval16([(a >> idx) & 1 for idx in range(a.bit_length())], v)


def tower_filter():
    # q=4, b2=2, y^2+y=x^2/(x+1), m2=2, genus 1.
    # f=(A+B*y)/S^2. Test membership of f^64 in the trace bound space eq:ambient
    # by using the two coordinates of y^64=y+sum_{i=0}^5 Phi(x)^(2^i).
    j0 = 2
    j1 = 2*j0+2+2*2*3*j0
    check(j1 == 30 and 4**2 <= j1 < 64, "Frobenius cutoff")
    x = 2
    den = bpow(6, j0)
    denom = bpow(3, 32)
    full_den = bmul(bpow(den, 63), denom)
    numerator = 0
    for i in range(6):
        term = 1 << i
        numerator ^= bpow(3, 32-term) << (2*term)
    check(bmul(3, 2) == 6 and bmul(4, 6) == bmul(3, 8), "two formulas for Phi")
    # (1/x + 1/S(x))=1/(x+1) and Phi(x)+x=x/(x+1).
    check(bmul(6 ^ x, 3) == bmul(6, x) and 4 ^ bmul(x, 3) == x, "local pole parts")
    # At x=1 the numerator of Phi(x)+1/S(x) vanishes.
    check(bdivide(8 ^ 1, 3)[1] == 0, "translation at nonzero residue")
    for height in range(10):
        max_in = 2*j0+ceildiv(height+j0, 2)
        max_out = 2*j0+ceildiv(64*height+j0, 2)
        cols = []
        for kind in (0, 1):
            for degree in range(max_in+1):
                # Common denominator after clearing S^2 from desired coefficients.
                first = (denom if kind == 0 else numerator) << (64*degree)
                second = (0 if kind == 0 else denom) << (64*degree)
                bad = []
                for part in (first, second):
                    quo, rem = bdivide(part, full_den)
                    check(bmul(quo, full_den) ^ rem == part, "Euclidean division")
                    high = quo >> (max_out+1)
                    bad.extend([rem, high])
                cols.append(bad)
        conditions = []
        for axis in range(4):
            length = max(col[axis].bit_length() for col in cols)
            for bit in range(length):
                conditions.append([(col[axis] >> bit) & 1 for col in cols])
        kept = kernel(conditions, 2*(max_in+1))
        # A known basis is 1,x,... (orders 0,2,...) and (x+1)y*x^i (3,5,...).
        known = []
        for pole_order in range(height+1):
            if pole_order == 1:
                continue
            if pole_order % 2:
                vec = bmul(den, 3) << (max_in+1+(pole_order-3)//2)
            else:
                vec = den << (pole_order//2)
            known.append([(vec >> k0) & 1 for k0 in range(2*(max_in+1))])
        check(len(kept) == rank(known+kept) == rank(known) == max(1, height),
              "Frobenius one-point filter equals known basis")
    print("One-point Frobenius filter agrees with genus-one bases through degree 9")


def S_map(value, b):
    return power(value, b) ^ value


def phi(value, b):
    num = power(value, b)
    den = power(value, b-1) ^ 1
    check(den != 0, "good chart")
    return MUL[num][INV[den]]


def tower_points():
    check(len(SMALL) == 4 and {power(2, idx) for idx in range(15)} == set(range(1, 16)),
          "finite fields")
    for b in (2, 4):
        sub = [x for x in GF if S_map(x, b) == 0]
        check(len(sub) == b, "step kernel")
        for source in GF:
            orbit = [source ^ translate for translate in sub]
            for i in range(b):
                for j in range(b):
                    trace = 0
                    for y in orbit:
                        trace ^= MUL[power(y, i)][power(y, b-1-j) ^ int(j == 0)]
                    check(trace == int(i == j), "trace dual step")
        for v in GF:
            if v not in sub:
                check(MUL[phi(v, b)][S_map(v, b)] == power(v, b+1), "norm/trace")
                check(INV[phi(v, b)] == S_map(INV[v], b), "reciprocal identity")
                for c in sub:
                    check(S_map(MUL[power(c, 2)][INV[v]], b)
                          == MUL[power(c, 2)][INV[phi(v, b)]], "shift cancellation")
    # A degree-four extension given by two steps, verifying transitivity.
    pts3 = [(p1, p2, p3) for p1, p2, p3 in product(SMALL, repeat=3)
            if p1 not in (0, 1) and S_map(p2, 2) == phi(p1, 2)
            and S_map(p3, 2) == phi(p2, 2)]
    check(len(pts3) == 8, "complete splitting at height 3")
    for a0 in SMALL:
        if a0 in (0, 1):
            continue
        for i, j, u, v in product(range(2), repeat=4):
            trace = 0
            for coord, y, z in pts3:
                if coord == a0:
                    term = MUL[power(y, i)][power(z, j)]
                    dual = MUL[power(y, 1-u) ^ int(u == 0)][power(z, 1-v) ^ int(v == 0)]
                    trace ^= MUL[term][dual]
            check(trace == int((i, j) == (u, v)), "product trace dual")
    # Expansion through order 12 at the genus-one split places.
    for x0, y0 in product(SMALL, repeat=2):
        if x0 in (0, 1) or S_map(y0, 2) != phi(x0, 2):
            continue
        coeffs, rhs = [y0], [phi(x0, 2)]
        for i in range(1, 13):
            rhs.append(MUL[INV[x0 ^ 1]][rhs[-1] ^ int(i == 2)])
            coeffs.append(rhs[i] ^ (power(coeffs[i//2], 2) if i % 2 == 0 else 0))
        for n in range(13):
            sq = 0
            for j in range(n+1):
                sq ^= MUL[coeffs[j]][coeffs[n-j]]
            check(sq ^ coeffs[n] == rhs[n], "step expansion")
            num = MUL[rhs[n]][x0 ^ 1] ^ (rhs[n-1] if n else 0)
            check(num == (power(x0, 2) if n == 0 else int(n == 2)), "Phi expansion")
    # Degree-two information place over GF(4) on the genus-one curve.
    good = {(p1, p2) for p1, p2 in product(GF, repeat=2)
            if p1 not in SMALL and S_map(p2, 2) == phi(p1, 2)}
    orbits = {frozenset(((p1, p2), (power(p1, 4), power(p2, 4)))) for p1, p2 in good}
    check(good and 2*len(orbits) == len(good) and all(s <= good for s in orbits),
          "auxiliary orbits")
    for pair in orbits:
        u, v = min(pair)
        check({val ^ MUL[fac][u] for val, fac in product(SMALL, repeat=2)} == set(GF),
              "information-place surjectivity")
    for b in (2, 4, 16):
        for a in range(3, 7):
            count = (b*b-b)*b**(a-1)
            check(count == b**(a+1)-b**a and F(b**a, count) == F(1, b-1), "tower")
            for ratio in (1, 2):
                large = b**ratio
                if (a+1) % ratio or a+1 < 2*ratio:
                    continue
                height = (a+1)//ratio-1
                large_count = (large*large-large)*large**(height-1)
                check(large_count >= count and F(large**height, count) == F(b, large*(b-1)),
                      "synchronized tower heights")
                for width in (16, 27):
                    for nbits in (width*count, (width+1)*count-1):
                        new_width = ceildiv(nbits, count)
                        n = nbits//new_width
                        check(n <= count and n+1 > count*F(width, width+1), "width rounding")
        for e1 in (1, b, b*b):
            check(2*(b-1)+b*2*(e1-1) == 2*(e1*b-1), "different transitivity")
    print("Tower splitting, duals, expansion, synchronized lengths and information places passed")


def folded():
    # GF(16), three blocks, k1=5, a1=2, degree<3, L1=2.
    w, limit, b = 4, 8, 3
    check(limit == (2*3*w)//3 and 3*limit+2+b > 2*3*w and limit+b-1 < 3*w,
          "folded interpolation inequalities")
    powers = [power(2, i) for i in range(15)]
    code = {}
    for f in product(GF, repeat=3):
        flat = [eval16(f, x) for x in powers]
        code[f] = tuple(tuple(flat[offset:offset+5]) for offset in (0, 5, 10))
    example_messages = [(1, 2, 3), (4, 5, 6), (2, 4, 8)]
    for mode in range(4):
        lists = [{code[example_messages[0]][block], code[example_messages[1]][block]} for block in range(3)]
        if mode >= 1:
            lists[2] = {code[example_messages[0]][2], code[example_messages[2]][2]}
        if mode >= 2:
            lists[1] = {code[example_messages[1]][1]}
        if mode == 3:
            lists[0] = set()
        rows = []
        for block_index, choices in enumerate(lists):
            for word in choices:
                for u in range(w):
                    xs = [power(powers[5*block_index+u], exponent) for exponent in range(11)]
                    rows.append(xs+[MUL[value][z] for value in word[u:u+2] for z in xs[:9]])
        forms = kernel(rows, 29)
        check(forms and all(dot(row, forms[0]) == 0 for row in rows), "fold interpolation")
        poly = forms[0]
        found, direct = set(), set()
        dimension_count = 0
        for msg, coded in code.items():
            coeffs = poly[:11]
            for shift, coeff in enumerate((poly[11:20], poly[20:29])):
                for idx, item in enumerate(msg):
                    term = MUL[item][power(2, shift*idx)]
                    for pos, number in enumerate(coeff):
                        coeffs[idx+pos] ^= MUL[term][number]
            hits = all(chunk in choices0 for chunk, choices0 in zip(coded, lists))
            if hits:
                direct.add(msg)
            if not any(coeffs):
                dimension_count += 1
                if hits:
                    found.add(msg)
        check(found == direct and len(found) == (2, 1, 0, 0)[mode], "full agreement")
        check(dimension_count <= 16 and len(found) <= 2, "folded output bound")
    print("Folded full-agreement interpolation vs 4096 messages on four inputs passed")


def table_counting():
    # Four projected labels, two completions each, fixed-size samples.
    for count in range(9):
        histogram = {}
        for sample in combinations(range(8), count):
            labels = frozenset(v//2 for v in sample)
            histogram[labels] = histogram.get(labels, 0)+1
        for size in range(5):
            masses = {histogram.get(frozenset(klass), 0) for klass in combinations(range(4), size)}
            check(len(masses) == 1, "uniform distinct projected set")
        check(sum(histogram.values()) == comb(8, count), "label classes")
    # Hypergeometric factorial-moment tail versus sampling with replacement.
    for ball in range(1, 9):
        for size in range(1, 9):
            weights = [comb(ball, i)*comb(8-ball, size-i) for i in range(size+1)]
            check(sum(weights) == comb(8, size), "hypergeometric normalization")
            for cut in range(1, size+1):
                moment = sum(mass*comb(idx, cut) for idx, mass in enumerate(weights))
                check(sum(weights[cut:]) <= moment
                      <= comb(8, size)*comb(size, cut)*F(ball, 8)**cut, "subset tail")
    for bits in range(1, 27):
        volume = 0
        for radius in range(bits//2+1):
            volume += comb(bits, radius)
            check(volume * radius**radius * (bits-radius)**(bits-radius)
                  <= bits**bits, "binomial entropy volume")
    # Down-set assertion for every subset of a 2x2x2 binary cube.
    cube = list(product((0, 1), repeat=3))
    ordered = sorted(cube, key=lambda ex: (sum(ex), ex))
    for mask in range(256):
        pts = [pt for idx, pt in enumerate(cube) if mask & (1 << idx)]
        rows, kept = [], set()
        for mon in ordered:
            row = [int(all(deg <= coord for deg, coord in zip(mon, pt))) for pt in pts]
            if rank(rows+[row]) > len(rows):
                rows.append(row)
                kept.add(mon)
        check(len(rows) == len(pts), "finite interpolation")
        for big in kept:
            for small in ordered:
                if all(aa <= bb for aa, bb in zip(small, big)):
                    check(small in kept, "graded footprint is downward closed")
    print("Projected uniformity, hypergeometric tails, volumes and down-sets passed")


def jet(z, deg, a, b):
    x, y = z
    return [MUL[power(x, i-a)][power(y, j-b)] if i >= a and j >= b and
            comb(i, a)*comb(j, b) % 2 else 0 for i, j in monomials(deg)]


def local_jets():
    # Jets on the line y=pi*x, with entries in GF(16)[pi]/pi^2.
    points = [(0, 0), (1, 0), (2, 0), (3, 1)]
    orders = [(0, 0), (1, 0), (0, 1)]
    prior = []
    for z in points:
        new = [jet(z, 4, a, b) for a, b in orders]
        check(rank(prior+[new[0]]) == rank(prior)+1, "greedy value separator")
        prior.extend(new)
    full = [jet(z, 5, a, b) for z in points for a, b in orders]
    check(rank(full) == len(full) == 12, "jet independence")
    # Flat columns of the span are grouped by exponent of x after substitution.
    def ring_columns(deg):
        basis = []
        for idx in range(deg+1):
            for offset in (0, 1):
                basis.append([int(i+j == idx and j+offset == pi)
                              for pi in (0, 1) for i, j in monomials(deg)])
        check(rank(basis) == 2*(deg+1), "free local lattice")
        return basis
    def lifted(z, deg):
        g = [jet(z, deg, a, b) for a, b in orders]
        zero = [0]*len(g[0])
        return [v+zero for v in g]+[zero+v for v in g]
    low = ring_columns(5)
    high = ring_columns(9)
    intersections = 0
    for z in points:
        jlo, jhi = lifted(z, 5), lifted(z, 9)
        i1 = len(low)+len(jlo)-rank(low+jlo)
        i2 = len(high)+len(jhi)-rank(high+jhi)
        check(0 <= i2 <= i1 and rank(jlo) == rank(jhi) == 6, "injective projection of jets")
        intersections += i1
        for dx in GF:
            x, y = z
            value = list(lift2(x, y, 5))
            slope = [MUL[dx][vx] ^ MUL[x][vy] for vx, vy in
                     zip(jet(z, 5, 1, 0), jet(z, 5, 0, 1))]
            flat = value+slope
            check(rank(jlo+[flat]) == len(jlo), "jet expansion")
            check((rank(low+[flat]) == len(low)) == (y == 0), "line hit")
    check(0 < intersections <= len(low) < len(high), "sum of local costs")
    # Test Hasse terms through degree 2 against direct truncated multiplication.
    for x, y, dx, dy in product(SMALL, repeat=4):
        terms = [0]*len(monomials(6))
        for a, b in [(2, 0), (1, 1), (0, 2)]:
            weight = MUL[power(dx, a)][power(dy, b)]
            terms = [old ^ MUL[weight][new] for old, new in zip(terms, jet((x,y), 6, a, b))]
        for item, (i, j) in zip(terms, monomials(6)):
            r0, r1, r2 = 1, 0, 0
            for v, h in [(x, dx)]*i+[(y, dy)]*j:
                r0, r1, r2 = MUL[r0][v], MUL[r1][v] ^ MUL[r0][h], MUL[r2][v] ^ MUL[r1][h]
            check(item == r2, "second Hasse coefficient")
    print("Separators, Hasse jets and local intersection costs passed")


def growth_example():
    # Enumerate the subspaces of degree <= 2 in F_2[x,y]/(xy).
    def span(words):
        basis = {}
        for v in words:
            while v:
                i = v.bit_length()
                if i in basis:
                    v ^= basis[i]
                else:
                    basis[i] = v
                    break
        out = {0}
        for value in basis.values():
            out |= {z ^ value for z in out}
        return frozenset(out)
    def mult(v, axis):
        # Order 1,x,y,x^2,y^2,...
        h = sum(1 << j for j in range(axis, 20, 2))
        return ((v & 1) << axis) ^ ((v & h) << 2)
    def step(vectors):
        return span([w for v in vectors for w in [v, mult(v, 1), mult(v, 2)]])
    spaces = {frozenset([0])}
    for _ in range(5):
        spaces |= {span(list(s)+[u]) for s in spaces for u in range(1, 32) if u not in s}
    spaces.remove(frozenset([0]))
    dim = lambda w: len(w).bit_length()-1
    ratio = min(F(dim(step(s)), dim(s)) for s in spaces)
    for s in spaces:
        sv = step(s)
        if dim(sv) == ratio*dim(s):
            for _ in range(2):
                newer = step(sv)
                check(dim(newer) <= ratio*dim(sv), "commuting multiplication bound")
                sv = newer
            check(dim(sv) >= 4, "one free coordinate")
    print("Multiplication growth on the union of two axes passed")


def fixed_code():
    # Extension-stable [4,2] RS code over GF(4), lists of size two over GF(16).
    rows = [[1, x] for x in SMALL]
    check(all(rank([a, b]) == 2 for a, b in combinations(rows, 2)), "short code pairs")
    # Every pattern of collisions among three words forces two words equal.
    for collisions in product(range(3), repeat=4):
        check(any(rank([row for row, j in zip(rows, collisions) if j == color]) == 2
                  for color in range(3)), "row collision pattern")
    words = {m: tuple(dot(row, m) for row in rows) for m in product(GF, repeat=2)}
    for src in [((2, 7), (0, 3)), ((9, 6), (14, 12)), ((1, 11), (0, 0))]:
        lists = [{words[msg][i] for msg in src} for i in range(4)]
        recovered = {msg for msg, code in words.items() if all(a in li for a, li in zip(code, lists))}
        check(recovered == set(src), "extension full list recovery")
    # A sample of the actual short-code union bound, with L=2, t=9, D=32, k=24.
    error = F(1, 16**8) + F(16**(24*9)*(16**2*2**9)**32, 16**(32*9))
    # Here 16 is too small for this crude bound. Increase the design field.
    check(error > 1, "use of a sufficiently large field")
    q0 = 2**64
    check(F(1, q0**8)+F((2**9)**32, q0**(9*8-2*32)) < 1, "short-code union bound")
    print("Fixed code over a subfield, collision patterns and extension lists passed")


@lru_cache(None)
def entropy_piece(v):
    return (0, 0) if not v else times(AR.ln(1/v), v)


def entropy_nats(vals):
    aa = (0, 0)
    for v in vals:
        aa = plus(aa, entropy_piece(v))
    return aa


def partial_sums(data):
    ans = [F(0)]
    for value in data:
        ans.append(ans[-1]+value)
    return ans


def entropy_check():
    count = 0
    for r in [F(1, 2), F(2, 3), F(4, 5)]:
        for q in [4, 6]:
            geom = []
            for length in range(1, q+1):
                law = tuple((1-r)*r**j/(1-r**length) for j in range(length))
                check(sum(law) == 1 and sum(j*t for j, t in enumerate(law)) ==
                      r/(1-r)-length*r**length/(1-r**length), "truncated mean")
                entropy = entropy_nats(law)
                formula = plus(AR.ln((1-r**length)/(1-r)),
                               times(AR.ln(1/r), r/(1-r)-length*r**length/(1-r**length)))
                check(max(entropy[0], formula[0]) <= min(entropy[1], formula[1]), "geometric entropy")
                geom.append((law, entropy))
            g, hg = geom[-1]
            cg = partial_sums(g)
            for law, entropy in geom[1:-1]:
                check(entropy[0]*AR.ln(F(q))[0] > hg[1]*AR.ln(F(len(law)))[1], "entropy chord")
            for part in combinations_with_replacement(range(6), q):
                if not sum(part):
                    continue
                p = [F(z, sum(part)) for z in reversed(part)]
                cp = partial_sums(p)
                vals = [max(a,b) for a,b in zip(cp, cg)]
                # Upper hull, removing nondecreasing slope pairs.
                stack = []
                for idx in range(q+1):
                    while len(stack) >= 2:
                        i, j = stack[-2:]
                        if (vals[j]-vals[i])*(idx-j) > (vals[idx]-vals[j])*(j-i):
                            break
                        stack.pop()
                    stack.append(idx)
                w = []
                for i, j in zip(stack, stack[1:]):
                    w += [(vals[j]-vals[i])/(j-i)]*(j-i)
                cw = partial_sums(w)
                check(cw[-1] == 1 and all(u >= a for u, a in zip(cw, vals)), "stochastic bounds")
                contacts = [j for j in range(q+1) if cp[j] == cw[j]]
                for i,j in zip(contacts, contacts[1:]):
                    check(all(r*w[k] <= w[k+1] <= w[k] for k in range(i,j-1)), "ratio bound")
                    partial = partial_sums(w[i:j])
                    test = partial_sums(geom[j-i-1][0])
                    check(all(a <= b*partial[-1] for a,b in zip(partial,test)), "majorization")
                if p[0] != 1 and p[-1] != p[0]:
                    check(entropy_nats(w)[0]*AR.ln(F(q))[0] > hg[1]*entropy_nats(p)[1],
                          "conditional entropy comparison")
                count += 1
    check(count == 1758, "entropy sample count")
    print("Conditional entropy, domination and contact intervals:", count, "laws")


def ring_intersection(cols, jets):
    # Return actual vectors in the intersection of the two independent spans.
    rel = kernel(list(zip(*(cols+jets))), len(cols)+len(jets))
    return [[dot(a[:len(cols)], v) for v in zip(*cols)] for a in rel]


def row_example():
    # Parameter X, surface Y_2=X*Y_1. Compare the full ring equations with
    # imposing just top coefficients on each intersection module.
    m, t, big, n, hits = 2, 3, 7, 15, 12
    cap = (m*hits-big*2)//2
    check(cap == 5 and cap+big*2 < m*hits, "pole slack")
    mons = monomials(big)
    b = len(mons)
    pivots = [mons.index((j,0)) for j in range(big+1)]
    equations = []
    data = []
    for x in range(n):
        columns = []
        for deg in range(big+1):
            vals = [power(x,j) if i+j == deg else 0 for i,j in mons]
            dxs = [power(x,j-1) if j % 2 and i+j == deg else 0 for i,j in mons]
            columns.extend([vals+dxs, [0]*b+vals])
        check(rank(columns) == 2*(big+1), "moving span")
        z = 2 ^ MUL[3][x] ^ int(x >= hits)
        pair = [(z, MUL[x][z]), (z ^ 1, MUL[x][z ^ 1] ^ 1)]
        data.append(pair)
        check(rank([jet(point,t,a,c) for point in pair for a,c in [(0,0),(1,0),(0,1)]]) == 6,
              "direct sum of two jet spaces")
        costs = []
        for point in pair:
            js = [jet(point,big,a,c) for a,c in [(0,0),(1,0),(0,1)]]
            ext = [v+[0]*b for v in js]+[[0]*b+v for v in js]
            module = ring_intersection(columns, ext)
            check(rank(module) == len(module), "module basis")
            top, bottom = [], []
            for vec in module:
                check(rank(module+[[0]*b+vec[:b]]) == len(module), "module closure")
                top.append([MUL[power(x,k)][vec[b+i]] ^ (MUL[power(x,k-1)][vec[i]] if k%2 else 0)
                            for i in pivots for k in range(cap+1)])
                bottom.append([MUL[power(x,k)][vec[i]] for i in pivots for k in range(cap+1)])
            check(rank(top+bottom) == rank(top), "top coefficient suffices")
            equations.extend(top)
            costs.append(len(module))
        check(costs == [3,0] and sum(costs) <= m*(t+1), "local costs on moving surface")
    width = (cap+1)*(big+1)
    check(len(equations) == 45 < width == 48, "moving-surface interpolation count")
    forms = kernel(equations, width)
    check(forms, "surviving row")
    qualified = []
    for a, d in product(GF, repeat=2):
        values = [a ^ MUL[d][x] for x in range(n)]
        if sum((y, MUL[x][y]) in data[x] for x,y in enumerate(values)) < hits:
            continue
        qualified.append((a, d))
        for form in forms:
            poly = [0]*(big+cap+1)
            for i in range(big+1):
                for j in range(i+1):
                    if comb(i,j)%2:
                        coef = MUL[power(a,i-j)][power(d,j)]
                        for k in range(cap+1):
                            poly[k+j] ^= MUL[coef][form[i*(cap+1)+k]]
            check(not any(poly), "polynomial identity on target")
    check(qualified == [(2,3)], "coverage example")
    print("Local top-coefficient interpolation vs 256 linear messages passed")


# Linear construction. The uniform comparison uses inequalities on infinite
# rays. The independent interval checks below use their own rounding scheme.
def positive_ray(constant, slope, start=0, strict=True):
    """Certify constant+slope*x >= 0 (or > 0) on the entire indicated ray."""
    assert slope >= 0
    value = constant + slope * start
    assert value > 0 if strict else value >= 0


def check_all_radii():
    # k >= 0 and u = 2^k delta in (1/2, 1]. After cancelling 2^k,
    # v/P = 256/u in these units, sqrt(q) = 2^24.
    scale = 512
    shift = 24
    cap = F(1, scale)
    v = F(1, 2)
    assert 128 * 2 == v * scale and 2 * v * scale < 2**shift
    # L = (1-v)(k+1)/(2(k+24)). Check both affine numerators on [0,infinity).
    low, high = F(1, 96), F(1, 4)
    positive_ray((1 - v) - 2 * shift * low, (1 - v) - 2 * low, strict=False)
    positive_ray(2 * shift * high - (1 - v), 2 * high - (1 - v))
    assert high < 1 - cap and cap < v < 1
    # gamma/delta = 2/(u (2^24 - 2^(-k))). Worst corner is u=1/2, k=0.
    genus_factor = F(1, 2**21)
    assert F(4, 2**shift - 1) < genus_factor
    # In the positive measure -x'(s) ds the derivative ratio is bounded
    # below by (1-s/delta) >= 1-1/512 (log chord) and above by
    # 1/(1-s)^2 after normalizing by D. Inner integral >= s.
    # The primitive of 1/(1-s)^2 from zero is s/(1-s).
    chord = 1 - cap
    gain = low * chord / 2 - genus_factor * scale / (1 - cap)
    assert gain == F(511, 512 * 192) - F(512**2, 511 * 2**21)
    assert gain > F(1, 256)
    required = F(1, 2**26)
    assert cap**2 / 256 == required
    spare = cap**2 * gain - required
    assert spare > 0
    assert spare == F(52609, 13168369729536)
    # Both the suffix charge and subsequent finite losses can be assigned
    # 1/3 of this strict margin (in units D delta^2).
    assert cap**2 * gain - 2 * spare / 3 > required

    # Joint test. Write z=2^e for e >= 1. A=8z, T/m=64z+2,
    # v/P >= 128z. The rejection multiplier times the full set is <= 2^-d.
    positive_ray(-2, 128 - 64, 2)
    positive_ray(1, 8 - 2 * 4, 2)
    assert 8 < 128
    # High-noise plan. r=ceil(log_2 k) <= k/2 for k>=32:
    # 2^(k/2-1) >= k by induction, since (1+1/k)^2 < 2.
    assert 2**15 >= 32 and F(33, 32)**2 < 2
    positive_ray(-7, F(1, 2), 32)             # k-r-7 positive
    positive_ray(-1, 256 - 4 * 32, 32)        # 4/(256k-1) < 1/(32k)
    assert 128 == 2**7 and 2**8 > 2
    # For k>=32, r<=k/2 implies e/b >= (k/2-7)/(3k+16) >= 9/112.
    positive_ray(-7 * 112 - 9 * 16, 112 // 2 - 9 * 3, 32, strict=False)
    # Direct comparison of the linear high-noise target with the integral for every k>=32.
    # atanh(z) <= z/(1-delta^2) on [0,delta]. Divide both rates by
    # delta^3/(6 ln(2)) and use the worst endpoint in each factor.
    delta_max = F(1, 2**32)
    bz_max = 1 / ((1 - delta_max)*(1 - delta_max**2))
    high_min = F(31, 32) * (1-F(1, 1024))**3 / (1-F(31, 32)*F(9, 112))
    assert high_min > bz_max
    # lambda<1/2 and 1/2-lambda=(2r+15)/(2(k+r+8)).
    # Since k>2^(r-1), r/k <= r/2^(r-1) contracts per new r.
    assert F(6, 2 * 5) < 1
    print("All 0 < p < 1/2: gain / (D delta^2) >", required,
          "by rational inequalities. Pre-suffix surplus >=", spare)
    return spare


class Interval:
    """Closed rational interval with exact arithmetic on endpoints."""
    def __init__(self, a, b=None):
        self.lo = F(a)
        self.hi = F(a if b is None else b)
        assert self.lo <= self.hi

    def __add__(self, other):
        other = box(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-box(other))

    def __rsub__(self, other):
        return box(other) + (-self)

    def __mul__(self, other):
        other = box(other)
        ends = [a * b for a in (self.lo, self.hi)
                for b in (other.lo, other.hi)]
        return Interval(min(ends), max(ends))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = box(other)
        assert other.lo > 0
        return self * Interval(1 / other.hi, 1 / other.lo)


def box(x):
    return x if isinstance(x, Interval) else Interval(x)


UNIT = 1 << 196


def floor_units(x):
    return x.numerator * UNIT // x.denominator


def log_unit(x):
    # x in [1,2]. Use 2 atanh(z), with z in [0,1/3].
    x = F(x)
    assert 1 <= x <= 2
    z = (x - 1) / (x + 1)
    term, total = z, 0
    for j in range(64):
        total += floor_units(2 * term / (2 * j + 1))
        term *= z * z
    return Interval(F(total, UNIT), F(total + 64, UNIT) + 3 * term)


LN2 = log_unit(2)


def ln(x):
    x = F(x)
    assert x > 0
    e = x.numerator.bit_length() - x.denominator.bit_length()
    t = x / F(2)**e
    if t < 1:
        t *= 2
        e -= 1
    return log_unit(t) + e * LN2


def dilog(x):
    assert 0 <= x <= F(1, 2)
    term, total = x, 0
    for j in range(1, 201):
        total += floor_units(term / (j * j))
        term *= x
    return Interval(F(total, UNIT), F(total + 200, UNIT) + 2 * term)


LI_HALF = dilog(F(1, 2))


def capacity(x):
    return 1 + (x * ln(x) + (1 - x) * ln(1 - x)) / LN2


def blokh_zyablov(p):
    l = ln(p)
    correction = (l * l - LN2 * LN2) / 2 + dilog(p) - LI_HALF
    return capacity(p) - p * correction / LN2


def high_noise_integral(delta):
    # Independent integral using the high-noise series.
    # Coefficient of z^j in atanh(z)/(1-z) is the odd harmonic sum <= j.
    assert 0 < delta <= F(1, 2)
    total, odd = 0, F(0)
    power = delta**3
    for j in range(1, 193):
        if j % 2:
            odd += F(1, j)
        assert odd <= j
        total += floor_units(odd * power / ((j + 1) * (j + 2)))
        power *= delta
    return Interval(F(total, UNIT), F(total + 192, UNIT) + power / (1 - delta)) / LN2


def sample_rates(spare):
    # These examples catch normalization, endpoint and integration errors.
    known = {F(1, 10): 252405594055, F(1, 5): 80802996522,
             F(1, 4): 42255279093}
    linear_floor = {F(1, 10): 252405597078, F(1, 5): 80802998668,
                    F(1, 4): 42255280569}
    radii = set(known) | {F(i, 64) for i in range(1, 32)}
    for k in (1, 3, 7, 12, 24, 31, 32, 33, 40):
        radii.add(F(1, 2**(k+2)))
        for f in (F(1), F(5, 8)):
            radii.add((1 - f / 2**k) / 2)
    high = 0
    for p in sorted(radii):
        assert 0 < p < F(1, 2)
        delta = 1 - 2 * p
        k = 0
        while delta * 2**(k+1) <= 1:
            k += 1
        assert F(1, 2) < delta * 2**k <= 1
        base = blokh_zyablov(p)
        assert 0 < base.lo <= base.hi < capacity(p).lo
        if p in known:
            assert F(known[p], 10**12) < base.lo
            assert base.hi < F(known[p]+1, 10**12)
        if delta <= F(1, 2):
            second = high_noise_integral(delta)
            assert max(second.lo, base.lo) <= min(second.hi, base.hi)
        b, e = 2 * (k + 24), k + 1
        P, v = delta / 512, F(1, 2)
        root = 1 << (b // 2)
        assert 128 * 2**e <= v / P < root
        gamma = F(2, root - 1)
        L = (1 - v) * F(e, b)
        D = p * (ln(1 - p) - ln(p)) / LN2
        top = p / (1 - P)
        W = capacity(p) - capacity(top)
        assert W.lo > 0 and W.hi < D.lo * P / (1 - P)
        # Sharper integral of s(1-s/delta), using the actual endpoint loss.
        lower = base + L * D * (P**2/2 - P**3/(3 * delta)) - gamma * W
        margin = D * delta**2
        j = 1
        while F(2 * root, (root - 1) * root**j) >= spare * margin.lo / 3:
            j += 1
        suffix = F(2 * root, (root - 1) * root**j) * capacity(top)
        target = base + margin / 2**26
        if p in known:
            certified = linear_floor[p]
            assert certified < target.lo*10**12 <= target.hi*10**12 < certified+1
            # Recompute the new column with the independent dyadic implementation.
            base_dyadic = AR.integral(p, p)
            linear_dyadic = plus(base_dyadic, times(log2_interval((1-p)/p),
                                                    p * delta**2 / 2**26))
            check_printed_bounds(base_dyadic, known[p])
            check_printed_bounds(linear_dyadic, certified)
            assert max(target.lo*S, linear_dyadic[0]) <= min(target.hi*S, linear_dyadic[1])
            print("p =", p, " B + D delta^2 / 2^26", show(linear_dyadic))
        assert lower.lo - suffix.hi - spare * margin.hi / 3 > target.hi > base.hi
        if k >= 32:
            r = (k - 1).bit_length()
            b, e = 2 * (k + r + 8), k - r - 7
            v = F(1, k)
            root = 1 << (b // 2)
            assert 128 * 2**e <= v / delta < root
            assert F(2, root - 1) / delta < F(1, 32 * k)
            lam = F(e, b)
            assert 0 < lam < F(1, 2)
            high_target = box((1-v) * delta**3 * (1-v/32)**3) / (
                6 * LN2 * (1 - (1-v) * lam))
            assert base.hi < high_target.lo < high_target.hi < 2 * base.lo
            high += 1
    assert high
    assert len(radii) == 55 and high == 6
    print("Independent rational enclosures:", len(radii), "radii,", high,
          "with both rate plans")


# Share the field, power and inner-product operations with the preceding tests.
def lagrange(xs, z):
    weights = []
    for x in xs:
        w = 1
        for t in xs:
            if t != x:
                w = MUL[w][MUL[z ^ t][INV[x ^ t]]]
        weights.append(w)
    return tuple(weights)


def graph(x):
    # Two parity coordinates. Rows are (1,1,1) and (1,2,4).
    # Solve for powered entries, then invert their Frobenius maps.
    first = power(x, 8)
    second = MUL[MUL[1 ^ 4][first]][INV[2 ^ 4]]
    third = first ^ second
    y = power(second, 2**((-6) % 4))
    z = power(third, 2**((-9) % 4))
    return x, y, z


def graph_valid(triple):
    vals = [power(a, 1 << (3 * (i+1))) for i, a in enumerate(triple)]
    return dot(vals, (1, 1, 1)) == dot(vals, (1, 2, 4)) == 0


def parity(x):
    return bin(x).count("1") & 1


def apply_rows(rows, x):
    return sum(parity(r & x) << i for i, r in enumerate(rows))


def inverse_rows(rows):
    n = len(rows)
    a = [r | (1 << (n+i)) for i, r in enumerate(rows)]
    for i in range(n):
        j = next(t for t in range(i, n) if (a[t] >> i) & 1)
        a[i], a[j] = a[j], a[i]
        for t in range(n):
            if t != i and ((a[t] >> i) & 1):
                a[t] ^= a[i]
    assert all(r % (1 << n) == 1 << i for i, r in enumerate(a))
    return tuple(r >> n for r in a)


def make_matrix(n):
    rows = [1 << i for i in range(n)]
    for step in (1, 4, 7, 2):
        for i in range(n):
            rows[i] ^= rows[(i + step) % n]
    return tuple(rows)


def binary_rank(values):
    pivots = {}
    for x in values:
        while x:
            j = x.bit_length() - 1
            if j not in pivots:
                pivots[j] = x
                break
            x ^= pivots[j]
    return len(pivots)


# Genus-zero specialization with six information places, nine rational
# block places and two padding bits. It is used only for the finite tests.
INFO = tuple(range(6))
BLOCKS = tuple(range(6, 15))
FOLD_X = tuple(power(2, i) for i in range(4))
RIGHT = tuple(lagrange(INFO, x) for x in BLOCKS)
MATRIX = make_matrix(13)
INVERSE = inverse_rows(MATRIX)
N_BITS = 13 * len(BLOCKS) + 2


def encode_direct(msg):
    c0, c1 = msg & 15, msg >> 4
    vals = [c0 ^ MUL[c1][x] for x in FOLD_X]
    short = []
    for i in (0, 2):
        a, b = vals[i:i+2]
        short.extend((a, b, a ^ b))
    cols = tuple(zip(*(graph(z) for z in short)))
    result = 0
    for i, basis in enumerate(RIGHT):
        coords = [dot(basis, col) for col in cols]
        label = sum(a << (1 + 4 * j) for j, a in enumerate(coords))
        result |= apply_rows(INVERSE, label) << (13 * i)
    return result


WORDS = tuple(encode_direct(u) for u in range(256))


def Enc(u):
    return WORDS[u]


def row_product(u, generator):
    y = 0
    for i, row in enumerate(generator):
        if (u >> i) & 1:
            y ^= row
    return y


def distance(x, y):
    return bin(x ^ y).count("1")


def decode_toy(y, radius):
    # At most three bit errors leave at least six completely clean blocks.
    assert 0 <= radius <= len(BLOCKS) - len(INFO)
    data = {}
    for i, x in enumerate(BLOCKS):
        label = apply_rows(MATRIX, (y >> (13*i)) & 8191)
        if label & 1 == 0:
            data[x] = tuple((label >> (1 + 4*j)) & 15 for j in range(3))
    answers = set()
    for xs in combinations(data, len(INFO)):
        cols = tuple(zip(*(data[x] for x in xs)))
        free = []
        for z in INFO:
            weights = lagrange(xs, z)
            triple = tuple(dot(weights, col) for col in cols)
            if not graph_valid(triple):
                break
            free.append(triple[0])
        if len(free) != 6 or any(free[i] ^ free[i+1] != free[i+2] for i in (0, 3)):
            continue
        c1 = MUL[free[0] ^ free[1]][INV[FOLD_X[0] ^ FOLD_X[1]]]
        c0 = free[0] ^ MUL[c1][FOLD_X[0]]
        msg = c0 | (c1 << 4)
        if distance(y, Enc(msg)) <= radius:
            answers.add(msg)
    return answers


def check_linearity():
    assert len(SMALL) == 4 and {power(2, j) for j in range(15)} == set(range(1, 16))
    for a, b, c in product(range(16), repeat=3):
        assert MUL[a][b ^ c] == MUL[a][b] ^ MUL[a][c]
        assert graph_valid((a, b, c)) == ((a, b, c) == graph(a))
    for u, v in product(range(16), repeat=2):
        assert graph(u ^ v) == tuple(x ^ y for x, y in zip(graph(u), graph(v)))
    assert any(graph(MUL[2][x]) != tuple(MUL[2][a] for a in graph(x))
               for x in range(16))
    for t in range(8192):
        assert apply_rows(MATRIX, apply_rows(INVERSE, t)) == t
    generator = tuple(Enc(1 << i) for i in range(8))
    assert Enc(0) == 0 and binary_rank(generator) == 8
    assert len(set(WORDS)) == 256
    for u in range(256):
        assert Enc(u) == row_product(u, generator)
        assert Enc(u) >> (N_BITS-2) == 0
        for v in range(256):
            # In the binary message space u+v is bitwise XOR.
            assert Enc(u ^ v) == (Enc(u) ^ Enc(v))
    radius = N_BITS // 30
    assert radius == 3
    tests = [0, (1 << N_BITS)-1, Enc(63), Enc(144) ^ 15, Enc(151) ^ (1 << 118)]
    for i in range(12):
        err = (1 << (i % 13)) | (1 << (27+i)) | (1 << (60+2*i))
        tests.append(Enc(17*i) ^ err)
        tests.append(Enc(17*i) ^ err ^ (1 << 118))
    assert N_BITS == 119 and len(tests) == len(set(tests)) == 29
    for y in tests:
        exact = {u for u in range(256) if distance(Enc(u), y) <= radius}
        assert decode_toy(y, radius) == exact
    print("Binary generator rank 8. Enc(u+v) = Enc(u) XOR Enc(v) on all 65536 pairs.")
    print("Finite graph, folded evaluation, right inverse and inner matrix passed.")
    print("Exact toy lists agree with enumeration at", len(tests), "centers.")


def triangular(t):
    return [(j-i, i) for j in range(t+1) for i in range(j+1)]


def hasse(point, deg, order):
    """Return the Hasse coefficient columns on all formal monomials in 2 variables."""
    x, y = point
    xs = [power(x, i) for i in range(deg+1)]
    ys = [power(y, i) for i in range(deg+1)]
    mons = triangular(deg)
    for a, b in triangular(order-1):
        # The two binomial coefficients are odd exactly on these bit submasks.
        yield [MUL[xs[i-a]][ys[j-b]] if (a & i) == a and (b & j) == b else 0
               for i, j in mons]


def insert(basis, vector):
    v = list(vector)
    for j in range(len(v)):
        if not v[j]:
            continue
        if j not in basis:
            row = MUL[INV[v[j]]]
            basis[j] = [row[c] for c in v]
            return True
        row, table = basis[j], MUL[v[j]]
        v = [c ^ table[w] for c, w in zip(v, row)]
    return False


def jet_basis(points, deg, order):
    basis = {}
    for z in points:
        for col in hasse(z, deg, order):
            insert(basis, col)
    return basis


def check_grid():
    # Every subset of F_4^2. The maintained independent columns give
    # H_2. The same rank can be computed over F_16 by scalar extension.
    points = list(product(SMALL, repeat=2))
    vals = [next(hasse(z, 2, 1)) for z in points]

    def walk(i, basis, size):
        if i == len(points):
            assert len(basis) * 4**2 >= size * 2**2  # box rank bound, A = 1
            return 1
        count = walk(i+1, basis, size)
        extra = basis.copy()
        insert(extra, vals[i])
        return count + walk(i+1, extra, size+1)

    count = walk(0, {}, 0)
    assert count == 65536
    # Check the rejection rank bound for every set of up to three order-2 jets.
    cases = 0
    for n in range(4):
        for pts in combinations(points, n):
            basis = jet_basis(pts, 2, 2)
            rejected = [i for i, v in enumerate(vals) if not insert(basis.copy(), v)]
            assert len(rejected) * 4 <= len(basis) * 16
            assert len(basis) <= n * comb(3, 2)
            cases += 1
    assert cases == 697
    print("Value rank on", count, "grid subsets and", cases, "jet rejection sets passed.")


def affine_cut(h, x):
    return parity((h >> 1) & x) ^ (h & 1)


def check_separators():
    # A small binary 3-flat in F_4^2. No independence assumption on its four-cycles.
    points = [(SMALL[i & 3], (i >> 2) & 1) for i in range(8)]
    for x, y in product(range(8), repeat=2):
        assert points[x ^ y] == tuple(a ^ b for a, b in zip(points[x], points[y]))
    d, B0, A = 2, 3, 2
    cuts = [([x for x in range(8) if affine_cut(h, x) == 0],
             [x for x in range(8) if affine_cut(h, x) == 1]) for h in range(16)]
    for x, y in combinations(range(8), 2):
        assert sum(x in zero and y in one for zero, one in cuts) == 4
    m = d * 2**(B0-2)
    t = (4*A+1)*m
    for z in range(8):
        covered = [0]*8
        factors = 0
        for zero, one in cuts:
            if not zero or z not in one:
                continue
            basis = jet_basis([points[x] for x in zero], A*d, d)
            if insert(basis, next(hasse(points[z], A*d, 1))):
                factors += 1
                for y in zero:
                    covered[y] += d
        assert factors * A * d <= 4*A*m
        assert min(covered[y] for y in range(8) if y != z) >= m
    assert len(jet_basis(points, t, m)) == len(points)*comb(m+1, 2)
    # Also test rescaling on a univariate slice represented in two variables.
    for l in (1, 2, 3):
        pts = [(x, 0) for x in SMALL]
        order = 2*l
        assert len(jet_basis(pts, 4*order-1, order)) == len(pts)*comb(order+1, 2)
    print("All binary cuts on an 8-point flat, Hasse products and scaled jets passed.")


def check_shifts_and_maximality():
    # A prescribed 2-flat, a prescribed line inside, and a fixed affine
    # restriction there. Exhaust every extension of the line map into F_4.
    # Recover both conditional first moments separately, without assuming
    # two points on the newly exposed side are independent.
    xs = range(8)
    checks = 0
    for b, a in product(SMALL, repeat=2):
        line = {b, b ^ a}
        exp_in = 0
        for c in SMALL:
            plane = [b ^ (a if x & 1 else 0) ^ (c if x & 2 else 0) for x in range(4)]
            assert set(plane[:2]) == line
            exp_in += sum(z in line for z in plane[2:])
            # A rejection set chosen after exposure of the plane.
            rejected = set(plane)
            exp_out = 0
            for shift in SMALL:
                other = [z ^ shift for z in plane]
                assert other[0] ^ other[1] == a
                exp_out += sum(z in rejected for z in other)
            assert exp_out == len(plane)*len(rejected)
            checks += 1
        assert exp_in == 2*len(line)

    # On a univariate grid with sufficient degree the largest separable
    # subset of indexed points has exactly one index per distinct image.
    # Enumerate all binary-linear restrictions to F_4 and all subsets.
    # For each cut, compute the maximal lower-half subset without seeing
    # outside images, then test the omission bound on every bad C.
    nontrivial = 0
    for a, b, c in product(SMALL, repeat=3):
        images = [((a if x & 1 else 0) ^ (b if x & 2 else 0) ^
                   (c if x & 4 else 0)) for x in xs]
        sizes = [bin(m).count("1") for m in range(256)]
        g = [len({images[i] for i in xs if mask & (1 << i)}) for mask in range(256)]
        hard = [i for i in range(1, 256) if 3*g[i] <= sizes[i]]
        for h in range(2, 16):
            half = sum(1 << x for x in xs if not affine_cut(h, x))
            best = max((m for m in range(256) if m & ~half == 0 and
                        2*g[m] <= sizes[m]), key=lambda m: sizes[m])
            for subset in hard:
                missed = subset & half & ~best
                assert 3*sizes[missed] <= 2*sizes[subset]
                nontrivial += 1
    assert checks == 64 and nontrivial > 0
    # Also test omission regression on a 7-point restricted domain Y = {0..7}\{1},
    # where strictly positive omissions occur and every case obeys 3|missed| <= 2|C|.
    y_mask = 255 ^ (1 << 1)
    y_checks = 0
    y_pos_missed = 0
    for a, b, c in product(SMALL, repeat=3):
        images = [((a if x & 1 else 0) ^ (b if x & 2 else 0) ^
                   (c if x & 4 else 0)) for x in xs]
        sizes = [bin(m).count("1") for m in range(256)]
        g = [len({images[i] for i in xs if mask & (1 << i)}) for mask in range(256)]
        hard_y = [m for m in range(1, 256) if (m & ~y_mask) == 0 and 3*g[m] <= sizes[m]]
        for h in range(2, 16):
            half_y = sum(1 << x for x in xs if (y_mask & (1 << x)) and not affine_cut(h, x))
            best = max((m for m in range(256) if (m & ~half_y) == 0 and
                        2*g[m] <= sizes[m]), key=lambda m: sizes[m])
            for subset in hard_y:
                missed = subset & half_y & ~best
                assert 3*sizes[missed] <= 2*sizes[subset]
                y_checks += 1
                if missed:
                    y_pos_missed += 1
    assert y_checks == 5502 and y_pos_missed == 1008
    print("Nested fresh shifts,", nontrivial, "full-cube and", y_checks,
          f"restricted checks ({y_pos_missed} positive omissions) passed.")


def check_constants():
    # Explicit inequalities in the flag proof, factored to remove K0.
    assert F(1, 4) - 2*F(1, 32) >= F(1, 8)
    assert 32 * (F(1, 2**30) + F(1, 1024)) < F(1, 2)
    assert F(1, 2048) - F(4, 2**30) >= F(1, 4096)
    assert F(1, 2**30) < F(1, 2)
    # (2e+1)/2 - e > 0 on e >= 1. In a representative linear-image
    # calculation, check the logarithmic failure budget without forming
    # the huge powers in the tail estimate.
    positive_ray(F(1, 2), F(2, 2) - 1, 1)
    e, ratio, C0 = 3, 256, 5  # ratio=B0/d
    depth = 2 * ratio * (C0+1) + 1
    J = 2 * e + 1
    d = 1 << 27
    # log2(2/c0)=12+2*depth, log2(4096)=12.
    tail_log_bound = (J*(1+e*d)).bit_length() + depth*(24+2*depth-d//2)
    assert tail_log_bound < -C0*ratio*d
    # Sample outer growth at a starting order much larger than dimension.
    d, h, t, threshold = 12, 6, 2**30, 32
    assert 2**h > threshold
    rounds = 0
    while comb((t << rounds) + h, h) <= threshold**rounds * comb(t+d, d):
        rounds += 1
        assert rounds < 500
    assert rounds > 1
    print("Flag inequalities and variable-scale growth test passed.")


def check_projected_balls():
    # A miniature inverse table, one zero bit and one earlier prefix bit.
    # The next four bits are the window, followed by two hidden bits.
    m = list(make_matrix(8))
    # Put a column of weight three in the hidden part of the inverse so
    # some radius-two balls really contain two lifts of the same label.
    m[5], m[6] = m[6], m[5]
    inv = inverse_rows(m)
    words = [apply_rows(inv, t << 1) for t in range(128)]
    def pair(label):
        return (SMALL[label & 3], SMALL[label >> 2])

    checked = set()
    multi, repeated = 0, 0
    for center, prefix in product(range(256), range(2)):
        raw = [apply_rows(m, t) for t in range(256) if distance(t, center) <= 2]
        labels = [(z >> 2) & 15 for z in raw if z & 3 == (prefix << 1)]
        forward = [(t >> 1) & 15 for t in range(prefix, 128, 2)
                   if distance(words[t], center) <= 2]
        assert sorted(labels) == sorted(forward)
        repeated += (len(set(labels)) < len(labels))
        groups = []
        for label in sorted(set(labels)):
            jets = list(hasse(pair(label), 4, 2))
            for group, basis in groups:
                ext = basis.copy()
                if all(insert(ext, col) for col in jets):
                    basis.update(ext)
                    group.append(label)
                    break
            else:
                groups.append(([label], jet_basis([pair(label)], 4, 2)))
        assert sorted(v for g, _ in groups for v in g) == sorted(set(labels))
        multi += (len(groups) > 1)
        for group, basis in groups:
            if tuple(group) not in checked:
                assert len(basis) == 3*len(group)
                pts = [pair(x) for x in group]
                assert len(jet_basis(pts, 4, 2)) == 3*len(pts)
                checked.add(tuple(group))
    assert multi and repeated
    print("All 512 toy projected balls:", multi, "multi-group,", repeated,
          "with repeated labels.")


def check_local_cost():
    # F_2[pi]/pi^4. Order 2 on one variable, group {0,1}, t=3, T=4.
    # Integral basis (1,0,0,0,0), (0,pi,0,0,1), (0,1+pi^3,1,1,1).
    # Reducing after projection loses one scalar dimension compared with
    # projecting the field space first. The second intersection has torsion.
    ring = range(16)
    def pi(x, j):
        return (x << j) & 15

    def pack(vec):
        return sum(t << (4*i) for i, t in enumerate(vec))

    w = {(a, pi(b, 1) ^ c ^ pi(c, 3), c, c, b ^ c)
         for a, b, c in product(ring, repeat=3)}
    assert len(w) == 2**12
    assert binary_rank(pack(t[:4]) for t in w) == 11
    u0 = {(a, b, 0, 0, 0) for a, b in product(ring, repeat=2)}
    u1 = {(a, a ^ b, a, a ^ b, a) for a, b in product(ring, repeat=2)}
    assert binary_rank(pack(t[:4]) for t in u0 | u1) == 16
    dims = []
    for module in (w & u0, w & u1):
        assert all(tuple(pi(x, 1) for x in v) in module for v in module)
        dims.append(binary_rank(map(pack, module)))
        # Each mask describes a scalar condition on a row of series.
        def coeff(v, j):
            return sum(((x >> (j-h)) & 1) << (4*i+h)
                       for i, x in enumerate(v) for h in range(j+1))
        top = {coeff(v, 3) for v in module}
        all_rows = {coeff(v, j) for v in module for j in range(4)}
        assert all_rows == top and binary_rank(top) == dims[-1]
    assert dims == [4, 3] and sum(dims) <= 11 <= 4*3
    print("Local module projection and top-coefficient accounting passed.")


def check_general_design():
    grid_constants()
    rows = menu()
    for p, bound in [(F(1, 10), 25272), (F(1, 5), 8116), (F(1, 4), 4258)]:
        sample_certificate(p, F(bound, 100000), rows)
    rate_grid()
    table_counting()
    entropy_check()
    local_jets()
    row_example()
    growth_example()
    split_and_graph()
    fixed_code()
    folded()
    tower_points()
    tower_filter()


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    print("Binary linear encoders")
    spare = check_all_radii()
    sample_rates(spare)
    check_constants()
    check_linearity()
    check_grid()
    check_separators()
    check_shifts_and_maximality()
    check_projected_balls()
    check_local_cost()
    print("General binary encoders and shared algebra")
    check_general_design()
    print("PASS")


if __name__ == "__main__":
    main()

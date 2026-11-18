"""Regenerate the 300 plotted points of Figure 2 of Rui, "A convolutional neural networks based
approach for clustering of emotional elements in art design", PeerJ Computer Science 9:e1548 (2023),
https://doi.org/10.7717/peerj-cs.1548, from MATLAB's default random stream.

Figure 2 ("The clustering result for the emotion clustering") is a vector scatter plot of Feature1
against Feature2 with three groups of 100 markers.  The article PDF stores every marker's centre as
printed numbers (5 significant digits) in the plot's own coordinate system.  One stream of standard
normal draws, z = randn(3000, 1) after rng('default') (Mersenne Twister seed 5489, MATLAB's ziggurat
transform), gives all of them:

    cluster k = 0, 1, 2 (points 100k+1 .. 100k+100), j = 0..99
        Feature1 = MU1[k] + sqrt(20) * z[2400 + 200 k + j]
        Feature2 = MU2[k] + sqrt(20) * z[2500 + 200 k + j]          (z is 0-based here)

i.e. randn(100, 2) per cluster, read column by column, scaled by sqrt(20) and centred on
(60, 60), (60, 80), (75, 70); the first 2400 draws of the stream are not used by the figure.
The axis calibration (Feature1 40..90 <-> 40.5..283.5, Feature2 40..100 <-> 30..177 in the plot's
coordinates) is read from the figure's grid lines (figure2_axes.csv).  A generated coordinate counts
as reproduced when its 5-significant-digit rendering equals the printed number.

MATLAB's randn has no public specification, so it is re-implemented below on the raw 32-bit outputs of
the Mersenne Twister (NumPy's legacy RandomState with seed 5489 supplies those); checks.py compares it
with the first draws MATLAB documents.  replay.m uses MATLAB's own randn.

Run:  python replay.py     (needs only numpy; exits non-zero unless every coordinate reproduces)
Writes compare.csv: point, cluster, fill, draw indices, then published / generated / diff for each axis.
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "PMC10495934-figure2-scatter.csv"
AXES = HERE / "figure2_axes.csv"
N_DRAWS = 3000
SKIP = 2400                                   # draws consumed before the first cluster
MU = [(60.0, 60.0), (60.0, 80.0), (75.0, 70.0)]   # (Feature1, Feature2) centre of each group of 100
SD = math.sqrt(20.0)                          # standard deviation of both features (variance 20)

# ---------------------------------------------------------------- MATLAB randn (ziggurat on MT19937)
R_TAIL = 3.6541528853610088        # start of the tail (Marsaglia & Tsang, 256 layers)


def _ziggurat_tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


def matlab_randn(n, seed=5489):
    """n draws of MATLAB's randn after rng('default') (seed 5489).  Per draw: two 32-bit words a, b;
    layer = (b >> 24) + 1 mod 256; mantissa = ((a >> 3) << 24 | b & 0xFFFFFF) - 2**52 (53 bits,
    signed); accepted when below the layer's bound, else a wedge test with one 53-bit uniform
    (two words) or, in the base layer, the tail algorithm (two uniforms per try)."""
    w, k, f = _ziggurat_tables()
    words = np.random.RandomState(seed).randint(0, 2 ** 32, size=int(n * 2.4) + 400, dtype=np.uint32)
    words = [int(x) for x in words]
    pos = 0

    def nxt():
        nonlocal pos
        pos += 1
        return words[pos - 1]

    def u53():
        a, b = nxt() >> 5, nxt() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = np.empty(n)
    for j in range(n):
        while True:
            a, b = nxt(), nxt()
            layer = ((b >> 24) + 1) & 255
            q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
            x = q * w[layer]
            if abs(q) < k[layer]:
                break
            if layer == 0:                                   # tail
                while True:
                    xx, yy = -math.log(u53()) / R_TAIL, -math.log(u53())
                    if yy + yy >= xx * xx:
                        break
                x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                break
            if f[layer] + u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                break
        out[j] = x
    return out


# ---------------------------------------------------------------- the figure
def axis_maps():
    """Plot-coordinate of a data value, for each axis, from the grid lines in figure2_axes.csv."""
    ax = {"Feature1": {}, "Feature2": {}}
    for r in csv.DictReader(open(AXES, newline="")):
        ax[r["axis"]][int(r["tick"])] = float(r["coordinate_text"])
    def lin(d):
        lo, hi = min(d), max(d)
        return d[lo], (d[hi] - d[lo]) / (hi - lo), lo        # origin coordinate, units per data unit, data at origin
    return lin(ax["Feature1"]), lin(ax["Feature2"])


def sig5(x):
    """The number as written in the PDF: 5 significant digits (printf %.5g)."""
    return float("%.5g" % x)


def sci(d):
    return "0" if d == 0 else f"{d:.2e}"


def generate(z):
    """Generated Feature1, Feature2 (axis units) and their draw indices, in point order."""
    pts = []
    for k in range(3):
        for j in range(100):
            i1, i2 = SKIP + 200 * k + j, SKIP + 200 * k + 100 + j
            pts.append((k, i1, i2, MU[k][0] + SD * z[i1], MU[k][1] + SD * z[i2]))
    return pts


def main():
    z = matlab_randn(N_DRAWS)
    (ox, sx, dx), (oy, sy, dy) = axis_maps()
    rows = list(csv.DictReader(open(DATA, newline="")))
    out, per = [], {}
    n_ok = n_all = 0
    for r, (k, i1, i2, f1, f2) in zip(rows, generate(z)):
        g1, g2 = ox + (f1 - dx) * sx, oy + (f2 - dy) * sy          # generated, in the plot's coordinates
        rec = {"point": r["point"], "cluster": k + 1, "fill": r["fill"], "Feature1_draw": i1, "Feature2_draw": i2}
        for name, g, p in (("Feature1", g1, float(r["Feature1_pdf"])), ("Feature2", g2, float(r["Feature2_pdf"]))):
            ok = sig5(g) == p
            per.setdefault((k, name), [0, 0])
            per[(k, name)][0] += ok
            per[(k, name)][1] += 1
            n_ok += ok
            n_all += 1
            rec[f"{name}_published"] = r[f"{name}_pdf"]
            rec[f"{name}_generated"] = repr(float(g))
            rec[f"{name}_diff"] = sci(p - g)
        out.append(rec)
    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for (k, name), (a, b) in sorted(per.items()):
        print(f"cluster {k + 1} (points {100 * k + 1}-{100 * k + 100}) {name} = {MU[k][0 if name == 'Feature1' else 1]:g} + "
              f"sqrt(20) * z[{SKIP + 200 * k + (0 if name == 'Feature1' else 100)}..+99]: {a} of {b}")
    print(f"{n_ok} of {n_all} coordinates reproduced exactly at their printed precision (5 significant digits).")
    sys.exit(0 if n_ok == n_all else 1)


if __name__ == "__main__":
    main()

"""Consistency checks for the PeerJ Computer Science 9:e1548 reproduction (Figure 2 scatter plot).

  0. MATLAB randn re-implementation: first four draws
  1. axis calibration read from the grid lines
  2. free fit of each block (published point positions vs the draws): recovered mean and SD
  3. stream layout: which draws belong to Feature1, which to Feature2, and what is not used
  4. offset scan: does the recipe also fit at any other stream position?  (negative control)
  5. marker fill colours against the generating clusters and against the nearest generating mean
  6. silhouette coefficients of the plotted points against Figure 3's bars (0.706, 0.738, 0.779)
  7. ranges of the plotted values against the axes
  8. the supplementary code archive, if it has been downloaded to sources/
Run:  python checks.py   (needs only numpy)
"""

import csv
import math
import re
from pathlib import Path

import numpy as np

from replay import MU, SD, SKIP, axis_maps, matlab_randn, sig5

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "PMC10495934-figure2-scatter.csv", newline="")))
pdf1 = np.array([float(r["Feature1_pdf"]) for r in rows])
pdf2 = np.array([float(r["Feature2_pdf"]) for r in rows])
fill = np.array([r["fill"] for r in rows])
(ox, sx, dx), (oy, sy, dy) = axis_maps()
F1 = dx + (pdf1 - ox) / sx            # published position in the axes' own units
F2 = dy + (pdf2 - oy) / sy
z = matlab_randn(3300)

print("0. MATLAB randn re-implementation: first four draws")
print("   ", " ".join(f"{x:.4f}" for x in z[:4]), "  (MATLAB documents 0.5377 1.8339 -2.2588 0.8622 after rng('default'))")

print("\n1. Axis calibration from the figure's grid lines (plot coordinates per axis unit)")
print(f"   Feature1: {sx:.6f} per unit, 40 at {ox:g};  Feature2: {sy:.6f} per unit, 40 at {oy:g}")
print(f"   Feature1 grid spacing {(243 / 50):.2f}, Feature2 {(147 / 60):.2f}  (243 and 147 are the plot frame's width and height)")

print("\n2. Free fit per block: position = a + b * z over the 100 published points (no recipe assumed)")
print("   block      axis      a (mean)     b (SD)     b^2      max |published - fit| in half printed steps")
for k in range(3):
    for name, vals, pdf, start, o, s_ in (("Feature1", F1, pdf1, SKIP + 200 * k, ox, sx), ("Feature2", F2, pdf2, SKIP + 200 * k + 100, oy, sy)):
        v = vals[100 * k:100 * k + 100]
        b, a = np.polyfit(z[start:start + 100], v, 1)
        half = 0.5 * 10.0 ** -(4 - np.floor(np.log10(np.abs(pdf[100 * k:100 * k + 100]))))   # half a printed step, plot units
        resid = np.abs(v - (a + b * z[start:start + 100])) * s_
        print(f"   cluster {k + 1}  {name}  {a:10.4f}  {b:9.5f}  {b * b:8.4f}   {(resid / half).max():.2f}")
print(f"   recipe used: means {MU}, SD sqrt(20) = {SD:.5f}  (b^2 = 20)")

print("\n3. Stream layout")
print(f"   draws 0-{SKIP - 1}: not used by the figure; draws {SKIP}-{SKIP + 599}: Feature1 then Feature2 of cluster 1 (100 + 100),")
print("   then cluster 2, then cluster 3 (as randn(100, 2) per cluster, columns in order); draws from 3000 on: not used")
print("   correlation of the published Feature2 of each cluster with the draws at +100 vs the neighbouring blocks:")
for k in range(3):
    v2 = F2[100 * k:100 * k + 100]
    cs = {off: np.corrcoef(v2, z[SKIP + 200 * k + off:SKIP + 200 * k + off + 100])[0, 1] for off in (-100, 0, 100, 200)}
    print(f"   cluster {k + 1}: " + "  ".join(f"offset {o:+d}: {c:+.3f}" for o, c in cs.items()))

print("\n4. Offset scan: number of cluster-1 Feature1 points (of 100) reproduced by the recipe if the stream is read from another start")
zz = z
best = []
for off in range(0, 3200):
    g = ox + (MU[0][0] + SD * zz[off:off + 100] - dx) * sx
    n = sum(sig5(a) == b for a, b in zip(g, pdf1[:100]))
    best.append((n, off))
best.sort(reverse=True)
print("   best offsets:", ", ".join(f"{off}: {n}" for n, off in best[:4]))
print(f"   offsets (of 3200) with at least 3 of 100 reproduced: {sum(n >= 3 for n, _ in best)}")

print("\n5. Fill colours")
for c in ("red", "blue", "black"):
    print(f"   {c}: {(fill == c).sum()} markers")
gen = np.repeat([0, 1, 2], 100)
name = {"red": 0, "blue": 1, "black": 2}
lab = np.array([name[c] for c in fill])
mu = np.array(MU)
D = np.c_[F1, F2]
near = np.argmin(((D[:, None, :] - mu[None]) ** 2).sum(2), 1)
print(f"   fill equals the generating cluster (points 1-100 red, 101-200 blue, 201-300 black): {(lab == gen).sum()} of 300")
print(f"   fill equals the nearest generating mean: {(lab == near).sum()} of 300; others: points {', '.join(str(i + 1) for i in np.where(lab != near)[0])}")
print("   (generating cluster -> fill) counts:", {(int(a) + 1, c): int(((gen == a) & (fill == c)).sum()) for a in range(3) for c in ("red", "blue", "black") if ((gen == a) & (fill == c)).sum()})

print("\n6. Silhouette coefficient (Euclidean) of the plotted points, mean per group; Figure 3 shows 0.706, 0.738, 0.779")
d = np.sqrt(((D[:, None, :] - D[None]) ** 2).sum(2))


def silhouette(labels):
    s = np.zeros(len(D))
    for i in range(len(D)):
        a = d[i, labels == labels[i]].sum() / ((labels == labels[i]).sum() - 1)
        b = min(d[i, labels == k].mean() for k in set(labels) if k != labels[i])
        s[i] = (b - a) / max(a, b)
    return s


for title, labels in (("generating clusters", gen), ("marker fill colours", lab)):
    s = silhouette(labels)
    print(f"   {title}: " + ", ".join(f"{s[labels == k].mean():.3f}" for k in range(3)) + f"   overall {s.mean():.3f}")

print("\n7. Ranges of the plotted values (axes show Feature1 40-90, Feature2 40-100)")
print(f"   Feature1 {F1.min():.2f} to {F1.max():.2f}; Feature2 {F2.min():.2f} to {F2.max():.2f}; points: {len(F1)}")
for k in range(3):
    print(f"   cluster {k + 1}: mean ({F1[100 * k:100 * k + 100].mean():.2f}, {F2[100 * k:100 * k + 100].mean():.2f}), "
          f"SD ({F1[100 * k:100 * k + 100].std(ddof=1):.2f}, {F2[100 * k:100 * k + 100].std(ddof=1):.2f})")

print("\n8. Supplementary code archive (peerj-cs-09-1548-s001.zip), if downloaded to sources/supp_extracted/")
code = HERE / "sources" / "supp_extracted"
if code.exists():
    words = re.compile(r"cluster|silhouette|kmeans|scatter|poster|emotion|mvnrnd|matlab", re.I)
    files = [p for p in code.rglob("*") if p.suffix in (".py", ".ipynb")]
    hits = {p.name: len(words.findall(p.read_text(errors="ignore"))) for p in files}
    print("   files:", ", ".join(sorted(hits)))
    print("   matches of cluster/silhouette/kmeans/scatter/poster/emotion/mvnrnd/matlab per file:", hits)
    torch = {p.name: len(re.findall(r"torch\.randn\(", p.read_text(errors="ignore"))) for p in files}
    print("   torch.randn( calls (the VAE's reparameterisation step) per file:", {k: v for k, v in torch.items() if v})
else:
    print("   not downloaded (see README, 'Open checks')")

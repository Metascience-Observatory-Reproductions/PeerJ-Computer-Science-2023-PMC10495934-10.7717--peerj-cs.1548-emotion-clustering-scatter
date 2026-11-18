"""Read the plotted markers of Figure 2 (PDF page 10) of the article PDF and write the two CSVs
that replay.py compares with.  Needs PyMuPDF (`pip install pymupdf`) and the article PDF in
sources/paper/ (PMC10495934.1.pdf from the PMC Open Access bucket, or the publisher's PDF).
Not needed to run replay.py: the CSVs it writes are committed.

Figure 2 is a vector plot.  Its page content is one form XObject (the plot) whose stream draws every
marker as a closed path of four Bezier curves (a circle of radius 2 in the plot's own units):

    161.09 69.009 m
    161.09 67.905 160.19 67.009 159.09 67.009 c       <- 5th token = centre x (printed 159.09)
    ...
and the start point's y (69.009) is the centre y.  The numbers are printed with 5 significant digits.
Grid lines (stroked paths) give the axis calibration.  Colour is the last `rg`/`g` operator.
"""
import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
PDF = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sources" / "paper" / "10.7717--peerj-cs.1548.pdf"
FILL = {"1 0 0 rg": "red", "0 0 1 rg": "blue", "0 g": "black"}

doc = fitz.open(PDF)
page = doc[9]
# the plot's form XObject: the one whose stream contains the circle paths and the red fill operator
best = None
for xref, name, *_ in page.get_xobjects():
    s = doc.xref_stream(xref)
    if s and b"1 0 0 rg" in s and (best is None or len(s) > len(best)):
        best = s
text = best.decode("latin1").replace("\r", "")
lines = text.split("\n")

# axis calibration: grid lines drawn first.  Vertical grid lines `x y0 m / x y1 l / S`, horizontal `x0 y m / x1 y l / S`
vx, hy = [], []
grid_end = lines.index("0.149 g")          # the grid lines come first, before the axis ticks and labels
for i, ln in enumerate(lines[:grid_end]):
    m = re.match(r"^(\S+) (\S+) m$", ln)
    n = re.match(r"^(\S+) (\S+) l$", lines[i + 1]) if i + 1 < len(lines) else None
    if m and n:
        if m[1] == n[1]:
            vx.append(m[1])
        elif m[2] == n[2]:
            hy.append(m[2])
vx = sorted(dict.fromkeys(vx), key=float)
hy = sorted(dict.fromkeys(hy), key=float)
assert len(vx) == 6 and len(hy) == 7   # Feature1 axis 40..90, Feature2 axis 40..100
with open(HERE / "figure2_axes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["axis", "tick", "coordinate_text"])
    for v, t in zip(range(40, 91, 10), vx):
        w.writerow(["Feature1", v, t])
    for v, t in zip(range(40, 101, 10), hy):
        w.writerow(["Feature2", v, t])

x0, x1 = float(vx[0]), float(vx[-1])
y0, y1 = float(hy[0]), float(hy[-1])

rows, colour, i = [], "?", 0
while i < len(lines):
    ln = lines[i]
    if ln.endswith(" rg") or ln.endswith(" g"):
        colour = ln
    m = re.match(r"^(\S+) (\S+) m$", ln)
    if m and lines[i + 1].endswith(" c") and lines[i + 5] == "h":
        xt, yt = lines[i + 1].split()[4], m[2]
        rows.append((FILL.get(colour, colour), xt, yt))
        i += 6
        continue
    i += 1

with open(HERE / "PMC10495934-figure2-scatter.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["point", "fill", "Feature1_pdf", "Feature2_pdf", "Feature1", "Feature2"])
    for k, (fill, xt, yt) in enumerate(rows, 1):
        f1 = 40 + (float(xt) - x0) / (x1 - x0) * 50
        f2 = 40 + (float(yt) - y0) / (y1 - y0) * 60
        w.writerow([k, fill, xt, yt, f"{f1:.4f}", f"{f2:.4f}"])
print(len(rows), "markers;", "axes", vx, hy)

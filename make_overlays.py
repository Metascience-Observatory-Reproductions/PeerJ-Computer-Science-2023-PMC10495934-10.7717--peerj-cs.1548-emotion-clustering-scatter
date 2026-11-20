"""Overlay the generated values on Figure 2 (page 10) of the article PDF.

Left: the figure as published.  Right: the same figure with
  - every marker whose two coordinates replay.py reproduces (sig5(generated) == published) circled in red,
  - the generated value (centre + sqrt(20) * z of MATLAB's default stream) drawn as a black cross at
    the generated Feature1 and Feature2, which for a reproduced marker is the middle of its ring,
  - markers that are not reproduced circled in grey (none: all 300 reproduce),
  - each cluster labelled with its stream positions and constants.

Writes overlays/figure_2_overlay.png and overlays/figure_2_zoom_cluster1.png.
Needs PyMuPDF, NumPy and matplotlib.  Reads compare.csv (written by replay.py) and
PMC10495934-figure2-scatter.csv; the PDF is sources/paper/10.7717--peerj-cs.1548.pdf.

The CSVs hold the marker centres in the plot's own coordinates (the page's form XObject).  Those are
mapped to page points by a straight line fitted to the circles that PyMuPDF's get_drawings() returns,
matched to the CSV rows in drawing order; the script stops if the fit is not exact.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "paper" / "10.7717--peerj-cs.1548.pdf"
POINTS = HERE / "PMC10495934-figure2-scatter.csv"
COMPARE = HERE / "compare.csv"
OUT = HERE / "overlays"
PAGE = 9                      # PDF page 10 (0-based index)
ZOOM = 6                      # render scale (pixels per pt)
RED = "#d62728"

# stream positions and constants of each cluster (replay.py: MU, SD = sqrt(20), SKIP = 2400)
MU = [(60, 60), (60, 80), (75, 70)]
SD = 20 ** 0.5
SKIP = 2400


def sig5(x):
    """The number as written in the PDF: 5 significant digits (the test replay.py applies)."""
    return float("%.5g" % x)


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def load():
    pts = list(csv.DictReader(open(POINTS, newline="")))
    cmp_ = {r["point"]: r for r in csv.DictReader(open(COMPARE, newline=""))}
    doc = fitz.open(PDF)
    page = doc[PAGE]
    circ = [d for d in page.get_drawings()
            if d.get("fill") and len(d["items"]) == 4 and all(i[0] == "c" for i in d["items"])][: len(pts)]
    assert len(circ) == len(pts)
    cx = np.array([(d["rect"].x0 + d["rect"].x1) / 2 for d in circ])
    cy = np.array([(d["rect"].y0 + d["rect"].y1) / 2 for d in circ])
    px = np.array([float(r["Feature1_pdf"]) for r in pts])
    py = np.array([float(r["Feature2_pdf"]) for r in pts])
    ax_, bx_ = np.polyfit(px, cx, 1)           # page x (pt) = ax_ * plot coordinate + bx_
    ay_, by_ = np.polyfit(py, cy, 1)
    err = max(np.abs(ax_ * px + bx_ - cx).max(), np.abs(ay_ * py + by_ - cy).max())
    assert err < 0.01, f"plot-to-page fit is not exact ({err} pt)"
    rows = []
    for r, x, y in zip(pts, cx, cy):
        c = cmp_[r["point"]]
        g1, g2 = float(c["Feature1_generated"]), float(c["Feature2_generated"])
        ok = (sig5(g1) == float(c["Feature1_published"])) and (sig5(g2) == float(c["Feature2_published"]))
        rows.append({"point": int(r["point"]), "cluster": int(c["cluster"]), "x": x, "y": y, "ok": ok,
                     "xg": ax_ * g1 + bx_, "yg": ay_ * g2 + by_,
                     "d1": abs(float(c["Feature1_published"]) - g1), "d2": abs(float(c["Feature2_published"]) - g2)})
    return page, rows, (ax_, bx_, ay_, by_)


def draw_markers(ax, rows, clip, ring_pt, cross_pt):
    """Rings and crosses on ax (data coordinates = page points); sizes in printer points."""
    sim = [r for r in rows if r["ok"]]
    other = [r for r in rows if not r["ok"]]
    if other:
        ax.scatter([r["x"] for r in other], [r["y"] for r in other], s=ring_pt ** 2, facecolors="none",
                   edgecolors="0.55", linewidths=0.6)
    ax.scatter([r["x"] for r in sim], [r["y"] for r in sim], s=ring_pt ** 2, facecolors="none",
               edgecolors=RED, linewidths=0.7)
    # black cross with a thin white halo so it shows on the black and blue markers too
    ax.scatter([r["xg"] for r in sim], [r["yg"] for r in sim], s=cross_pt ** 2, marker="+", color="white",
               linewidths=1.9)
    ax.scatter([r["xg"] for r in sim], [r["yg"] for r in sim], s=cross_pt ** 2, marker="+", color="black",
               linewidths=0.7)


def main():
    OUT.mkdir(exist_ok=True)
    page, rows, _ = load()
    n_ok = sum(r["ok"] for r in rows)
    max_diff = max(max(r["d1"], r["d2"]) for r in rows if r["ok"])

    # crop: the whole figure (axes, tick labels, axis titles); the plot area spans the 300 markers' grid
    clip = fitz.Rect(176, 84, 432, 264)
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]

    w_in = 6.6
    h_in = w_in * clip.height / clip.width + 1.0
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=170)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 2 as published", fontsize=11)
    axes[1].set_title(f"Figure 2: {n_ok} of {len(rows)} dots reproduced by MATLAB rng('default'); randn",
                      fontsize=11)
    pt_per_data = 72 * w_in / clip.width           # printer points per page point in the panel
    draw_markers(axes[1], rows, clip, ring_pt=5.6 * pt_per_data, cross_pt=3.8 * pt_per_data)

    # cluster labels, in empty parts of the plot area (page points)
    labels = {
        0: ((416, 205), "cluster 1: points 1-100\nFeature1: draws 2400-2499, 60 + 4.472 z\n"
                          "Feature2: draws 2500-2599, 60 + 4.472 z", "right"),
        1: ((218, 93), "cluster 2: points 101-200\nFeature1: draws 2600-2699, 60 + 4.472 z\n"
                          "Feature2: draws 2700-2799, 80 + 4.472 z", "left"),
        2: ((416, 101.5), "cluster 3: points 201-300\nFeature1: draws 2800-2899, 75 + 4.472 z\n"
                          "Feature2: draws 2900-2999, 70 + 4.472 z", "right"),
    }
    for k, (xy, text, ha) in labels.items():
        axes[1].annotate(text, xy, ha=ha, va="top", fontsize=5.2, color=RED, linespacing=1.15,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.4, alpha=0.92))

    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value (centre + sqrt(20) z)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.045, f"max |published - generated| in this figure: {max_diff:.4f} plot units "
                         "(rounding of 5 significant digits)", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1, wspace=0.03)
    fig.savefig(OUT / "figure_2_overlay.png")
    plt.close(fig)

    # close-up of the densest part of cluster 1 (red), to show the crosses sit in the middle of the rings
    c1 = [r for r in rows if r["cluster"] == 1 and r["ok"]]
    xs, ys = np.array([r["x"] for r in c1]), np.array([r["y"] for r in c1])
    mx, my = np.median(xs), np.median(ys)
    zc = fitz.Rect(mx - 14, my - 10, mx + 14, my + 10)
    zimg = render(page, zc)
    zin = 5.6
    fz, axz = plt.subplots(figsize=(zin, zin * zc.height / zc.width + 0.7), dpi=170)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    zs = 72 * zin / zc.width
    inside = [r for r in c1 if zc.x0 <= r["x"] <= zc.x1 and zc.y0 <= r["y"] <= zc.y1]
    draw_markers(axz, inside, zc, ring_pt=5.6 * zs, cross_pt=3.8 * zs)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title(f"Figure 2, cluster 1 (close-up of {len(inside)} dots)\n"
                  "red ring = published dot, black + = generated value 60 + 4.472 z (draws 2400-2599)", fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_2_zoom_cluster1.png")
    plt.close(fz)
    print(f"{n_ok} of {len(rows)} reproduced; max diff {max_diff:.4g}")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

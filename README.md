# Reproducing data in "A convolutional neural networks based approach for clustering of emotional elements in art design" with a random number generator

**Summary**

- The 300 markers of the three-cluster scatter plot in Figure 2 (page 10) have 600 plotted coordinates (Feature1 and Feature2). All 600 equal, at the 5 significant digits the PDF stores, the output of MATLAB's default random stream (`rng('default')`, `randn`), scaled by sqrt(20) and centred on (60, 60), (60, 80) and (75, 70).
- The three clusters are three consecutive `randn(100, 2)` blocks of that stream, read from draw 2400 (0-based), Feature1 then Feature2 within each block.
- The paper presents the plot as the clustering result of "the two classes of features extracted from the data" of a poster-image dataset. It does not say the points were generated or simulated.
- Supporting observations: no other stream offset reproduces the block; the supplementary code contains no clustering or plotting code; the silhouette coefficients of the plotted points are not the 0.706, 0.738 and 0.779 of Figure 3.

## Paper

Xue Rui. "A convolutional neural networks based approach for clustering of emotional elements in art design". *PeerJ Computer Science* 9:e1548 (2023).
DOI: [10.7717/peerj-cs.1548](https://doi.org/10.7717/peerj-cs.1548). Europe PMC: [PMC10495934](https://europepmc.org/article/PMC/PMC10495934).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table or Dataset

Figure 2 is a vector scatter plot (Feature1 on the horizontal axis, 40 to 90; Feature2 on the vertical axis, 40 to 100) of 300 coloured markers: red, blue and black. Caption (Figure 2): "The clustering result for the emotion clustering. To generate images, we conducted data clustering analysis based on the data feature points, and different colour data represent the related emotional performance. The clustered results are shown."

Section "The effect of sentiment clustering": "Considering the privacy of the data and the copyright characteristics, we only show the feature clustering results under the two classes of features extracted from the data. It can be seen that after the VAE method, the three classes of components can be distinguished, and to evaluate the effect of clustering, we calculated the silhouette coefficient, the results of which are shown in Fig. 3."

Section "Experiment Result and Analysis": "The dataset consists of 10,000 digital images of art design posters." Data deposition: "The code is available in the Supplementary File. The data is available at Kaggle and Zenodo".

The values compared here are not printed numbers: they are the marker centres stored in the PDF's vector graphics (`extract_figure2.py` reads them into `PMC10495934-figure2-scatter.csv`, with the grid-line calibration in `figure2_axes.csv`). The CSV also converts them to axis units (`Feature1`, `Feature2`, four decimals).

## Finding

Recipe in MATLAB (indices 1-based here; stream positions are 0-based in `replay.py`):

```matlab
rng('default');                          % Mersenne Twister, seed 5489 (same as rng(0))
z  = randn(3000, 1);                     % draws 1..2400 are not used by the figure
mu = [60 60; 60 80; 75 70];              % centres of the three groups of 100
for k = 0:2
    Feature1 = mu(k+1, 1) + sqrt(20) * z(2401 + 200*k + (0:99));
    Feature2 = mu(k+1, 2) + sqrt(20) * z(2501 + 200*k + (0:99));   % randn(100,2), columns in order
end
```

- **Distributions.** Normal, SD sqrt(20) = 4.4721 (variance 20) in both features; means 60/60 (points 1-100, drawn mostly red), 60/80 (points 101-200, mostly blue) and 75/70 (points 201-300, mostly black).
- **Stream positions.** Cluster *k* uses draws 2400+200*k* to 2499+200*k* (Feature1) and 2500+200*k* to 2599+200*k* (Feature2); consecutive, so one program drew them in order. The 2400 earlier draws and everything after draw 2999 are not used by this figure.
- **Axis units to plot coordinates.** The recipe's values are mapped to the PDF's coordinates with the calibration the grid lines give (Feature1: 40.5 + 4.86 × (value − 40); Feature2: 30 + 2.45 × (value − 40)) and written with 5 significant digits.
- **No derived columns.** Every coordinate is a direct draw; none is a sum or ratio.
- **Disclosure.** The paper does not say the plotted points were simulated or randomly generated. Its only random sampling statement is the VAE's latent sampling ("generates the latent variables by randomly sampling z from a Gaussian distribution N(μ, σ)"), which does not describe the plotted points.

Replay (NumPy only; exits non-zero on any mismatch). Last line printed:

```
600 of 600 coordinates reproduced exactly at their printed precision (5 significant digits).
```

`octave --no-gui --quiet replay.m` prints the same line without the final full stop.

## Published vs generated values

Plot coordinates as stored in the PDF (published) and as generated, first three and last point of each cluster, from `compare.csv` (all 300 points, exact generated values and differences are there; the `fill` column is the marker colour as drawn):

<table>
<tr><th rowspan="2">cluster</th><th rowspan="2">point</th><th rowspan="2">fill</th><th colspan="2">Feature1 (plot coordinate)</th><th colspan="2">Feature2 (plot coordinate)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>1</td><td>red</td><td>159.09</td><td>159.09</td><td>69.009</td><td>69.009</td></tr>
<tr><td>1</td><td>2</td><td>red</td><td>139.9</td><td>139.9</td><td>79.542</td><td>79.542</td></tr>
<tr><td>1</td><td>3</td><td>red</td><td>129.82</td><td>129.82</td><td>90.812</td><td>90.812</td></tr>
<tr><td>1</td><td>100</td><td>blue</td><td>147.35</td><td>147.35</td><td>104.86</td><td>104.86</td></tr>
<tr><td>2</td><td>101</td><td>blue</td><td>163.25</td><td>163.25</td><td>130.01</td><td>130.01</td></tr>
<tr><td>2</td><td>102</td><td>blue</td><td>146.34</td><td>146.34</td><td>125.15</td><td>125.15</td></tr>
<tr><td>2</td><td>103</td><td>black</td><td>180.11</td><td>180.11</td><td>113.16</td><td>113.16</td></tr>
<tr><td>2</td><td>200</td><td>blue</td><td>100.29</td><td>100.29</td><td>118.44</td><td>118.44</td></tr>
<tr><td>3</td><td>201</td><td>black</td><td>201.95</td><td>201.95</td><td>94.523</td><td>94.523</td></tr>
<tr><td>3</td><td>202</td><td>black</td><td>216.17</td><td>216.17</td><td>114.11</td><td>114.11</td></tr>
<tr><td>3</td><td>203</td><td>black</td><td>215.38</td><td>215.38</td><td>103.83</td><td>103.83</td></tr>
<tr><td>3</td><td>300</td><td>black</td><td>196.73</td><td>196.73</td><td>100.56</td><td>100.56</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value, at the generated Feature1 and Feature2 (the middle of the ring when the match holds). Grey ring: a dot that is not reproduced (none in this figure; `python make_overlays.py`).

![Figure 2: 300 of 300 points reproduced](overlays/figure_2_overlay.png)
Figure 2 of Rui 2023 (CC BY 4.0), with markers added.

![Figure 2, cluster 1 close-up: 37 points](overlays/figure_2_zoom_cluster1.png)
Figure 2 of Rui 2023 (CC BY 4.0), with markers added (close-up of cluster 1).

## Supporting observations

`python checks.py` prints each of these.

1. **Free fit.** Without assuming the recipe, a straight-line fit of each block of 100 published positions on its draws gives means 60.0000, 60.0000 (Feature1, Feature2 of cluster 1), 60.0000, 80.0000 (cluster 2) and 74.9999, 69.9999 (cluster 3), and squared slopes between 19.9987 and 20.0013.
2. **Stream layout.** Feature2 of each cluster correlates +1.000 with the draws 100 after the Feature1 draws; with the neighbouring blocks the correlations are at most 0.230 in magnitude.
3. **No other offset.** Reading cluster 1's Feature1 from any of 3,200 stream offsets, offset 2400 reproduces 100 of 100; the next-best offsets reproduce 1 of 100, and it is the only one of the 3,200 offsets that reaches 3 or more.
4. **Fill colours.** 97 red, 107 blue and 96 black markers. 284 of 300 have the colour of their generating group; 296 of 300 have the colour of the nearest generating mean (the exceptions are points 211, 221, 232 and 284). The colours therefore follow the positions, not the draw blocks.
5. **Figure 3.** The silhouette coefficients of the plotted points (Euclidean distance in the two plotted features) are 0.536, 0.560 and 0.476 per generating cluster, or 0.593, 0.551 and 0.544 per fill colour. Figure 3 shows 0.706 (positive), 0.738 (negative) and 0.779 (neutral).
6. **Supplementary code.** `peerj-cs-09-1548-s001.zip` holds a VAE for CarRacing images (`car_racing.py`, `generate-rollouts`, `vae`, `vae-cnn`). It has no match for cluster, silhouette, kmeans, scatter, poster, emotion, mvnrnd or matlab; `torch.randn(` appears only in the VAE reparameterisation.
7. **Sample size.** The figure has 300 points (100 per cluster); the paper's dataset has 10,000 images.

## Not explained

- The 2400 draws before the first cluster: another figure, an earlier run or something else; the repo cannot tell.
- Why the figure's colours differ from the generating blocks for 16 points (observation 4).
- The silhouette coefficients of Figure 3 do not follow from the plotted points (observation 5). They may be computed on the full feature vectors, which are not shown.
- Whether the plotted points are features of the poster images: only the match to the stream is established.
- Other figures (3 to 6) were not matched by the screen, and no further test was made on them here.

## Open checks

- The authors' plotting code for Figure 2 is not in the supplementary archive. A MATLAB call such as `mvnrnd` or `randn(100,2)*sqrt(20)+mu` would produce this layout, but that is a guess.
- The Kaggle dataset linked in the data statement (movie posters) and the Zenodo record were not downloaded.
- `replay.m` was run in GNU Octave (with the ziggurat rebuilt from the Mersenne Twister state), not in MATLAB itself.
- No earlier version (preprint, thesis) by the author was searched for.

## Technical notes

- MATLAB's `randn` is a 256-layer ziggurat on the Mersenne Twister's 32-bit words; `replay.py` rebuilds it (`matlab_randn`), and `checks.py` compares its first draws with the ones MATLAB documents (0.5377, 1.8339, -2.2588, 0.8622). `rng('default')` is seed 5489.
- The PDF stores the markers as circles of four Bezier curves; the numbers carry 5 significant digits (two decimals at 100 and above, three below 100), so a generated value is compared as `float('%.5g' % g)`. The automatic replay kit in `rngdetect_replay_kit/` judged by the rounding of a single-precision float and so counts these only as within the screen's fit tolerance, not as reproduced; that is why the "Generator details" table below shows 0 reproduced for the same stream positions. The printed digits are the right yardstick for this PDF.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-17).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.1938522341051 + 18.34915019154794 * draw` | — | 2400–2499 | 0 of 98 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.1938469394885 + 18.349100894067423 * draw` | — | 2600–2699 | 0 of 99 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `357.7391990216188 + 18.3496047279532 * draw` | — | 2800–2899 | 0 of 99 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.1938789277157 + 18.34910287572774 * draw` | — | 2641–2699 | 0 of 59 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.1936654944115 + 18.34933174787327 * draw` | — | 2400–2437 | 0 of 37 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `357.7392630409524 + 18.349514370093004 * draw` | — | 2832–2861 | 0 of 30 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.19435010219274 + 18.34928542021749 * draw` | — | 2469–2495 | 0 of 26 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.19346771044763 + 18.34945085038418 * draw` | — | 2603–2626 | 0 of 23 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.19350283651926 + 18.34883321426634 * draw` | — | 2449–2467 | 0 of 18 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `357.7392182485349 + 18.34987957618964 * draw` | — | 2804–2819 | 0 of 14 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `357.7389896236112 + 18.35037456915751 * draw` | — | 2886–2899 | 0 of 13 |
| F1B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.1944810455636 + 18.348624147234382 * draw` | — | 2628–2639 | 0 of 11 |
| F1B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `357.7406873683449 + 18.346957940141646 * draw` | — | 2821–2830 | 0 of 10 |
| F1B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `296.19331583082646 + 18.34845344967539 * draw` | — | 2439–2447 | 0 of 9 |
| F1B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC10495934.1/PMC10495934.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 0, value = `357.73848349228024 + 18.350482712314587 * draw` | — | 2874–2882 | 0 of 7 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `PMC10495934-figure2-scatter.csv` | the 300 marker centres of Figure 2 as stored in the PDF (plot coordinates, fill colour) and converted to axis units |
| `figure2_axes.csv` | grid-line coordinates of both axes, used to calibrate |
| `extract_figure2.py` | reads the two CSVs from the article PDF (needs PyMuPDF and `sources/paper/`; not needed for the replay) |
| `replay.py` | regenerates all 600 coordinates with NumPy only; writes `compare.csv`; exits non-zero on any mismatch |
| `replay.m`, `zig_randn_from_state.m`, `mt19937_seed5489_state.txt` | the same recipe in MATLAB (own `randn`) or GNU Octave (ziggurat rebuilt from the saved Mersenne Twister state) |
| `compare.csv` | draw indices, published, exact generated value and difference for every coordinate |
| `checks.py` | free fit, stream layout, offset scan, fill colours, silhouette, supplementary code scan |
| `readme_tables.py` | builds the table in this README from `compare.csv` |
| `make_overlays.py`, `overlays/` | draws the reproduced points and generated values on Figure 2 of the article PDF (needs PyMuPDF, matplotlib and `sources/paper/`); writes the PNGs in `overlays/` |
| `requirements.txt` | `numpy` |
| `sources/` | the downloaded article PDF and supplementary archive, not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding statement). "The author received no funding for this work."

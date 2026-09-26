# E12d -- the adversarial gallery on the 2-D nets

*Script* `experiments/e12d_gallery.py` * *id* `e12d_gallery` *
*claims* sec 8.1 (exactness, drawn), sec 8.4 * *spec* `DESIGN3.md` sec 4 *
*budget* <= 35 min * *wall clock* **24.4 min**

Two networks, both already specified and already trained by `common.py`, both
already verified elsewhere. E12d adds no network and no claim: it spends its
whole budget on rendering the existing exact-mode machinery at a resolution
nobody has looked at before -- 2384 certified-radius searches on a
dense lattice, plus 40 held-out points drawn with their certified
boxes and their confirmed counterexamples.

## The networks (G-D1)

| net | case | arm | seed | train acc | held-out err | params | DESIGN.md sec 1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus (disc vs annulus) | e1-annulus | pwl | 0 | 1.0000 | 0.0083 | 120 | 120 |
| cs5-moons (two moons) | cs5-moons | pwl | 0 | 1.0000 | 0.0000 | 288 | 288 |

Arm `pwl` = degree 1, no `silu` base -- the exactly-verifiable regime.
`mode="exact"`, `max_stars=20000`, `tighten=True`, selected by
`C.train_best(C.load_case(...), "pwl", seeds=(0,))`, which is the
classification seed rule of `DESIGN.md` sec 1, so these weights are
bit-identical to the ones E1 and E5-CS5 verified.

## The radius ladder

17 rungs, geometric with ratio `2**0.25` (19 % resolution), shared by both nets
so the two heat maps share a colour scale:

| rung | eps |
|---:|---:|
| 0 | 0.01250 |
| 1 | 0.01487 |
| 2 | 0.01768 |
| 3 | 0.02102 |
| 4 | 0.02500 |
| 5 | 0.02973 |
| 6 | 0.03536 |
| 7 | 0.04204 |
| 8 | 0.05000 |
| 9 | 0.05946 |
| 10 | 0.07071 |
| 11 | 0.08409 |
| 12 | 0.10000 |
| 13 | 0.11892 |
| 14 | 0.14142 |
| 15 | 0.16818 |
| 16 | 0.20000 |

## Panel (ii) -- the dense certified-radius field

| net | domain | grid | points | s / point | total (min) | verifier calls / pt | mean stars | censored >= 0.20 | broken at 0.0125 | median r_cert | grid reduced |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus (disc vs annulus) | [-1, 1]^2 | 40x40 | 1600 | 0.343 | 9.15 | 0.983 | 24.3 | 637 | 64 | 0.1682 | no |
| cs5-moons (two moons) | [-2.2, 2.2]^2 | 28x28 | 784 | 0.908 | 11.87 | 1.008 | 47.9 | 437 | 25 | 0.2000 | no |

The moons grid is coarser **because the moons net is
2.65x more expensive per point at the same ladder**
(0.908 s vs 0.343 s), and that is itself
the measurement: the induced partition is bigger
(47.9 vs 24.3 mean output stars,
a factor 1.97) while the input dimension is 2 for both. The cost
of an exact certificate is set by the partition the network induces, not by the
input dimension. The grids are *not* silently equalised; both are reported.

## Panel (i) -- the decision-boundary gallery

20 held-out points per net,
`idx = np.random.default_rng(4646).choice(len(rec["Xte"]), 20,
replace=False)`. Each carries its certified `L_inf` box drawn to scale and,
where one exists, an arrow to a re-executed misclassification one ladder rung
outside it.

Of 20 annulus points -- with a confirmed
counterexample: 13; censored at the top rung:
7; already broken at 0.0125:
1. Of 20 moons points -- with a
counterexample: 1; censored:
19; already broken: 0.

That asymmetry is a property of the two tasks, not of the method, and it is
worth saying plainly rather than hiding: the moons net separates its held-out
set with **zero** error and a wide margin, so most held-out moons points survive
the whole ladder and their picture is a gallery of *boxes*, with the ladder's
top rung -- not the network -- as the binding constraint. The annulus net's
held-out points sit much closer to a curved boundary, so most of them close
their bracket inside the ladder and get an arrow. A censored box is drawn
**dashed** and named as censored: the label really is proved constant inside it,
but its true certified box is larger and this run did not measure how much
larger. Panel (ii) is where the moons net's structure shows, because its grid
covers the whole domain rather than only the data.

**Exactness, drawn.** Over all 2334 certified points, the certified
margin equals the screen's attained margin to within `1e-9` on
**1363 (58.4%)** of them; the median gap
is 1.87e-14 and the largest is 2.34. In exact mode the star LP's
minimum **is** the true minimum over the box, so a gap here is the *screen's*
shortfall -- it samples, it does not solve -- and never slack in the
certificate. That is claim sec 8.1 in the one place a reader can see it happen
point by point.

### e1-annulus (disc vs annulus)

| # | test idx | x1 | x2 | label | r_cert | r_break | certified margin | attack margin | status | witness | censored | verifier calls | s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 150 | -0.4457 | +0.1006 | 0 | 0.2000 |  | 7.84740 | 7.84740 | ROBUST | - | yes | 1 | 0.638 |
| 1 | 498 | +0.8749 | -0.9625 | 1 | 0.1000 | 0.1189 | 0.72598 | 0.72598 | ROBUST | yes | - | 1 | 0.127 |
| 2 | 513 | -0.2775 | +0.6981 | 1 |  | 0.0125 |  | -3.00273 |  | yes | - | 0 | 0.000 |
| 3 | 220 | -0.7256 | +0.1120 | 0 | 0.0177 | 0.0210 | 0.08877 | 0.08877 | ROBUST | yes | - | 1 | 0.012 |
| 4 | 443 | +0.9511 | +0.6426 | 1 | 0.2000 |  | 8.57994 | 9.46313 | ROBUST | - | yes | 1 | 0.531 |
| 5 | 249 | +0.5836 | +0.3507 | 0 | 0.0297 | 0.0354 | 0.14031 | 0.14031 | ROBUST | yes | - | 1 | 0.028 |
| 6 | 290 | +0.0847 | -0.2634 | 0 | 0.2000 |  | 5.43414 | 5.66918 | ROBUST | - | yes | 1 | 0.659 |
| 7 | 448 | -0.3611 | +0.7244 | 1 | 0.0420 | 0.0500 | 0.54633 | 0.54633 | ROBUST | yes | - | 1 | 0.084 |
| 8 | 434 | +0.7195 | -0.3880 | 1 | 0.0500 | 0.0595 | 1.31731 | 1.31731 | ROBUST | yes | - | 1 | 0.095 |
| 9 | 209 | +0.7361 | -0.9010 | 1 | 0.1682 | 0.2000 | 2.93663 | 2.93663 | ROBUST | yes | - | 1 | 0.345 |
| 10 | 262 | +0.0698 | -0.1276 | 0 | 0.2000 |  | 7.78674 | 8.30692 | ROBUST | - | yes | 1 | 0.832 |
| 11 | 284 | -0.0068 | -0.5870 | 0 | 0.1414 | 0.1682 | 0.66284 | 0.66284 | ROBUST | yes | - | 1 | 0.374 |
| 12 | 31 | +0.2914 | +0.4398 | 0 | 0.1189 | 0.1414 | 8.43000 | 8.43000 | ROBUST | yes | - | 1 | 0.234 |
| 13 | 0 | +0.0236 | +0.9009 | 1 | 0.1414 | 0.1682 | 3.48148 | 3.76009 | ROBUST | yes | - | 1 | 0.358 |
| 14 | 299 | -0.2973 | -0.2315 | 0 | 0.2000 |  | 10.29379 | 11.34599 | ROBUST | - | yes | 1 | 0.454 |
| 15 | 75 | +0.9299 | -0.1967 | 1 | 0.1682 | 0.2000 | 2.63624 | 2.63624 | ROBUST | yes | - | 1 | 0.337 |
| 16 | 96 | -0.2746 | +0.5216 | 0 | 0.1000 | 0.1189 | 4.96704 | 4.96704 | ROBUST | yes | - | 1 | 0.161 |
| 17 | 122 | -0.4793 | -0.4713 | 0 | 0.0500 | 0.0595 | 1.56346 | 1.56346 | ROBUST | yes | - | 1 | 0.078 |
| 18 | 89 | +0.9432 | -0.4291 | 1 | 0.2000 |  | 5.09009 | 5.09009 | ROBUST | - | yes | 1 | 0.415 |
| 19 | 488 | -0.5720 | +0.8643 | 1 | 0.2000 |  | 3.08778 | 3.08778 | ROBUST | - | yes | 1 | 0.370 |

### cs5-moons (two moons)

| # | test idx | x1 | x2 | label | r_cert | r_break | certified margin | attack margin | status | witness | censored | verifier calls | s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | -0.1007 | -0.9478 | 1 | 0.2000 |  | 6.59515 | 6.87463 | ROBUST | - | yes | 1 | 1.766 |
| 1 | 328 | -1.3131 | +1.0526 | 0 | 0.2000 |  | 19.69732 | 19.69732 | ROBUST | - | yes | 1 | 2.151 |
| 2 | 337 | +0.2855 | +0.8202 | 0 | 0.2000 |  | 7.27419 | 7.53034 | ROBUST | - | yes | 1 | 1.427 |
| 3 | 144 | -0.5634 | +0.2002 | 1 | 0.2000 |  | 7.05035 | 7.10963 | ROBUST | - | yes | 1 | 1.817 |
| 4 | 293 | -0.2317 | -0.3917 | 1 | 0.2000 |  | 3.84441 | 3.92542 | ROBUST | - | yes | 1 | 0.939 |
| 5 | 165 | -1.2453 | +1.2611 | 0 | 0.2000 |  | 21.41041 | 21.41041 | ROBUST | - | yes | 1 | 1.136 |
| 6 | 192 | +1.3022 | -1.2094 | 1 | 0.2000 |  | 9.09498 | 9.09498 | ROBUST | - | yes | 1 | 1.097 |
| 7 | 298 | +0.9052 | -1.6544 | 1 | 0.2000 |  | 8.66920 | 8.80780 | ROBUST | - | yes | 1 | 0.990 |
| 8 | 285 | -0.3682 | -0.3206 | 1 | 0.2000 |  | 7.86413 | 8.15183 | ROBUST | - | yes | 1 | 0.836 |
| 9 | 138 | -1.7202 | +0.5048 | 0 | 0.2000 |  | 8.97992 | 9.19811 | ROBUST | - | yes | 1 | 1.978 |
| 10 | 174 | +1.2237 | -1.1352 | 1 | 0.2000 |  | 8.09562 | 8.09562 | ROBUST | - | yes | 1 | 1.231 |
| 11 | 187 | -0.4201 | +1.2330 | 0 | 0.2000 |  | 1.76736 | 1.82041 | ROBUST | - | yes | 1 | 1.258 |
| 12 | 20 | -0.7853 | +1.6227 | 0 | 0.2000 |  | 10.05478 | 10.27154 | ROBUST | - | yes | 1 | 0.693 |
| 13 | 0 | -0.4286 | +0.0153 | 1 | 0.2000 |  | 4.56332 | 4.56332 | ROBUST | - | yes | 1 | 1.393 |
| 14 | 198 | +0.1083 | +0.6839 | 0 | 0.1682 | 0.2000 | 0.31346 | 0.38763 | ROBUST | yes | - | 1 | 1.375 |
| 15 | 49 | -0.2222 | -1.0924 | 1 | 0.2000 |  | 7.44301 | 7.50971 | ROBUST | - | yes | 1 | 1.496 |
| 16 | 63 | -1.8092 | -0.3119 | 0 | 0.2000 |  | 8.06071 | 8.24094 | ROBUST | - | yes | 1 | 0.975 |
| 17 | 80 | +0.4836 | -0.2645 | 0 | 0.2000 |  | 4.40723 | 4.40723 | ROBUST | - | yes | 1 | 0.884 |
| 18 | 59 | -0.3511 | +1.4153 | 0 | 0.2000 |  | 10.67919 | 10.93516 | ROBUST | - | yes | 1 | 0.581 |
| 19 | 324 | +0.5855 | -0.0144 | 0 | 0.2000 |  | 7.61994 | 8.10186 | ROBUST | - | yes | 1 | 1.561 |

## Delta C -- what the shortcut bought, and the audit that earns it

The attack falsifies, the verifier certifies. Measured over all
2424 points: **0.991 verifier calls per point**. The audit runs
the *full* ladder -- a verifier call at every rung -- on 30 grid points
per net and requires the certified rung index to be identical:

| net | points audited | disagreements | full-ladder verifier calls / pt | Delta C verifier calls / pt | full-ladder wall (s) | Delta C wall (s) | speed-up |
|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus (disc vs annulus) | 30 | 0 | 14.53 | 1.00 | 57.1 | 10.7 | 5.3 |
| cs5-moons (two moons) | 30 | 0 | 14.10 | 0.90 | 109.4 | 25.4 | 4.3 |

0 disagreements out of 60. On the
audited points the full ladder costs 166.5 s against
36.1 s for the fast path, a **4.6x** saving; extrapolated
to a 40x40 map the full ladder would cost
0.85 h (annulus) and 1.62 h
(moons). `DESIGN3.md` sec 0.3 quotes the naive-bisection figure measured while
the design was validated -- 45.3 s/point on moons, 20 h for a 40x40 map -- which
this run does not re-measure and does not need to: the audited full ladder is
the stricter comparison and it is measured here.

The shortcut is sound in both directions **by construction**, not by luck: a
rung is called robust only when the star verifier proves it, and non-robust only
when a re-executed misclassification exists. The screen only decides *which*
rung to spend the verifier call on.

## Soundness checks

* **G-D1** train accuracies annulus 1.0000, moons 1.0000; parameter counts annulus 120 (expected 120), moons 288 (expected 288) -- **PASS**
* **G-S1** `UNKNOWN` verdicts over 2401 exact-mode verifier calls: 0; `RuntimeError` caps (`max_stars=20000`): 0 points at rungs []; `FALSIFIED` with no misclassified witness (the Corollary 1 margin-0 boundary case): 0 -- **PASS**
* **G-S2** certified rungs 2334; with `margin <= 0`: 0; with `margin > attack_margin + 1e-6`: 0 (largest `margin - attack_margin` = +7.727e-14) -- **PASS**
* **G-S3** rows carrying an `r_break`: 1324, every one of them re-executed through the network at measure time -- witnesses that are not a real misclassification: 0; outside their box (`|w - x0|_inf > r_break + 1e-9`): 0; inside the *certified* box (which would contradict the certificate): 0. The 14 witnesses the figures draw are re-loaded from the sidecar and re-executed a second time at render time, failures: 0 -- **PASS**
* **G-S4** bracketed points 1234; with `r_cert >= r_break`: 0; with `r_break / r_cert != 2**0.25`: 0 (largest deviation 2.22e-16), against 0 capped points, which is what the exception count must equal -- **PASS**
* **G-S5** rows with `split_truncated`: 0 -- **PASS**
* **G-LADDER** points audited against the full ladder: 60 (30 per net, `default_rng(5757)`); certified-rung disagreements: 0; extra wall clock annulus 57.1 s, moons 109.4 s -- **PASS**
* **G-FIG** witnesses drawn and re-checked: 14, failed: 0; annotation mismatches against the cached rows: 0 -- **PASS**

## Reading the figures

`results/figures/tutorial/f17_gallery_annulus.{pdf,png}` and
`results/figures/tutorial/f18_gallery_moons.{pdf,png}`.

* **Panel (i)** -- inside the green square the label is *proved* constant by the
  star verifier; at the arrowhead the network really does change its mind, and
  the point at the arrowhead was pushed back through the network at render time
  to confirm it (14 witnesses,
  0 failures). The square and the arrowhead are
  **one ladder rung apart** for every uncapped point (G-S4), so the picture is
  a bracket, not an illustration.
* **Panel (ii)** -- each cell is one certified radius, on a log colour scale
  because the ladder is geometric. The white contour is the decision boundary;
  the field collapses onto it, which is the figure checking itself. Cells in
  bluish green (`#009E73`) are **censored**: robust at the top rung 0.20, which
  is as far as the ladder goes, so the true radius is larger and was not
  measured. Cells in reddish purple (`#CC79A7`) were broken at the smallest
  rung 0.0125 by a confirmed counterexample, so they carry no box.
  A censored cell is never drawn as if it were a measured value.
* Neither panel draws a number it did not read from a cached row
  (0 annotation mismatches).

## Budget

24.4 min against a 35 min budget
(`DESIGN3.md` sec 0.7). Stage breakdown, measured:
* train: 0.02 min
* gallery: 0.53 min
* grid_annulus: 9.15 min
* grid_moons: 11.87 min
* ladder_audit: 2.78 min
* background: 0.01 min
* render: 0.03 min

G-BUDGET reductions: None -- both grids ran at full size.

Cached rows: `e12d_gallery.json` (`kind` = `gallery` | `grid` | `audit`), vectors in
`e12d_gallery_vectors.npz` (SHA-256 `cb63e82a20ebd633...`).
Re-render with `python experiments/e12d_gallery.py --render-only`, which
redraws both figures and **verifies nothing**.

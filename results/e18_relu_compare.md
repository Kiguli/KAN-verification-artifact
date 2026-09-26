# E18 -- KAN-native verification vs the equivalent ReLU network

Written 2026-09-24 17:44; `<abcrown-venv>/Scripts/python.exe experiments/e18_relu_compare.py`; wall 34.4 min, 16 workers, per-(query, method) limit 60 s on both sides.  Versions: {'python': '3.11.9', 'numpy': '2.2.6', 'scipy': '1.15.3', 'torch': '2.11.0+cpu', 'auto_LiRPA': '0.7.2', 'alpha_beta_crown': '0.7.0 (git e5c7e17, 2026-06-16; auto_LiRPA git 5a098e8), python API; venv numpy/scipy pinned to the repo versions 2.2.6/1.15.3', 'highs': 'scipy-bundled HiGHS'}.

Query selection: <=30 inputs: all released queries if <= 40, else np.linspace(0, N-1, 40).round(); 784 inputs: np.linspace(0, N-1, 16).round(); released order.

## Gates (verbatim)

- **E18-a pwl conversion exact: max|N_KAN - N_ReLU| <= 1e-9 on 10^4 points spanning and exceeding the query boxes**: PASS -- {"worst": 1.7177370637000422e-12}
- **E18-b cubic conversion: N_aug(x, e(x)) = KAN(x) (<= 1e-9) and the true errors e(x) lie in the certified local error box**: PASS -- {"worst_aug_equiv": 4.440892098500626e-13, "worst_err_outside": 0.0}
- **E18-c converted-pipeline bounds are sound (<= attack margin + 1e-6; enclosures contain the 20,000 samples; no ROBUST with a negative attack margin)**: PASS -- {"n_violations": 0}
- **E18-d cubic: every sampled KAN output lies inside the converted pipeline's certified output box**: PASS -- {"n_violations": 0}
- **E18-e complete methods agree (pwl: KAN star-exact, KAN exact MILP, ReLU exact star, ReLU MILP, alpha,beta-CROWN; decided verdicts)**: PASS -- {"n_queries_compared": 397}
- **E18-f no query is both proved and falsified (any member, any side)**: PASS -- {}
- **E18-g every ReLU-side FALSIFIED carries a counterexample re-executed on the original KAN**: PASS -- {"n_falsified": 929}
- **E18-h determinism: re-run of 2 queries per instance reproduces every decided verdict and bound (rel. 1e-6; timeouts excluded)**: PASS -- {"n_compared": 1374}
- **E18-i time limits honoured (ReLU side <= 60+5 s; KAN members over the limit are counted as timeouts)**: PASS -- {"n_relu_over": 0, "n_kan_over_counted_timeout": 14}
- **E18-k per edge: every native exact range (pwl) lies in the hinge-wise IBP range; sampled true edge values lie in the native relaxation, the hinge-wise triangle (+ certified conversion error) and the converted IBP range**: PASS -- {"n_summary_rows": 119, "ok_tri": 0, "ok_strip": 0, "ok_range_in_ibp": 0, "ok_samples_in_native": 0}
- **E18-l pwl edges: (iii) gap_phi(sum a_g s_g) <= sum |a_g| gap_g at the DeepZ slopes; (ii) area(conv graph) <= area(hinge-wise triangle) and <= area(native strip)**: PASS -- {"max_subadd_ratio": 1.0000000001195735, "min_triarea_over_conv": 1.0000160519095205, "min_striparea_over_conv": 1.1170135308884854}
- **E18-m depth study: every bound <= attack margin and every output box contains the 4,000 samples**: PASS -- {"n": 3504}
- **E18-j no method errored**: PASS -- {"n": 0}
- **E18-n ablation (finer conversion, 784-input cubic): bounds <= attack margin, no ROBUST with a negative attack margin, falsifications re-executed on the KAN**: PASS -- {"n": 192}
- **E18-o ablation: alpha,beta-CROWN within 60+5 s per query (model build + alpha-CROWN init are outside its BaB timeout)**: FAIL -- {"n_over": 8}
    - fashion-fckan-cubic p0@0.00392156862745098 abcrown@s8 79.1 s (verdict ROBUST)
    - fashion-fckan-cubic p3@0.00784313725490196 abcrown@s8 79.4 s (verdict ROBUST)
    - fashion-fckan-cubic p13@0.00392156862745098 abcrown@s8 77.9 s (verdict ROBUST)
    - fashion-fckan-cubic p27@0.00392156862745098 abcrown@s8 79.1 s (verdict ROBUST)
    - fashion-fckan-cubic p40@0.00392156862745098 abcrown@s8 80.0 s (verdict ROBUST)
    - fashion-fckan-cubic p43@0.00784313725490196 abcrown@s8 72.6 s (verdict ROBUST)
    - fashion-fckan-cubic p16@0.00784313725490196 abcrown@s8 74.1 s (verdict ROBUST)
    - fashion-fckan-cubic p19@0.01568627450980392 abcrown@s8 77.9 s (verdict ROBUST)

## Load snapshots

- 16:58:04: cpu 11.6 %, 8 python processes; foreign (non-MCP): ['<redacted>']
- 17:04:09: cpu 11.4 %, 9 python processes; foreign (non-MCP): ['<redacted>']
- 17:06:27: cpu 9.2 %, 9 python processes; foreign (non-MCP): ['<redacted>']
- 17:06:40: cpu 77.4 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:06:46: cpu 77.6 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:06:54: cpu 78.4 %, 24 python processes; foreign (non-MCP): ['<redacted>']
- 17:07:03: cpu 80.3 %, 24 python processes; foreign (non-MCP): ['<redacted>']
- 17:07:17: cpu 87.0 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:07:36: cpu 75.0 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:08:09: cpu 78.0 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:08:37: cpu 76.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:08:56: cpu 76.5 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:09:07: cpu 76.3 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:09:21: cpu 78.4 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:09:38: cpu 76.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:09:55: cpu 76.4 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:10:14: cpu 77.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:10:32: cpu 78.2 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:10:52: cpu 79.1 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:11:17: cpu 75.2 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:11:31: cpu 77.5 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:11:47: cpu 78.5 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:12:11: cpu 76.4 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:12:32: cpu 76.2 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:12:55: cpu 76.0 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:13:30: cpu 77.7 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:14:05: cpu 77.2 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:14:45: cpu 77.6 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:15:10: cpu 75.1 %, 24 python processes; foreign (non-MCP): ['<redacted>']
- 17:15:44: cpu 76.0 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:16:09: cpu 76.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:16:43: cpu 74.7 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:17:15: cpu 74.1 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:17:51: cpu 77.1 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:18:25: cpu 78.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:18:57: cpu 74.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:19:32: cpu 76.4 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:20:01: cpu 75.6 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:20:35: cpu 74.8 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:21:24: cpu 74.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:23:17: cpu 79.2 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:25:02: cpu 77.8 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:26:49: cpu 87.9 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:29:19: cpu 9.1 %, 25 python processes; foreign (non-MCP): ['<redacted>']
- 17:32:17: cpu 14.0 %, 8 python processes; foreign (non-MCP): ['<redacted>']

## Sizes (conversion)

| instance | s | G | KAN params | KAN edges | ReLU hinges (shared) | pass-through | ReLU params dense | ReLU params nnz | hinges unshared | params unshared | equiv |diff| | aug equiv | glob err width |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus-pwl |  | [4, 4] | 120 | 24 | 56 | 0 | 758 | 741 | 168 | 512 | 1.5e-13 |  |  |
| cs1-barrier-pwl |  | [16, 16] | 255 | 15 | 133 | 0 | 3915 | 3875 | 285 | 861 | 4.3e-14 |  |  |
| cs1-ctrl-pwl |  | [16, 16] | 255 | 15 | 133 | 0 | 3915 | 3875 | 285 | 861 | 8.7e-14 |  |  |
| cs2-toy-pwl |  | [16, 16] | 255 | 15 | 133 | 0 | 3915 | 3875 | 285 | 861 | 1.3e-13 |  |  |
| cs5b-tab4-pwl |  | [8, 8] | 378 | 42 | 110 | 0 | 3391 | 3255 | 462 | 1395 | 1.4e-13 |  |  |
| cs5-moons-pwl |  | [8, 8] | 288 | 32 | 110 | 0 | 2268 | 2244 | 352 | 1066 | 1.5e-13 |  |  |
| cs4-feynman-pwl |  | [16, 16] | 255 | 15 | 133 | 0 | 3915 | 3875 | 285 | 861 | 3.1e-14 |  |  |
| cs3-lv-pwl |  | [16, 16] | 680 | 40 | 228 | 0 | 7906 | 7864 | 760 | 2292 | 9.7e-14 |  |  |
| magic-pwl |  | [8, 8] | 1080 | 120 | 220 | 0 | 13642 | 12642 | 1320 | 3972 | 1.1e-12 |  |  |
| drybean-pwl |  | [8, 8] | 1242 | 138 | 242 | 0 | 15143 | 12487 | 1518 | 4567 | 1.7e-12 |  |  |
| wdbc-pwl |  | [8, 8] | 1728 | 192 | 396 | 0 | 32210 | 22610 | 2112 | 6344 | 8.3e-14 |  |  |
| cs2-toy-cubic | 1 | [5, 5] | 135 | 15 | 39 | 7 | 685 | 412 | 79 | 243 |  | 3.6e-15 | [0.40044296539628765, 0.644341189453569] |
| cs2-toy-cubic | 2 | [5, 5] | 135 | 15 | 69 | 7 | 1495 | 1052 | 133 | 405 |  | 3.6e-15 | [0.14537677104498886, 0.20276343006607406] |
| cs2-toy-cubic | 4 | [5, 5] | 135 | 15 | 129 | 7 | 3979 | 3200 | 241 | 729 |  | 4.4e-15 | [0.04301382348774922, 0.06391687094657801] |
| cs2-toy-cubic | 8 | [5, 5] | 135 | 15 | 247 | 7 | 12283 | 10842 | 455 | 1371 |  | 4.2e-15 | [0.011654385161192072, 0.017575237155580785] |
| cs1-ctrl-cubic | 1 | [5, 5] | 135 | 15 | 29 | 7 | 505 | 282 | 69 | 213 |  | 1.1e-15 | [0.29944617621116537, 0.1866174139758011] |
| cs1-ctrl-cubic | 2 | [5, 5] | 135 | 15 | 49 | 7 | 1015 | 672 | 113 | 345 |  | 1.6e-15 | [0.13597904138588557, 0.08708927175081056] |
| cs1-ctrl-cubic | 4 | [5, 5] | 135 | 15 | 90 | 7 | 2575 | 1991 | 202 | 612 |  | 1.3e-15 | [0.043509392315844844, 0.03212525259694432] |
| cs1-ctrl-cubic | 8 | [5, 5] | 135 | 15 | 172 | 7 | 7783 | 6717 | 380 | 1146 |  | 1.6e-15 | [0.012150558260819445, 0.00987156378823328] |
| cs1-barrier-cubic | 1 | [5, 5] | 135 | 15 | 34 | 7 | 595 | 347 | 74 | 228 |  | 1.8e-15 | [0.30408304250605717, 0.37864547475533805] |
| cs1-barrier-cubic | 2 | [5, 5] | 135 | 15 | 61 | 7 | 1303 | 900 | 125 | 381 |  | 1.8e-15 | [0.11627209374533828, 0.1389505532098493] |
| cs1-barrier-cubic | 4 | [5, 5] | 135 | 15 | 113 | 7 | 3403 | 2704 | 225 | 681 |  | 1.8e-15 | [0.03456465239121619, 0.042780303588072055] |
| cs1-barrier-cubic | 8 | [5, 5] | 135 | 15 | 216 | 7 | 10423 | 9137 | 424 | 1278 |  | 2.2e-15 | [0.009358975287879271, 0.011228892669101445] |
| cs3-lv-cubic | 1 | [5, 5] | 360 | 40 | 36 | 14 | 969 | 363 | 128 | 396 |  | 1.7e-15 | [0.19527056404672166, 0.34702060770946064] |
| cs3-lv-cubic | 2 | [5, 5] | 360 | 40 | 60 | 14 | 1673 | 786 | 208 | 636 |  | 1.4e-15 | [0.09363647358891529, 0.13664468890319711] |
| cs3-lv-cubic | 4 | [5, 5] | 360 | 40 | 105 | 14 | 3459 | 2045 | 362 | 1098 |  | 1.4e-15 | [0.031497502620483966, 0.045013124859413035] |
| cs3-lv-cubic | 8 | [5, 5] | 360 | 40 | 194 | 14 | 8630 | 6177 | 660 | 1992 |  | 1.5e-15 | [0.008977230976848582, 0.013269403026591464] |
| cs4-feynman-cubic | 1 | [5, 5] | 135 | 15 | 41 | 7 | 721 | 438 | 81 | 249 |  | 1.8e-15 | [0.2903580365495833, 0.3517981911437879] |
| cs4-feynman-cubic | 2 | [5, 5] | 135 | 15 | 71 | 7 | 1543 | 1090 | 135 | 411 |  | 1.6e-15 | [0.11321466849862856, 0.12389687866581972] |
| cs4-feynman-cubic | 4 | [5, 5] | 135 | 15 | 132 | 7 | 4087 | 3293 | 244 | 738 |  | 1.8e-15 | [0.03394459102670879, 0.03655521692211418] |
| cs4-feynman-cubic | 8 | [5, 5] | 135 | 15 | 254 | 7 | 12703 | 11227 | 462 | 1392 |  | 2.2e-15 | [0.009230775073067755, 0.01008408357113837] |
| cs5b-tab4-cubic | 1 | [5, 5] | 378 | 42 | 74 | 12 | 2210 | 1351 | 276 | 837 |  | 5.0e-14 | [1.4062685417096112, 9.527196386089882] |
| cs5b-tab4-cubic | 2 | [5, 5] | 378 | 42 | 135 | 12 | 5271 | 3829 | 498 | 1503 |  | 7.1e-14 | [0.5665096733576332, 4.114781871402228] |
| cs5b-tab4-cubic | 4 | [5, 5] | 378 | 42 | 260 | 12 | 15347 | 12723 | 951 | 2862 |  | 6.0e-14 | [0.1688742530633092, 1.2725580046742513] |
| cs5b-tab4-cubic | 8 | [5, 5] | 378 | 42 | 513 | 12 | 52197 | 47164 | 1875 | 5634 |  | 5.2e-14 | [0.0460827368451176, 0.3469778184369033] |
| mnist-d1-pwl |  | [5] | 47040 | 7840 | 6272 | 0 | 4986250 | 74490 | 62720 | 188170 | 1.3e-13 |  |  |
| e1-annulus-cubic | 1 | [4, 4] | 192 | 24 | 79 | 10 | 1565 | 888 | 190 | 578 |  | 3.9e-14 | [1.215568835660259, 11.760840028594618] |
| e1-annulus-cubic | 2 | [4, 4] | 192 | 24 | 153 | 10 | 4019 | 2792 | 370 | 1118 |  | 4.8e-14 | [0.47913111480759474, 4.657776353315108] |
| e1-annulus-cubic | 4 | [4, 4] | 192 | 24 | 293 | 10 | 10811 | 8556 | 698 | 2102 |  | 6.4e-14 | [0.13669063329165965, 1.3914808020796499] |
| e1-annulus-cubic | 8 | [4, 4] | 192 | 24 | 573 | 10 | 33611 | 29300 | 1354 | 4070 |  | 7.8e-14 | [0.03742131260685232, 0.37717371913049536] |
| cs5-moons-cubic | 1 | [5, 5] | 288 | 32 | 73 | 12 | 1757 | 928 | 206 | 628 |  | 3.2e-14 | [0.6541921834295864, 8.536200964521653] |
| cs5-moons-cubic | 2 | [5, 5] | 288 | 32 | 135 | 12 | 4155 | 2730 | 384 | 1162 |  | 3.9e-14 | [0.2776211955813026, 3.5882123058200026] |
| cs5-moons-cubic | 4 | [5, 5] | 288 | 32 | 258 | 12 | 11387 | 8791 | 726 | 2188 |  | 4.3e-14 | [0.08523771153438897, 1.1445994979522427] |
| cs5-moons-cubic | 8 | [5, 5] | 288 | 32 | 507 | 12 | 37109 | 32136 | 1428 | 4294 |  | 4.3e-14 | [0.02317330155004258, 0.32370280814416175] |
| magic-cubic | 1 | [5, 5] | 1080 | 120 | 297 | 14 | 19769 | 15492 | 1082 | 3258 |  | 2.5e-14 | [8.707980264457714, 5.764364716821418] |
| magic-cubic | 2 | [5, 5] | 1080 | 120 | 572 | 14 | 61885 | 53949 | 2048 | 6156 |  | 3.0e-14 | [3.853559979734708, 2.5453754917029814] |
| magic-cubic | 4 | [5, 5] | 1080 | 120 | 1123 | 14 | 215225 | 199992 | 3974 | 11934 |  | 4.4e-14 | [1.2026952389336723, 0.8052692834573073] |
| magic-cubic | 8 | [5, 5] | 1080 | 120 | 2224 | 14 | 792756 | 762988 | 7792 | 23388 |  | 4.3e-14 | [0.33530660600519646, 0.2235916848996767] |
| drybean-cubic | 1 | [5, 5] | 1242 | 138 | 268 | 20 | 22240 | 16726 | 1798 | 5407 |  | 2.7e-13 | [10.33685308349428, 8.63987501027878] |
| drybean-cubic | 2 | [5, 5] | 1242 | 138 | 516 | 20 | 66760 | 56729 | 3470 | 10423 |  | 3.4e-13 | [4.1170162593136554, 3.5410455086756003] |
| drybean-cubic | 4 | [5, 5] | 1242 | 138 | 1010 | 20 | 225874 | 206996 | 6800 | 20413 |  | 3.4e-13 | [1.3304768903442425, 1.0723363586092434] |
| drybean-cubic | 8 | [5, 5] | 1242 | 138 | 2000 | 20 | 827247 | 790405 | 13473 | 40432 |  | 4.4e-13 | [0.3760470608531295, 0.2923943165395909] |
| wdbc-cubic | 1 | [5, 5] | 1728 | 192 | 354 | 10 | 40694 | 32398 | 1396 | 4196 |  | 5.7e-14 | [3.661818852130421, 2.253807025076661] |
| wdbc-cubic | 2 | [5, 5] | 1728 | 192 | 673 | 10 | 129885 | 114782 | 2602 | 7814 |  | 7.1e-14 | [1.4011656948343678, 0.8972022573388169] |
| wdbc-cubic | 4 | [5, 5] | 1728 | 192 | 1306 | 10 | 456026 | 427404 | 5004 | 15020 |  | 5.7e-14 | [0.4175253566386932, 0.2770697931890049] |
| wdbc-cubic | 8 | [5, 5] | 1728 | 192 | 2569 | 10 | 1697273 | 1641889 | 9770 | 29318 |  | 9.2e-14 | [0.11340438787407638, 0.07614688092992025] |
| mnist-d1-cubic | 1 | [5] | 70560 | 7840 | 2471 | 10 | 1997215 | 28908 | 24710 | 74140 |  | 2.1e-14 | [38.61839660059318] |
| mnist-d1-cubic | 4 | [5] | 70560 | 7840 | 8826 | 10 | 7112990 | 105168 | 88260 | 264790 |  | 2.8e-14 | [4.441660925607113] |
| fashion-fckan-cubic | 1 | [5] | 70560 | 7840 | 3499 | 10 | 2824755 | 41245 | 34990 | 104980 |  | 2.8e-14 | [47.425528827836715] |
| fashion-fckan-cubic | 4 | [5] | 70560 | 7840 | 13446 | 10 | 10832090 | 160609 | 134460 | 403390 |  | 2.8e-14 | [5.339931320916481] |
| mnist-depth2-cubic | 1 | [5, 5] | 114336 | 12704 | 2321 | 36 | 1983969 | 91074 | 36908 | 110750 |  | 1.4e-14 | [27.690990649510685, 17.82500610821518] |
| mnist-depth2-cubic | 4 | [5, 5] | 114336 | 12704 | 8018 | 36 | 7394897 | 894121 | 127622 | 382892 |  | 2.0e-14 | [3.025777251018988, 7.096555144506152] |


## Head-to-head (paired queries)

| instance | pair | ReLU | n | KAN dec | ReLU dec | KAN proved | ReLU proved | KAN med s | ReLU med s | med ratio R/K | bound diff R-K | KAN tighter | ReLU tighter | KAN LPs | ReLU LPs | KAN stars | ReLU stars | KAN nodes | ReLU nodes | KAN bin | ReLU bin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 33 | 40 | 33 | 0.118 | 0.0412 | 0.367 | -0.0837 | 40 | 0 | 90 | 49 | 6 | 11 |  |  |  |  |
| cs1-barrier-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 40 | 40 | 40 | 0.118 | 0.164 | 1.33 | -0.00627 | 40 | 0 | 90 | 196 | 6 | 28 |  |  |  |  |
| cs1-barrier-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 33 | 40 | 33 | 0.118 | 0.188 | 1.97 |  |  |  | 90 |  | 6 |  |  |  |  |  |
| cs1-barrier-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 40 | 40 | 40 | 0.118 | 0.191 | 1.89 |  |  |  | 90 |  | 6 |  |  |  |  |  |
| cs1-barrier-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 40 | 33 | 40 | 33 | 0.123 | 0.00492 | 0.0397 | -0.0842 | 40 | 0 |  |  |  |  | 11 | 2 |  | 4 |
| cs1-barrier-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 40 | 40 | 40 | 40 | 0.123 | 0.00986 | 0.0892 | -0.00744 | 40 | 0 |  |  |  |  | 11 | 2 |  | 9 |
| cs1-barrier-cubic | IBP | relu-ibp@s1 | 40 | 35 | 24 | 35 | 24 | 0.00933 | 0.000365 | 0.0388 | -0.348 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | IBP | relu-ibp@s2 | 40 | 35 | 23 | 35 | 23 | 0.00933 | 0.000324 | 0.0355 | -0.31 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | IBP | relu-ibp@s4 | 40 | 35 | 22 | 35 | 22 | 0.00933 | 0.000366 | 0.038 | -0.319 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | IBP | relu-ibp@s8 | 40 | 35 | 22 | 35 | 22 | 0.00933 | 0.000517 | 0.0542 | -0.324 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | CROWN | relu-crown@s1 | 40 | 40 | 32 | 40 | 32 | 0.00854 | 0.000532 | 0.0601 | -0.0831 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | CROWN | relu-crown@s2 | 40 | 40 | 36 | 40 | 36 | 0.00854 | 0.000495 | 0.0569 | -0.0214 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | CROWN | relu-crown@s4 | 40 | 40 | 39 | 40 | 39 | 0.00854 | 0.000547 | 0.0621 | -0.0046 | 37 | 3 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | CROWN | relu-crown@s8 | 40 | 40 | 40 | 40 | 40 | 0.00854 | 0.000747 | 0.0886 | 0.000296 | 16 | 24 |  |  |  |  |  |  |  |  |
| cs1-barrier-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 33 | 40 | 33 | 0.0259 | 0.171 | 7.4 | -0.0824 | 40 | 0 | 16 |  | 1 |  |  |  |  |  |
| cs1-barrier-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 36 | 40 | 36 | 0.0259 | 0.179 | 7.36 | -0.0229 | 40 | 0 | 16 |  | 1 |  |  |  |  |  |
| cs1-barrier-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 40 | 40 | 40 | 0.0259 | 0.182 | 7.05 | -0.00526 | 40 | 0 | 16 |  | 1 |  |  |  |  |  |
| cs1-barrier-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 40 | 40 | 40 | 0.0259 | 0.188 | 7.69 | 0.000702 | 15 | 25 | 16 |  | 1 |  |  |  |  |  |
| cs1-barrier-cubic | approx star | relu-astar@s1 | 40 | 40 | 33 | 40 | 33 | 0.0259 | 0.0101 | 0.406 | -0.0824 | 40 | 0 | 16 | 10 | 1 |  |  |  |  |  |
| cs1-barrier-cubic | approx star | relu-astar@s2 | 40 | 40 | 36 | 40 | 36 | 0.0259 | 0.0126 | 0.506 | -0.0229 | 40 | 0 | 16 | 12 | 1 |  |  |  |  |  |
| cs1-barrier-cubic | approx star | relu-astar@s4 | 40 | 40 | 40 | 40 | 40 | 0.0259 | 0.0177 | 0.646 | -0.00523 | 40 | 0 | 16 | 20 | 1 |  |  |  |  |  |
| cs1-barrier-cubic | approx star | relu-astar@s8 | 40 | 40 | 40 | 40 | 40 | 0.0259 | 0.0267 | 1.1 | 0.000712 | 15 | 25 | 16 | 32 | 1 |  |  |  |  |  |
| cs1-barrier-pwl | exact star | relu-star | 40 | 40 | 40 | 40 | 40 | 0.207 | 0.0892 | 0.467 | -3.33e-16 | 0 | 0 | 258 | 129 | 18 | 18 |  |  |  |  |
| cs1-barrier-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 40 | 40 | 0.0334 | 0.0104 | 0.331 | 1.52e-12 | 0 | 16 |  |  |  |  | 24 | 2 | 140 | 8 |
| cs1-barrier-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 40 | 40 | 0.207 | 0.232 | 1.05 |  |  |  | 258 |  | 18 |  |  |  |  |  |
| cs1-barrier-pwl | IBP | relu-ibp | 40 | 37 | 0 | 37 | 0 | 0.00392 | 9.55e-05 | 0.0247 | -39.3 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-barrier-pwl | CROWN | relu-crown | 40 | 39 | 39 | 39 | 39 | 0.00281 | 0.000407 | 0.135 | 0.0013 | 15 | 25 |  |  |  |  |  |  |  |  |
| cs1-barrier-pwl | approx star | relu-astar | 40 | 39 | 39 | 39 | 39 | 0.0185 | 0.0154 | 0.804 | 0.00246 | 1 | 39 | 16 | 18 | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 38 | 40 | 38 | 0.175 | 0.0611 | 0.36 | -1.36 | 40 | 0 | 144 | 74 | 8 | 16 |  |  |  |  |
| cs1-ctrl-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 40 | 40 | 40 | 0.175 | 0.538 | 3.32 | -0.112 | 39 | 1 | 144 | 682 | 8 | 68 |  |  |  |  |
| cs1-ctrl-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 38 | 40 | 38 | 0.175 | 0.183 | 1.31 |  |  |  | 144 |  | 8 |  |  |  |  |  |
| cs1-ctrl-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 40 | 40 | 40 | 0.175 | 0.277 | 1.29 |  |  |  | 144 |  | 8 |  |  |  |  |  |
| cs1-ctrl-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 40 | 38 | 40 | 38 | 0.0987 | 0.00566 | 0.0525 | -1.36 | 40 | 0 |  |  |  |  | 6 | 2 |  | 5 |
| cs1-ctrl-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 40 | 40 | 40 | 40 | 0.0987 | 0.0109 | 0.0982 | -0.131 | 40 | 0 |  |  |  |  | 6 | 2 |  | 14 |
| cs1-ctrl-cubic | IBP | relu-ibp@s1 | 40 | 39 | 10 | 39 | 10 | 0.00938 | 0.000355 | 0.0348 | -9.01 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | IBP | relu-ibp@s2 | 40 | 39 | 9 | 39 | 9 | 0.00938 | 0.000309 | 0.0303 | -8.92 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | IBP | relu-ibp@s4 | 40 | 39 | 5 | 39 | 5 | 0.00938 | 0.000357 | 0.0352 | -9.66 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | IBP | relu-ibp@s8 | 40 | 39 | 4 | 39 | 4 | 0.00938 | 0.000539 | 0.0524 | -9.97 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | CROWN | relu-crown@s1 | 40 | 40 | 38 | 40 | 38 | 0.00878 | 0.000534 | 0.0585 | -1.22 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | CROWN | relu-crown@s2 | 40 | 40 | 40 | 40 | 40 | 0.00878 | 0.000483 | 0.0533 | -0.314 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | CROWN | relu-crown@s4 | 40 | 40 | 40 | 40 | 40 | 0.00878 | 0.000551 | 0.0613 | 0.0278 | 16 | 24 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | CROWN | relu-crown@s8 | 40 | 40 | 40 | 40 | 40 | 0.00878 | 0.000814 | 0.093 | 0.11 | 0 | 40 |  |  |  |  |  |  |  |  |
| cs1-ctrl-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 38 | 40 | 38 | 0.0272 | 0.198 | 7.3 | -1.33 | 40 | 0 | 16 |  | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 40 | 40 | 40 | 0.0272 | 0.211 | 7.77 | -0.451 | 40 | 0 | 16 |  | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 40 | 40 | 40 | 0.0272 | 0.21 | 7.92 | -0.0859 | 34 | 6 | 16 |  | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 40 | 40 | 40 | 0.0272 | 0.219 | 8.22 | 0.0264 | 6 | 34 | 16 |  | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | approx star | relu-astar@s1 | 40 | 40 | 38 | 40 | 38 | 0.0272 | 0.011 | 0.436 | -1.33 | 40 | 0 | 16 | 12 | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | approx star | relu-astar@s2 | 40 | 40 | 40 | 40 | 40 | 0.0272 | 0.0164 | 0.612 | -0.451 | 40 | 0 | 16 | 18 | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | approx star | relu-astar@s4 | 40 | 40 | 40 | 40 | 40 | 0.0272 | 0.0266 | 0.978 | -0.0859 | 34 | 6 | 16 | 30 | 1 |  |  |  |  |  |
| cs1-ctrl-cubic | approx star | relu-astar@s8 | 40 | 40 | 40 | 40 | 40 | 0.0272 | 0.0525 | 2.03 | 0.0264 | 6 | 34 | 16 | 58 | 1 |  |  |  |  |  |
| cs1-ctrl-pwl | exact star | relu-star | 40 | 40 | 40 | 40 | 40 | 2.03 | 3.74 | 1.61 | 2.35e-14 | 0 | 0 | 2480 | 4664 | 203 | 203 |  |  |  |  |
| cs1-ctrl-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 40 | 40 | 0.312 | 0.0412 | 0.13 | 1.35e-11 | 11 | 13 |  |  |  |  | 818 | 2 | 140 | 37 |
| cs1-ctrl-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 40 | 40 | 2.03 | 0.278 | 0.101 |  |  |  | 2480 |  | 203 |  |  |  |  |  |
| cs1-ctrl-pwl | IBP | relu-ibp | 40 | 39 | 0 | 39 | 0 | 0.00722 | 8.68e-05 | 0.0129 | -2.18e+03 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs1-ctrl-pwl | CROWN | relu-crown | 40 | 40 | 40 | 40 | 40 | 0.00609 | 0.000381 | 0.0651 | 0.874 | 5 | 35 |  |  |  |  |  |  |  |  |
| cs1-ctrl-pwl | approx star | relu-astar | 40 | 40 | 40 | 40 | 40 | 0.0247 | 0.0587 | 2.53 | 0.796 | 0 | 40 | 16 | 76 | 1 |  |  |  |  |  |
| cs2-toy-cubic | hybrid star vs exact star | relu-star@s1 | 36 | 36 | 36 | 0 | 0 | 0.344 | 0.338 | 0.798 | 1.04 | 0 | 36 | 279 | 381 | 19 | 65 |  |  |  |  |
| cs2-toy-cubic | hybrid star vs exact star | relu-star@s4 | 36 | 36 | 36 | 0 | 0 | 0.344 | 2.72 | 7.72 | 0.0406 | 2 | 34 | 279 | 3173 | 19 | 220 |  |  |  |  |
| cs2-toy-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 36 | 36 | 36 | 0 | 0 | 0.0742 | 0.00782 | 0.107 | 1.05 | 0 | 36 |  |  |  |  | 4 | 2 |  | 9 |
| cs2-toy-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 36 | 36 | 36 | 0 | 0 | 0.0742 | 0.0202 | 0.287 | 0.0505 | 0 | 36 |  |  |  |  | 4 | 2 |  | 26 |
| cs2-toy-cubic | IBP | relu-ibp@s1 | 36 | 36 | 36 | 0 | 0 | 0.00943 | 0.000371 | 0.0381 | 22 | 0 | 36 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | IBP | relu-ibp@s2 | 36 | 36 | 36 | 0 | 0 | 0.00943 | 0.000332 | 0.0335 | 23 | 0 | 36 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | IBP | relu-ibp@s4 | 36 | 36 | 36 | 0 | 0 | 0.00943 | 0.000428 | 0.045 | 26.1 | 0 | 36 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | IBP | relu-ibp@s8 | 36 | 36 | 36 | 0 | 0 | 0.00943 | 0.000744 | 0.0812 | 25.9 | 0 | 36 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | CROWN | relu-crown@s1 | 36 | 36 | 36 | 0 | 0 | 0.00867 | 0.000553 | 0.0599 | 1.03 | 3 | 33 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | CROWN | relu-crown@s2 | 36 | 36 | 36 | 0 | 0 | 0.00867 | 0.000515 | 0.0593 | 0.19 | 5 | 31 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | CROWN | relu-crown@s4 | 36 | 36 | 36 | 0 | 0 | 0.00867 | 0.000651 | 0.0741 | 0.0334 | 14 | 22 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | CROWN | relu-crown@s8 | 36 | 36 | 36 | 0 | 0 | 0.00867 | 0.00112 | 0.132 | -0.0257 | 20 | 16 |  |  |  |  |  |  |  |  |
| cs2-toy-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.193 | 7.24 | 0.989 | 0 | 36 | 16 |  | 1 |  |  |  |  |  |
| cs2-toy-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.188 | 7.38 | 0.241 | 0 | 36 | 16 |  | 1 |  |  |  |  |  |
| cs2-toy-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.214 | 8.09 | 0.0475 | 6 | 30 | 16 |  | 1 |  |  |  |  |  |
| cs2-toy-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.218 | 7.94 | -0.0132 | 30 | 6 | 16 |  | 1 |  |  |  |  |  |
| cs2-toy-cubic | approx star | relu-astar@s1 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.0178 | 0.646 | 0.989 | 0 | 36 | 16 | 20 | 1 |  |  |  |  |  |
| cs2-toy-cubic | approx star | relu-astar@s2 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.0265 | 1.01 | 0.241 | 0 | 36 | 16 | 30 | 1 |  |  |  |  |  |
| cs2-toy-cubic | approx star | relu-astar@s4 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.0501 | 1.86 | 0.0459 | 6 | 30 | 16 | 54 | 1 |  |  |  |  |  |
| cs2-toy-cubic | approx star | relu-astar@s8 | 36 | 36 | 36 | 0 | 0 | 0.0269 | 0.0948 | 3.59 | -0.0138 | 31 | 5 | 16 | 106 | 1 |  |  |  |  |  |
| cs2-toy-pwl | exact star | relu-star | 36 | 36 | 36 | 0 | 0 | 3.21 | 7.19 | 2.18 | 4.77e-15 | 0 | 0 | 4047 | 8565 | 348 | 348 |  |  |  |  |
| cs2-toy-pwl | exact MILP | relu-milp | 36 | 36 | 36 | 0 | 0 | 0.366 | 0.192 | 0.62 | -4.69e-07 | 25 | 6 |  |  |  |  | 940 | 2 | 140 | 46 |
| cs2-toy-pwl | IBP | relu-ibp | 36 | 36 | 36 | 0 | 0 | 0.00694 | 9.26e-05 | 0.0129 | 1.2e+03 | 0 | 36 |  |  |  |  |  |  |  |  |
| cs2-toy-pwl | CROWN | relu-crown | 36 | 36 | 36 | 0 | 0 | 0.00618 | 0.000404 | 0.0667 | 0.686 | 1 | 35 |  |  |  |  |  |  |  |  |
| cs2-toy-pwl | approx star | relu-astar | 36 | 36 | 36 | 0 | 0 | 0.0252 | 0.0726 | 3.18 | 0.0643 | 6 | 30 | 16 | 93 | 1 |  |  |  |  |  |
| cs3-lv-cubic | hybrid star vs exact star | relu-star@s1 | 21 | 21 | 21 | 21 | 21 | 0.231 | 0.077 | 0.35 | -0.00727 | 21 | 0 | 146 | 84 | 4 | 18 |  |  |  |  |
| cs3-lv-cubic | hybrid star vs exact star | relu-star@s4 | 21 | 21 | 21 | 21 | 21 | 0.231 | 0.236 | 0.972 | -0.000636 | 21 | 0 | 146 | 264 | 4 | 43 |  |  |  |  |
| cs3-lv-cubic | hybrid star vs abcrown | abcrown@s1 | 21 | 21 | 21 | 21 | 21 | 0.231 | 0.281 | 0.92 |  |  |  | 146 |  | 4 |  |  |  |  |  |
| cs3-lv-cubic | hybrid star vs abcrown | abcrown@s4 | 21 | 21 | 21 | 21 | 21 | 0.231 | 0.245 | 1.03 |  |  |  | 146 |  | 4 |  |  |  |  |  |
| cs3-lv-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 21 | 21 | 21 | 21 | 21 | 2.14 | 0.00614 | 0.00314 | -0.00624 | 21 | 0 |  |  |  |  | 852 | 2 |  | 5 |
| cs3-lv-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 21 | 21 | 21 | 21 | 21 | 2.14 | 0.00971 | 0.00506 | -1.55e-05 | 11 | 10 |  |  |  |  | 852 | 2 |  | 9 |
| cs3-lv-cubic | IBP | relu-ibp@s1 | 21 | 21 | 20 | 21 | 20 | 0.0214 | 0.000411 | 0.0182 | -0.0217 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | IBP | relu-ibp@s2 | 21 | 21 | 20 | 21 | 20 | 0.0214 | 0.00036 | 0.0161 | -0.0233 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | IBP | relu-ibp@s4 | 21 | 21 | 20 | 21 | 20 | 0.0214 | 0.000421 | 0.0191 | -0.0213 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | IBP | relu-ibp@s8 | 21 | 21 | 20 | 21 | 20 | 0.0214 | 0.000416 | 0.0212 | -0.0206 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | CROWN | relu-crown@s1 | 21 | 21 | 21 | 21 | 21 | 0.0207 | 0.000576 | 0.0272 | -0.0075 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | CROWN | relu-crown@s2 | 21 | 21 | 21 | 21 | 21 | 0.0207 | 0.00055 | 0.0255 | -0.00276 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | CROWN | relu-crown@s4 | 21 | 21 | 21 | 21 | 21 | 0.0207 | 0.000608 | 0.029 | -0.000749 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | CROWN | relu-crown@s8 | 21 | 21 | 21 | 21 | 21 | 0.0207 | 0.000565 | 0.0319 | -0.000148 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.216 | 4.43 | -0.00903 | 21 | 0 | 26 |  | 1 |  |  |  |  |  |
| cs3-lv-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.208 | 4.26 | -0.0031 | 21 | 0 | 26 |  | 1 |  |  |  |  |  |
| cs3-lv-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.204 | 4.02 | -0.00118 | 21 | 0 | 26 |  | 1 |  |  |  |  |  |
| cs3-lv-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.205 | 4.26 | -0.000728 | 21 | 0 | 26 |  | 1 |  |  |  |  |  |
| cs3-lv-cubic | approx star | relu-astar@s1 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.011 | 0.233 | -0.00756 | 21 | 0 | 26 | 12 | 1 |  |  |  |  |  |
| cs3-lv-cubic | approx star | relu-astar@s2 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.0142 | 0.311 | -0.00259 | 21 | 0 | 26 | 14 | 1 |  |  |  |  |  |
| cs3-lv-cubic | approx star | relu-astar@s4 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.0199 | 0.415 | -0.000695 | 21 | 0 | 26 | 20 | 1 |  |  |  |  |  |
| cs3-lv-cubic | approx star | relu-astar@s8 | 21 | 21 | 21 | 21 | 21 | 0.0504 | 0.0287 | 0.591 | -9.29e-05 | 20 | 1 | 26 | 32 | 1 |  |  |  |  |  |
| cs3-lv-pwl | exact star | relu-star | 21 | 21 | 21 | 21 | 21 | 1.84 | 0.701 | 0.346 | 2.22e-16 | 0 | 0 | 2301 | 800 | 68 | 68 |  |  |  |  |
| cs3-lv-pwl | exact MILP | relu-milp | 21 | 21 | 21 | 21 | 21 | 0.0845 | 0.0219 | 0.266 | 1.36e-05 | 8 | 12 |  |  |  |  | 42 | 2 | 240 | 17 |
| cs3-lv-pwl | exact: KAN star vs abcrown | abcrown | 21 | 21 | 21 | 21 | 21 | 1.84 | 0.261 | 0.148 |  |  |  | 2301 |  | 68 |  |  |  |  |  |
| cs3-lv-pwl | IBP | relu-ibp | 21 | 21 | 0 | 21 | 0 | 0.0106 | 0.000105 | 0.00997 | -4.39 | 21 | 0 |  |  |  |  |  |  |  |  |
| cs3-lv-pwl | CROWN | relu-crown | 21 | 21 | 21 | 21 | 21 | 0.0092 | 0.000694 | 0.0707 | -5.48e-05 | 15 | 6 |  |  |  |  |  |  |  |  |
| cs3-lv-pwl | approx star | relu-astar | 21 | 21 | 21 | 21 | 21 | 0.0353 | 0.0279 | 0.863 | 5.06e-05 | 6 | 15 | 26 | 36 | 1 |  |  |  |  |  |
| cs4-feynman-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 33 | 40 | 33 | 0.225 | 0.107 | 0.473 | -0.0983 | 40 | 0 | 182 | 128 | 10 | 20 |  |  |  |  |
| cs4-feynman-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 40 | 40 | 40 | 0.225 | 0.961 | 4.44 | -0.00519 | 36 | 4 | 182 | 1118 | 10 | 94 |  |  |  |  |
| cs4-feynman-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 33 | 40 | 33 | 0.225 | 0.182 | 0.903 |  |  |  | 182 |  | 10 |  |  |  |  |  |
| cs4-feynman-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 40 | 40 | 40 | 0.225 | 0.228 | 1.23 |  |  |  | 182 |  | 10 |  |  |  |  |  |
| cs4-feynman-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 40 | 33 | 40 | 33 | 0.0984 | 0.00636 | 0.0623 | -0.102 | 40 | 0 |  |  |  |  | 13 | 2 |  | 7 |
| cs4-feynman-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 40 | 40 | 40 | 40 | 0.0984 | 0.0129 | 0.138 | -0.00653 | 38 | 2 |  |  |  |  | 13 | 2 |  | 18 |
| cs4-feynman-cubic | IBP | relu-ibp@s1 | 40 | 35 | 0 | 35 | 0 | 0.00971 | 0.000361 | 0.0362 | -1.06 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | IBP | relu-ibp@s2 | 40 | 35 | 0 | 35 | 0 | 0.00971 | 0.000329 | 0.0341 | -1.27 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | IBP | relu-ibp@s4 | 40 | 35 | 0 | 35 | 0 | 0.00971 | 0.000407 | 0.0423 | -1.36 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | IBP | relu-ibp@s8 | 40 | 35 | 0 | 35 | 0 | 0.00971 | 0.000649 | 0.0655 | -1.43 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | CROWN | relu-crown@s1 | 40 | 37 | 30 | 37 | 30 | 0.00857 | 0.000529 | 0.0569 | -0.115 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | CROWN | relu-crown@s2 | 40 | 37 | 34 | 37 | 34 | 0.00857 | 0.000501 | 0.0577 | -0.0275 | 37 | 3 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | CROWN | relu-crown@s4 | 40 | 37 | 36 | 37 | 36 | 0.00857 | 0.000611 | 0.07 | -0.00538 | 26 | 14 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | CROWN | relu-crown@s8 | 40 | 37 | 37 | 37 | 37 | 0.00857 | 0.00094 | 0.109 | 0.00241 | 9 | 31 |  |  |  |  |  |  |  |  |
| cs4-feynman-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 38 | 32 | 38 | 32 | 0.0273 | 0.167 | 6.29 | -0.0972 | 40 | 0 | 16 |  | 1 |  |  |  |  |  |
| cs4-feynman-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 38 | 38 | 38 | 38 | 0.0273 | 0.183 | 7.11 | -0.028 | 39 | 1 | 16 |  | 1 |  |  |  |  |  |
| cs4-feynman-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 38 | 39 | 38 | 39 | 0.0273 | 0.21 | 7.68 | -0.00185 | 26 | 14 | 16 |  | 1 |  |  |  |  |  |
| cs4-feynman-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 38 | 39 | 38 | 39 | 0.0273 | 0.224 | 7.86 | 0.00523 | 6 | 34 | 16 |  | 1 |  |  |  |  |  |
| cs4-feynman-cubic | approx star | relu-astar@s1 | 40 | 38 | 32 | 38 | 32 | 0.0273 | 0.013 | 0.509 | -0.0972 | 40 | 0 | 16 | 16 | 1 |  |  |  |  |  |
| cs4-feynman-cubic | approx star | relu-astar@s2 | 40 | 38 | 38 | 38 | 38 | 0.0273 | 0.019 | 0.727 | -0.0279 | 39 | 1 | 16 | 21 | 1 |  |  |  |  |  |
| cs4-feynman-cubic | approx star | relu-astar@s4 | 40 | 38 | 39 | 38 | 39 | 0.0273 | 0.034 | 1.23 | -0.00185 | 26 | 14 | 16 | 39 | 1 |  |  |  |  |  |
| cs4-feynman-cubic | approx star | relu-astar@s8 | 40 | 38 | 39 | 38 | 39 | 0.0273 | 0.0646 | 2.41 | 0.00524 | 6 | 34 | 16 | 75 | 1 |  |  |  |  |  |
| cs4-feynman-pwl | exact star | relu-star | 40 | 40 | 40 | 40 | 40 | 1.89 | 2.82 | 1.66 | -5e-16 | 0 | 0 | 2330 | 3480 | 180 | 180 |  |  |  |  |
| cs4-feynman-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 40 | 40 | 0.154 | 0.0461 | 0.294 | 1.81e-12 | 9 | 18 |  |  |  |  | 404 | 2 | 140 | 32 |
| cs4-feynman-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 40 | 40 | 1.89 | 0.286 | 0.158 |  |  |  | 2330 |  | 180 |  |  |  |  |  |
| cs4-feynman-pwl | IBP | relu-ibp | 40 | 40 | 0 | 40 | 0 | 0.00679 | 9.02e-05 | 0.013 | -90.2 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs4-feynman-pwl | CROWN | relu-crown | 40 | 39 | 31 | 39 | 31 | 0.00595 | 0.000393 | 0.0631 | -0.0448 | 37 | 3 |  |  |  |  |  |  |  |  |
| cs4-feynman-pwl | approx star | relu-astar | 40 | 40 | 38 | 40 | 38 | 0.0254 | 0.0521 | 2.21 | -0.00728 | 32 | 8 | 16 | 67 | 1 |  |  |  |  |  |
| cs5-moons-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 38 | 40 | 38 | 0.33 | 0.187 | 0.593 | -6.41 | 40 | 0 | 224 | 205 | 9 | 47 |  |  |  |  |
| cs5-moons-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 39 | 40 | 39 | 0.33 | 1.54 | 3.72 | -0.407 | 39 | 1 | 224 | 1704 | 9 | 156 |  |  |  |  |
| cs5-moons-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 38 | 40 | 38 | 0.33 | 0.13 | 0.415 |  |  |  | 224 |  | 9 |  |  |  |  |  |
| cs5-moons-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 39 | 40 | 39 | 0.33 | 0.13 | 0.374 |  |  |  | 224 |  | 9 |  |  |  |  |  |
| cs5-moons-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 40 | 38 | 40 | 38 | 0.254 | 0.00492 | 0.0204 | -6.27 | 40 | 0 |  |  |  |  | 20 | 1 | 40 | 8 |
| cs5-moons-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 40 | 39 | 40 | 39 | 0.254 | 0.0145 | 0.0719 | -0.381 | 39 | 1 |  |  |  |  | 20 | 1 | 40 | 20 |
| cs5-moons-cubic | IBP | relu-ibp@s1 | 40 | 39 | 1 | 39 | 1 | 0.0165 | 0.000384 | 0.0215 | -87.9 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | IBP | relu-ibp@s2 | 40 | 39 | 4 | 39 | 4 | 0.0165 | 0.000406 | 0.0243 | -105 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | IBP | relu-ibp@s4 | 40 | 39 | 4 | 39 | 4 | 0.0165 | 0.000564 | 0.0337 | -115 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | IBP | relu-ibp@s8 | 40 | 39 | 3 | 39 | 3 | 0.0165 | 0.00153 | 0.0903 | -119 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN | relu-crown@s1 | 40 | 39 | 36 | 39 | 36 | 0.0174 | 0.000522 | 0.0285 | -6.61 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN | relu-crown@s2 | 40 | 39 | 39 | 39 | 39 | 0.0174 | 0.00055 | 0.031 | -2.11 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN | relu-crown@s4 | 40 | 39 | 39 | 39 | 39 | 0.0174 | 0.000764 | 0.0461 | -0.494 | 39 | 1 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN | relu-crown@s8 | 40 | 39 | 39 | 39 | 39 | 0.0174 | 0.00223 | 0.121 | -0.126 | 32 | 8 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 40 | 39 | 37 | 39 | 37 | 0.0234 | 0.171 | 7.27 | -6.02 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s2 | 40 | 39 | 39 | 39 | 39 | 0.0234 | 0.18 | 7.6 | -1.65 | 39 | 1 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 40 | 39 | 39 | 39 | 39 | 0.0234 | 0.193 | 7.87 | -0.212 | 27 | 13 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s8 | 40 | 39 | 39 | 39 | 39 | 0.0234 | 0.21 | 8.97 | 0.213 | 13 | 27 |  |  |  |  |  |  |  |  |
| cs5-moons-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 37 | 40 | 37 | 0.0405 | 0.171 | 4.4 | -6.51 | 40 | 0 | 21 |  | 1 |  |  |  |  |  |
| cs5-moons-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 39 | 40 | 39 | 0.0405 | 0.18 | 4.65 | -1.95 | 40 | 0 | 21 |  | 1 |  |  |  |  |  |
| cs5-moons-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 39 | 40 | 39 | 0.0405 | 0.193 | 4.75 | -0.387 | 38 | 2 | 21 |  | 1 |  |  |  |  |  |
| cs5-moons-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 39 | 40 | 39 | 0.0405 | 0.21 | 5.03 | -0.019 | 22 | 18 | 21 |  | 1 |  |  |  |  |  |
| cs5-moons-cubic | approx star | relu-astar@s1 | 40 | 40 | 37 | 40 | 37 | 0.0405 | 0.014 | 0.376 | -6.51 | 40 | 0 | 21 | 17 | 1 |  |  |  |  |  |
| cs5-moons-cubic | approx star | relu-astar@s2 | 40 | 40 | 39 | 40 | 39 | 0.0405 | 0.0191 | 0.464 | -1.95 | 40 | 0 | 21 | 23 | 1 |  |  |  |  |  |
| cs5-moons-cubic | approx star | relu-astar@s4 | 40 | 40 | 39 | 40 | 39 | 0.0405 | 0.0346 | 0.825 | -0.387 | 38 | 2 | 21 | 41 | 1 |  |  |  |  |  |
| cs5-moons-cubic | approx star | relu-astar@s8 | 40 | 40 | 39 | 40 | 39 | 0.0405 | 0.0703 | 1.72 | -0.019 | 21 | 19 | 21 | 84 | 1 |  |  |  |  |  |
| cs5-moons-pwl | exact star | relu-star | 40 | 40 | 40 | 40 | 40 | 0.31 | 0.0691 | 0.223 | -2.66e-15 | 0 | 0 | 380 | 78 | 14 | 14 |  |  |  |  |
| cs5-moons-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 40 | 40 | 0.0177 | 0.00601 | 0.567 | 1.7e-13 | 1 | 13 |  |  |  |  | 6 | 1 | 120 | 8 |
| cs5-moons-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 40 | 40 | 0.31 | 0.129 | 0.444 |  |  |  | 380 |  | 14 |  |  |  |  |  |
| cs5-moons-pwl | IBP | relu-ibp | 40 | 35 | 0 | 35 | 0 | 0.00644 | 5.14e-05 | 0.00769 | -1.48e+03 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5-moons-pwl | CROWN | relu-crown | 40 | 35 | 33 | 35 | 33 | 0.00728 | 0.000228 | 0.0319 | -0.037 | 21 | 18 |  |  |  |  |  |  |  |  |
| cs5-moons-pwl | CROWN-best vs alpha-CROWN | lirpa-alpha | 40 | 35 | 38 | 35 | 38 | 0.00938 | 0.186 | 18 | 0.699 | 3 | 36 |  |  |  |  |  |  |  |  |
| cs5-moons-pwl | approx star | relu-astar | 40 | 36 | 39 | 36 | 39 | 0.026 | 0.0119 | 0.498 | 0.303 | 4 | 35 | 21 | 16 | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 29 | 40 | 29 | 0.0734 | 0.0597 | 0.912 | -11.2 | 40 | 0 | 50 | 62 | 2 | 16 |  |  |  |  |
| cs5b-tab4-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 40 | 40 | 40 | 0.0734 | 0.0678 | 1.04 | -0.84 | 40 | 0 | 50 | 74 | 2 | 16 |  |  |  |  |
| cs5b-tab4-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 29 | 40 | 29 | 0.0734 | 0.133 | 1.57 |  |  |  | 50 |  | 2 |  |  |  |  |  |
| cs5b-tab4-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 40 | 40 | 40 | 0.0734 | 0.146 | 1.98 |  |  |  | 50 |  | 2 |  |  |  |  |  |
| cs5b-tab4-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 40 | 29 | 40 | 29 | 2.08 | 0.0076 | 0.0038 | -11.3 | 40 | 0 |  |  |  |  | 906 | 2 | 40 | 4 |
| cs5b-tab4-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 40 | 40 | 40 | 40 | 2.08 | 0.02 | 0.00978 | -0.913 | 40 | 0 |  |  |  |  | 906 | 2 | 40 | 5 |
| cs5b-tab4-cubic | IBP | relu-ibp@s1 | 40 | 40 | 0 | 40 | 0 | 0.0185 | 0.000376 | 0.0187 | -74.9 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | IBP | relu-ibp@s2 | 40 | 40 | 1 | 40 | 1 | 0.0185 | 0.000395 | 0.0221 | -49.2 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | IBP | relu-ibp@s4 | 40 | 40 | 3 | 40 | 3 | 0.0185 | 0.000529 | 0.0287 | -39 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | IBP | relu-ibp@s8 | 40 | 40 | 5 | 40 | 5 | 0.0185 | 0.00115 | 0.0591 | -38 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN | relu-crown@s1 | 40 | 40 | 25 | 40 | 25 | 0.0208 | 0.000505 | 0.0231 | -12.1 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN | relu-crown@s2 | 40 | 40 | 38 | 40 | 38 | 0.0208 | 0.000523 | 0.0248 | -3.68 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN | relu-crown@s4 | 40 | 40 | 40 | 40 | 40 | 0.0208 | 0.000673 | 0.0333 | -0.959 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN | relu-crown@s8 | 40 | 40 | 40 | 40 | 40 | 0.0208 | 0.00141 | 0.0689 | -0.2 | 39 | 1 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 28 | 40 | 28 | 0.0284 | 0.184 | 6.62 | -11.4 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 38 | 40 | 38 | 0.0284 | 0.182 | 5.99 | -3.48 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 40 | 40 | 40 | 0.0284 | 0.176 | 6.21 | -0.864 | 39 | 1 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 40 | 40 | 40 | 0.0284 | 0.198 | 7.31 | -0.142 | 34 | 6 |  |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 28 | 40 | 28 | 0.0455 | 0.184 | 4.25 | -11.4 | 40 | 0 | 22 |  | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 38 | 40 | 38 | 0.0455 | 0.182 | 4.04 | -3.49 | 40 | 0 | 22 |  | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 40 | 40 | 40 | 0.0455 | 0.176 | 3.74 | -0.887 | 40 | 0 | 22 |  | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 40 | 40 | 40 | 0.0455 | 0.198 | 4.55 | -0.159 | 35 | 5 | 22 |  | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | approx star | relu-astar@s1 | 40 | 40 | 28 | 40 | 28 | 0.0455 | 0.00995 | 0.214 | -11.4 | 40 | 0 | 22 | 10 | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | approx star | relu-astar@s2 | 40 | 40 | 38 | 40 | 38 | 0.0455 | 0.00927 | 0.225 | -3.48 | 40 | 0 | 22 | 10 | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | approx star | relu-astar@s4 | 40 | 40 | 40 | 40 | 40 | 0.0455 | 0.012 | 0.251 | -0.887 | 40 | 0 | 22 | 12 | 1 |  |  |  |  |  |
| cs5b-tab4-cubic | approx star | relu-astar@s8 | 40 | 40 | 40 | 40 | 40 | 0.0455 | 0.0186 | 0.384 | -0.159 | 35 | 5 | 22 | 18 | 1 |  |  |  |  |  |
| cs5b-tab4-pwl | exact star | relu-star | 40 | 40 | 40 | 39 | 39 | 0.0514 | 0.0106 | 0.192 | 4.44e-15 | 0 | 0 | 56 | 12 | 3 | 3 |  |  |  |  |
| cs5b-tab4-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 39 | 39 | 0.006 | 0.00691 | 1.15 | -7.37e-14 | 7 | 5 |  |  |  |  | 2 | 2 | 120 | 2 |
| cs5b-tab4-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 39 | 39 | 0.0514 | 0.133 | 2.67 |  |  |  | 56 |  | 3 |  |  |  |  |  |
| cs5b-tab4-pwl | IBP | relu-ibp | 40 | 38 | 1 | 37 | 0 | 0.00296 | 5.5e-05 | 0.0183 | -226 | 40 | 0 |  |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | CROWN | relu-crown | 40 | 39 | 40 | 38 | 39 | 0.00371 | 0.000201 | 0.0504 | 0.0406 | 8 | 27 |  |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | CROWN-best vs alpha-CROWN | lirpa-alpha | 40 | 39 | 40 | 38 | 39 | 0.00619 | 0.17 | 26.6 | 0.0528 | 0 | 35 |  |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | approx star | relu-astar | 40 | 39 | 40 | 38 | 39 | 0.023 | 0.00565 | 0.239 | 0.0621 | 0 | 35 | 22 | 6 | 1 |  |  |  |  |  |
| drybean-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 39 | 7 | 38 | 6 | 0.322 | 50.4 | 95.6 | -9.09 | 25 | 0 | 140 | 49866 | 4 | 3456 |  |  |  |  |
| drybean-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 39 | 27 | 38 | 26 | 0.322 | 21.9 | 48.7 | -0.822 | 28 | 0 | 140 | 17442 | 4 | 1180 |  |  |  |  |
| drybean-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 39 | 13 | 38 | 12 | 0.322 | 0.0345 | 0.147 |  |  |  | 140 |  | 4 |  |  |  |  |  |
| drybean-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 39 | 39 | 38 | 38 | 0.322 | 0.601 | 1.75 |  |  |  | 140 |  | 4 |  |  |  |  |  |
| drybean-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 39 | 13 | 38 | 12 | 38.2 | 0.431 | 0.0114 | -9.19 | 40 | 0 |  |  |  |  | 5992 | 6 | 88 | 18 |
| drybean-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 39 | 39 | 38 | 38 | 38.2 | 1.69 | 0.0446 | -0.537 | 39 | 1 |  |  |  |  | 5992 | 6 | 88 | 16 |
| drybean-cubic | IBP | relu-ibp@s1 | 40 | 36 | 1 | 35 | 0 | 0.0564 | 0.000844 | 0.0146 | -379 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | IBP | relu-ibp@s2 | 40 | 36 | 1 | 35 | 0 | 0.0564 | 0.00219 | 0.0397 | -274 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | IBP | relu-ibp@s4 | 40 | 36 | 1 | 35 | 0 | 0.0564 | 0.00611 | 0.106 | -235 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | IBP | relu-ibp@s8 | 40 | 36 | 1 | 35 | 0 | 0.0564 | 0.0212 | 0.37 | -238 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN | relu-crown@s1 | 40 | 39 | 5 | 38 | 4 | 0.0576 | 0.00106 | 0.0179 | -19.6 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN | relu-crown@s2 | 40 | 39 | 26 | 38 | 25 | 0.0576 | 0.00264 | 0.0468 | -4.43 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN | relu-crown@s4 | 40 | 39 | 37 | 38 | 36 | 0.0576 | 0.00878 | 0.152 | -1.15 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN | relu-crown@s8 | 40 | 39 | 39 | 38 | 38 | 0.0576 | 0.0334 | 0.57 | -0.253 | 39 | 1 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 7 | 39 | 6 | 0.0729 | 0.222 | 3.03 | -13.6 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 31 | 39 | 30 | 0.0729 | 0.24 | 3.26 | -3.43 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 38 | 39 | 37 | 0.0729 | 0.296 | 3.9 | -0.915 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 39 | 39 | 38 | 0.0729 | 0.456 | 6.17 | -0.213 | 37 | 3 |  |  |  |  |  |  |  |  |
| drybean-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 39 | 7 | 38 | 6 | 0.131 | 0.222 | 1.69 | -13.6 | 40 | 0 | 50 |  | 1 |  |  |  |  |  |
| drybean-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 39 | 31 | 38 | 30 | 0.131 | 0.24 | 1.88 | -3.44 | 40 | 0 | 50 |  | 1 |  |  |  |  |  |
| drybean-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 39 | 38 | 38 | 37 | 0.131 | 0.296 | 2.18 | -0.887 | 40 | 0 | 50 |  | 1 |  |  |  |  |  |
| drybean-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 39 | 39 | 38 | 38 | 0.131 | 0.456 | 3.5 | -0.188 | 38 | 2 | 50 |  | 1 |  |  |  |  |  |
| drybean-cubic | approx star | relu-astar@s1 | 40 | 39 | 7 | 38 | 6 | 0.131 | 0.0411 | 0.321 | -13.2 | 40 | 0 | 50 | 42 | 1 |  |  |  |  |  |
| drybean-cubic | approx star | relu-astar@s2 | 40 | 39 | 31 | 38 | 30 | 0.131 | 0.0375 | 0.273 | -3.38 | 40 | 0 | 50 | 36 | 1 |  |  |  |  |  |
| drybean-cubic | approx star | relu-astar@s4 | 40 | 39 | 38 | 38 | 37 | 0.131 | 0.0446 | 0.331 | -0.887 | 40 | 0 | 50 | 38 | 1 |  |  |  |  |  |
| drybean-cubic | approx star | relu-astar@s8 | 40 | 39 | 39 | 38 | 38 | 0.131 | 0.0728 | 0.547 | -0.188 | 38 | 2 | 50 | 54 | 1 |  |  |  |  |  |
| drybean-pwl | exact star | relu-star | 40 | 40 | 40 | 38 | 38 | 0.362 | 0.0995 | 0.303 | -4.22e-14 | 0 | 0 | 418 | 110 | 12 | 12 |  |  |  |  |
| drybean-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 38 | 38 | 0.118 | 0.105 | 0.797 | 1.55e-14 | 1 | 0 |  |  |  |  | 27 | 6 | 264 | 4 |
| drybean-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 38 | 38 | 0.362 | 0.18 | 0.581 |  |  |  | 418 |  | 12 |  |  |  |  |  |
| drybean-pwl | IBP | relu-ibp | 40 | 29 | 2 | 27 | 0 | 0.00868 | 9.41e-05 | 0.0108 | -1.95e+03 | 40 | 0 |  |  |  |  |  |  |  |  |
| drybean-pwl | CROWN | relu-crown | 40 | 33 | 31 | 31 | 29 | 0.00971 | 0.000394 | 0.0391 | 0.0639 | 15 | 25 |  |  |  |  |  |  |  |  |
| drybean-pwl | CROWN-best vs alpha-CROWN | lirpa-alpha | 40 | 37 | 39 | 35 | 37 | 0.0163 | 0.213 | 13.5 | 0.166 | 3 | 37 |  |  |  |  |  |  |  |  |
| drybean-pwl | approx star | relu-astar | 40 | 37 | 39 | 35 | 37 | 0.06 | 0.0145 | 0.236 | 0.206 | 3 | 37 | 50 | 14 | 1 |  |  |  |  |  |
| e1-annulus-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 26 | 30 | 16 | 0.768 | 2.99 | 4.14 | -20.7 | 40 | 0 | 548 | 3428 | 27 | 608 |  |  |  |  |
| e1-annulus-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 31 | 30 | 27 | 0.768 | 9.16 | 12 | -0.978 | 28 | 4 | 548 | 10523 | 27 | 386 |  |  |  |  |
| e1-annulus-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 25 | 30 | 15 | 0.768 | 0.0218 | 0.0909 |  |  |  | 548 |  | 27 |  |  |  |  |  |
| e1-annulus-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 39 | 30 | 29 | 0.768 | 0.135 | 0.281 |  |  |  | 548 |  | 27 |  |  |  |  |  |
| e1-annulus-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 40 | 26 | 30 | 16 | 0.119 | 0.0127 | 0.0958 | -19.1 | 40 | 0 |  |  |  |  | 8 | 1 | 32 | 16 |
| e1-annulus-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 40 | 39 | 30 | 29 | 0.119 | 0.0534 | 0.49 | -0.583 | 24 | 16 |  |  |  |  | 8 | 1 | 32 | 40 |
| e1-annulus-cubic | IBP | relu-ibp@s1 | 40 | 36 | 10 | 26 | 0 | 0.0133 | 0.000386 | 0.028 | -484 | 40 | 0 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | IBP | relu-ibp@s2 | 40 | 36 | 10 | 26 | 0 | 0.0133 | 0.000418 | 0.0322 | -526 | 40 | 0 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | IBP | relu-ibp@s4 | 40 | 36 | 10 | 26 | 0 | 0.0133 | 0.000769 | 0.0558 | -539 | 40 | 0 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | IBP | relu-ibp@s8 | 40 | 36 | 10 | 26 | 0 | 0.0133 | 0.00241 | 0.168 | -546 | 40 | 0 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN | relu-crown@s1 | 40 | 38 | 19 | 28 | 9 | 0.0142 | 0.000525 | 0.0377 | -44.8 | 40 | 0 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN | relu-crown@s2 | 40 | 38 | 29 | 28 | 19 | 0.0142 | 0.000586 | 0.0418 | -11.7 | 39 | 1 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN | relu-crown@s4 | 40 | 38 | 34 | 28 | 24 | 0.0142 | 0.00108 | 0.0765 | -3.71 | 38 | 2 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN | relu-crown@s8 | 40 | 38 | 35 | 28 | 25 | 0.0142 | 0.00343 | 0.256 | -3.12 | 37 | 3 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 40 | 38 | 21 | 28 | 11 | 0.019 | 0.209 | 10.7 | -29.7 | 38 | 2 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s2 | 40 | 38 | 32 | 28 | 22 | 0.019 | 0.21 | 10.7 | -6.5 | 37 | 3 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 40 | 38 | 36 | 28 | 26 | 0.019 | 0.217 | 10.7 | -0.657 | 29 | 11 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s8 | 40 | 38 | 37 | 28 | 27 | 0.019 | 0.236 | 12.1 | 0.198 | 18 | 22 |  |  |  |  |  |  |  |  |
| e1-annulus-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 39 | 21 | 29 | 11 | 0.0328 | 0.209 | 6.54 | -37.2 | 40 | 0 | 17 |  | 1 |  |  |  |  |  |
| e1-annulus-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 39 | 32 | 29 | 22 | 0.0328 | 0.21 | 6.58 | -10.4 | 40 | 0 | 17 |  | 1 |  |  |  |  |  |
| e1-annulus-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 39 | 36 | 29 | 26 | 0.0328 | 0.217 | 6.54 | -2.78 | 40 | 0 | 17 |  | 1 |  |  |  |  |  |
| e1-annulus-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 39 | 37 | 29 | 27 | 0.0328 | 0.236 | 7.18 | -0.733 | 34 | 6 | 17 |  | 1 |  |  |  |  |  |
| e1-annulus-cubic | approx star | relu-astar@s1 | 40 | 39 | 21 | 29 | 11 | 0.0328 | 0.03 | 0.837 | -37.1 | 40 | 0 | 17 | 33 | 1 |  |  |  |  |  |
| e1-annulus-cubic | approx star | relu-astar@s2 | 40 | 39 | 32 | 29 | 22 | 0.0328 | 0.0389 | 1.18 | -10.3 | 40 | 0 | 17 | 45 | 1 |  |  |  |  |  |
| e1-annulus-cubic | approx star | relu-astar@s4 | 40 | 39 | 36 | 29 | 26 | 0.0328 | 0.0704 | 2.15 | -2.73 | 39 | 1 | 17 | 81 | 1 |  |  |  |  |  |
| e1-annulus-cubic | approx star | relu-astar@s8 | 40 | 39 | 37 | 29 | 27 | 0.0328 | 0.137 | 4.39 | -0.723 | 34 | 6 | 17 | 156 | 1 |  |  |  |  |  |
| e1-annulus-pwl | exact star | relu-star | 40 | 40 | 40 | 30 | 30 | 0.238 | 0.0786 | 0.285 | -1.15e-14 | 0 | 0 | 324 | 98 | 17 | 17 |  |  |  |  |
| e1-annulus-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 30 | 30 | 0.018 | 0.00654 | 0.438 | 1.35e-13 | 3 | 18 |  |  |  |  | 6 | 1 | 64 | 8 |
| e1-annulus-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 30 | 30 | 0.238 | 0.128 | 0.791 |  |  |  | 324 |  | 17 |  |  |  |  |  |
| e1-annulus-pwl | IBP | relu-ibp | 40 | 27 | 10 | 17 | 0 | 0.00671 | 4.48e-05 | 0.00651 | -660 | 40 | 0 |  |  |  |  |  |  |  |  |
| e1-annulus-pwl | CROWN | relu-crown | 40 | 30 | 30 | 20 | 20 | 0.00723 | 0.00019 | 0.0258 | -0.149 | 21 | 16 |  |  |  |  |  |  |  |  |
| e1-annulus-pwl | CROWN-best vs alpha-CROWN | lirpa-alpha | 40 | 30 | 33 | 20 | 23 | 0.00962 | 0.181 | 19.3 | 0.879 | 4 | 33 |  |  |  |  |  |  |  |  |
| e1-annulus-pwl | approx star | relu-astar | 40 | 31 | 34 | 21 | 24 | 0.0216 | 0.012 | 0.518 | 0.26 | 7 | 30 | 17 | 18 | 1 |  |  |  |  |  |
| fashion-fckan-cubic | IBP | relu-ibp@s1 | 16 | 14 | 7 | 7 | 0 | 5.01 | 0.0414 | 0.00813 | -32 | 16 | 0 |  |  |  |  |  |  |  |  |
| fashion-fckan-cubic | IBP | relu-ibp@s4 | 16 | 14 | 9 | 7 | 2 | 5.01 | 0.137 | 0.0269 | -29.5 | 16 | 0 |  |  |  |  |  |  |  |  |
| fashion-fckan-cubic | CROWN | relu-crown@s1 | 16 | 16 | 7 | 9 | 0 | 5.14 | 0.0455 | 0.00917 | -16.6 | 16 | 0 |  |  |  |  |  |  |  |  |
| fashion-fckan-cubic | CROWN | relu-crown@s4 | 16 | 16 | 13 | 9 | 6 | 5.14 | 0.165 | 0.0321 | -1.04 | 16 | 0 |  |  |  |  |  |  |  |  |
| fashion-fckan-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 16 | 16 | 7 | 9 | 0 | 9.51 | 3.13 | 0.32 | -16.6 | 16 | 0 |  |  |  |  |  |  |  |  |
| fashion-fckan-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 16 | 16 | 13 | 9 | 6 | 9.51 | 11.4 | 1.15 | -0.938 | 16 | 0 |  |  |  |  |  |  |  |  |
| fashion-fckan-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 16 | 16 | 7 | 9 | 0 | 7.46 | 3.13 | 0.404 | -16.6 | 16 | 0 |  |  |  |  |  |  |  |  |
| fashion-fckan-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 16 | 16 | 13 | 9 | 6 | 7.46 | 11.4 | 1.59 | -1.01 | 16 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 0 | 35 | 0 | 0.566 | 60 | 106 |  |  |  | 213 | 59696 | 6 |  |  |  |  |  |
| magic-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 0 | 35 | 0 | 0.566 | 60 | 98.7 | -1.64 | 3 | 0 | 213 | 53968 | 6 | 12480 |  |  |  |  |
| magic-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 11 | 35 | 6 | 0.566 | 0.0202 | 0.044 |  |  |  | 213 |  | 6 |  |  |  |  |  |
| magic-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 34 | 35 | 29 | 0.566 | 0.209 | 0.138 |  |  |  | 213 |  | 6 |  |  |  |  |  |
| magic-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 38 | 11 | 33 | 6 | 6.36 | 0.047 | 0.00701 | -13.2 | 40 | 0 |  |  |  |  | 1000 | 1 | 80 | 27 |
| magic-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 38 | 34 | 33 | 29 | 6.36 | 0.193 | 0.031 | -0.807 | 39 | 1 |  |  |  |  | 1000 | 1 | 80 | 26 |
| magic-cubic | IBP | relu-ibp@s1 | 40 | 35 | 5 | 30 | 0 | 0.0522 | 0.000818 | 0.0164 | -215 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | IBP | relu-ibp@s2 | 40 | 35 | 5 | 30 | 0 | 0.0522 | 0.00176 | 0.0332 | -168 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | IBP | relu-ibp@s4 | 40 | 35 | 5 | 30 | 0 | 0.0522 | 0.00584 | 0.112 | -152 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | IBP | relu-ibp@s8 | 40 | 35 | 5 | 30 | 0 | 0.0522 | 0.0243 | 0.473 | -146 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN | relu-crown@s1 | 40 | 40 | 9 | 35 | 4 | 0.0525 | 0.00105 | 0.0201 | -21.8 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN | relu-crown@s2 | 40 | 40 | 15 | 35 | 10 | 0.0525 | 0.00219 | 0.0433 | -6.9 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN | relu-crown@s4 | 40 | 40 | 33 | 35 | 28 | 0.0525 | 0.00821 | 0.156 | -1.81 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN | relu-crown@s8 | 40 | 40 | 38 | 35 | 33 | 0.0525 | 0.0418 | 0.748 | -0.462 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 10 | 35 | 5 | 0.06 | 0.219 | 3.57 | -17.5 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 16 | 35 | 11 | 0.06 | 0.225 | 3.79 | -5.79 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 34 | 35 | 29 | 0.06 | 0.265 | 4.47 | -1.62 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 38 | 35 | 33 | 0.06 | 0.391 | 6.46 | -0.371 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 10 | 35 | 5 | 0.116 | 0.219 | 1.89 | -17.6 | 40 | 0 | 41 |  | 1 |  |  |  |  |  |
| magic-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 16 | 35 | 11 | 0.116 | 0.225 | 1.95 | -5.81 | 40 | 0 | 41 |  | 1 |  |  |  |  |  |
| magic-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 34 | 35 | 29 | 0.116 | 0.265 | 2.38 | -1.64 | 40 | 0 | 41 |  | 1 |  |  |  |  |  |
| magic-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 38 | 35 | 33 | 0.116 | 0.391 | 3.43 | -0.399 | 40 | 0 | 41 |  | 1 |  |  |  |  |  |
| magic-cubic | approx star | relu-astar@s1 | 40 | 40 | 10 | 35 | 5 | 0.116 | 0.0485 | 0.428 | -17.4 | 40 | 0 | 41 | 55 | 1 |  |  |  |  |  |
| magic-cubic | approx star | relu-astar@s2 | 40 | 40 | 16 | 35 | 11 | 0.116 | 0.0414 | 0.354 | -5.8 | 40 | 0 | 41 | 49 | 1 |  |  |  |  |  |
| magic-cubic | approx star | relu-astar@s4 | 40 | 40 | 34 | 35 | 29 | 0.116 | 0.0537 | 0.447 | -1.64 | 40 | 0 | 41 | 53 | 1 |  |  |  |  |  |
| magic-cubic | approx star | relu-astar@s8 | 40 | 40 | 38 | 35 | 33 | 0.116 | 0.088 | 0.769 | -0.399 | 40 | 0 | 41 | 73 | 1 |  |  |  |  |  |
| magic-pwl | exact star | relu-star | 40 | 40 | 40 | 34 | 34 | 1.28 | 0.173 | 0.138 | -1.51e-14 | 0 | 0 | 1438 | 173 | 46 | 46 |  |  |  |  |
| magic-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 34 | 34 | 0.0272 | 0.0171 | 0.749 | 2.69e-14 | 1 | 1 |  |  |  |  | 5 | 1 | 240 | 7 |
| magic-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 34 | 34 | 1.28 | 0.138 | 0.106 |  |  |  | 1438 |  | 46 |  |  |  |  |  |
| magic-pwl | IBP | relu-ibp | 40 | 32 | 6 | 26 | 0 | 0.00916 | 8.75e-05 | 0.0109 | -595 | 40 | 0 |  |  |  |  |  |  |  |  |
| magic-pwl | CROWN | relu-crown | 40 | 37 | 36 | 31 | 30 | 0.00918 | 0.00039 | 0.0464 | 0.16 | 8 | 32 |  |  |  |  |  |  |  |  |
| magic-pwl | CROWN-best vs alpha-CROWN | lirpa-alpha | 40 | 37 | 40 | 31 | 34 | 0.0128 | 0.187 | 14.1 | 0.28 | 0 | 40 |  |  |  |  |  |  |  |  |
| magic-pwl | approx star | relu-astar | 40 | 38 | 40 | 32 | 34 | 0.0473 | 0.0133 | 0.248 | 0.225 | 0 | 40 | 41 | 15 | 1 |  |  |  |  |  |
| mnist-d1-cubic | IBP | relu-ibp@s1 | 16 | 13 | 4 | 9 | 0 | 4.97 | 0.0322 | 0.00609 | -20.2 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-cubic | IBP | relu-ibp@s4 | 16 | 13 | 6 | 9 | 2 | 4.97 | 0.0942 | 0.019 | -12.5 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-cubic | CROWN | relu-crown@s1 | 16 | 15 | 5 | 11 | 1 | 5.23 | 0.0371 | 0.00686 | -11.7 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-cubic | CROWN | relu-crown@s4 | 16 | 15 | 14 | 11 | 10 | 5.23 | 0.114 | 0.0215 | -0.734 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 16 | 15 | 5 | 11 | 1 | 9.6 | 2.05 | 0.198 | -11.7 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 16 | 15 | 14 | 11 | 10 | 9.6 | 7.62 | 0.777 | -0.734 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 16 | 15 | 5 | 11 | 1 | 7.64 | 2.05 | 0.26 | -11.8 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 16 | 15 | 14 | 11 | 10 | 7.64 | 7.62 | 1.02 | -0.744 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-pwl | exact star | relu-star | 16 | 2 | 11 | 1 | 4 | 60 | 6.3 | 0.105 | -8.88e-15 | 0 | 0 | 2557 | 218 | 1 | 2 |  |  |  |  |
| mnist-d1-pwl | exact: KAN star vs abcrown | abcrown | 16 | 2 | 16 | 1 | 4 | 60 | 4.35 | 0.073 |  |  |  | 2557 |  | 1 |  |  |  |  |  |
| mnist-d1-pwl | IBP | relu-ibp | 16 | 15 | 12 | 3 | 0 | 0.0435 | 0.058 | 1.27 | -27.7 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-d1-pwl | CROWN | relu-crown | 16 | 16 | 16 | 4 | 4 | 0.0395 | 0.0764 | 1.73 | 0.00223 | 4 | 10 |  |  |  |  |  |  |  |  |
| mnist-d1-pwl | CROWN-best vs alpha-CROWN | lirpa-alpha | 16 | 16 | 16 | 4 | 4 | 0.0786 | 5.06 | 47.1 | 0.013 | 0 | 14 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | IBP | relu-ibp@s1 | 16 | 11 | 0 | 11 | 0 | 11.4 | 0.0783 | 0.00685 | -34.2 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | IBP | relu-ibp@s4 | 16 | 11 | 0 | 11 | 0 | 11.4 | 0.231 | 0.0218 | -14 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | CROWN | relu-crown@s1 | 16 | 16 | 0 | 16 | 0 | 11.2 | 0.0895 | 0.00785 | -23.4 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | CROWN | relu-crown@s4 | 16 | 16 | 10 | 16 | 10 | 11.2 | 0.277 | 0.0272 | -2.54 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 16 | 16 | 0 | 16 | 0 | 11.3 | 3.93 | 0.346 | -23.2 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 16 | 16 | 11 | 16 | 11 | 11.3 | 10.9 | 0.974 | -2.57 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 16 | 16 | 0 | 16 | 0 | 21.3 | 3.93 | 0.185 | -23.2 | 16 | 0 |  |  |  |  |  |  |  |  |
| mnist-depth2-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 16 | 16 | 11 | 16 | 11 | 21.3 | 10.9 | 0.501 | -2.55 | 16 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | hybrid star vs exact star | relu-star@s1 | 40 | 40 | 35 | 40 | 35 | 0.658 | 1.83 | 3.2 | -5.66 | 39 | 0 | 262 | 1618 | 4 | 432 |  |  |  |  |
| wdbc-cubic | hybrid star vs exact star | relu-star@s4 | 40 | 40 | 34 | 40 | 34 | 0.658 | 5 | 4.71 | -0.423 | 34 | 0 | 262 | 3973 | 4 | 584 |  |  |  |  |
| wdbc-cubic | hybrid star vs abcrown | abcrown@s1 | 40 | 40 | 36 | 40 | 36 | 0.658 | 0.152 | 0.23 |  |  |  | 262 |  | 4 |  |  |  |  |  |
| wdbc-cubic | hybrid star vs abcrown | abcrown@s4 | 40 | 40 | 40 | 40 | 40 | 0.658 | 0.354 | 0.505 |  |  |  | 262 |  | 4 |  |  |  |  |  |
| wdbc-cubic | PWA-MILP vs big-M MILP | relu-milp@s1 | 40 | 40 | 36 | 40 | 36 | 9.17 | 0.0326 | 0.00357 | -5.81 | 40 | 0 |  |  |  |  | 918 | 1 | 144 | 10 |
| wdbc-cubic | PWA-MILP vs big-M MILP | relu-milp@s4 | 40 | 40 | 40 | 40 | 40 | 9.17 | 0.294 | 0.0322 | -0.414 | 40 | 0 |  |  |  |  | 918 | 1 | 144 | 12 |
| wdbc-cubic | IBP | relu-ibp@s1 | 40 | 40 | 4 | 40 | 4 | 0.0833 | 0.00103 | 0.0129 | -43.3 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | IBP | relu-ibp@s2 | 40 | 40 | 14 | 40 | 14 | 0.0833 | 0.00248 | 0.0286 | -26.8 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | IBP | relu-ibp@s4 | 40 | 40 | 19 | 40 | 19 | 0.0833 | 0.00712 | 0.0863 | -20.6 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | IBP | relu-ibp@s8 | 40 | 40 | 23 | 40 | 23 | 0.0833 | 0.0254 | 0.306 | -18.9 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN | relu-crown@s1 | 40 | 40 | 36 | 40 | 36 | 0.083 | 0.00122 | 0.0144 | -6.84 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN | relu-crown@s2 | 40 | 40 | 40 | 40 | 40 | 0.083 | 0.00279 | 0.034 | -2.04 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN | relu-crown@s4 | 40 | 40 | 40 | 40 | 40 | 0.083 | 0.00919 | 0.108 | -0.48 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN | relu-crown@s8 | 40 | 40 | 40 | 40 | 40 | 0.083 | 0.0322 | 0.395 | -0.134 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 36 | 40 | 36 | 0.0875 | 0.208 | 2.34 | -6.05 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 40 | 40 | 40 | 0.0875 | 0.231 | 2.57 | -1.8 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 40 | 40 | 40 | 0.0875 | 0.299 | 3.39 | -0.447 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-cubic | CROWN-best vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 40 | 40 | 40 | 0.0875 | 0.556 | 6.43 | -0.105 | 39 | 1 |  |  |  |  |  |  |  |  |
| wdbc-cubic | approx star vs alpha-CROWN | lirpa-alpha@s1 | 40 | 40 | 36 | 40 | 36 | 0.189 | 0.208 | 1.1 | -6.05 | 40 | 0 | 73 |  | 1 |  |  |  |  |  |
| wdbc-cubic | approx star vs alpha-CROWN | lirpa-alpha@s2 | 40 | 40 | 40 | 40 | 40 | 0.189 | 0.231 | 1.22 | -1.8 | 40 | 0 | 73 |  | 1 |  |  |  |  |  |
| wdbc-cubic | approx star vs alpha-CROWN | lirpa-alpha@s4 | 40 | 40 | 40 | 40 | 40 | 0.189 | 0.299 | 1.62 | -0.451 | 40 | 0 | 73 |  | 1 |  |  |  |  |  |
| wdbc-cubic | approx star vs alpha-CROWN | lirpa-alpha@s8 | 40 | 40 | 40 | 40 | 40 | 0.189 | 0.556 | 2.98 | -0.112 | 40 | 0 | 73 |  | 1 |  |  |  |  |  |
| wdbc-cubic | approx star | relu-astar@s1 | 40 | 40 | 36 | 40 | 36 | 0.189 | 0.0224 | 0.116 | -6.04 | 40 | 0 | 73 | 21 | 1 |  |  |  |  |  |
| wdbc-cubic | approx star | relu-astar@s2 | 40 | 40 | 40 | 40 | 40 | 0.189 | 0.0222 | 0.122 | -1.8 | 40 | 0 | 73 | 19 | 1 |  |  |  |  |  |
| wdbc-cubic | approx star | relu-astar@s4 | 40 | 40 | 40 | 40 | 40 | 0.189 | 0.0312 | 0.167 | -0.45 | 40 | 0 | 73 | 24 | 1 |  |  |  |  |  |
| wdbc-cubic | approx star | relu-astar@s8 | 40 | 40 | 40 | 40 | 40 | 0.189 | 0.062 | 0.337 | -0.112 | 40 | 0 | 73 | 41 | 1 |  |  |  |  |  |
| wdbc-pwl | exact star | relu-star | 40 | 40 | 40 | 38 | 38 | 0.245 | 0.0167 | 0.0772 | -1.55e-15 | 0 | 0 | 262 | 19 | 6 | 6 |  |  |  |  |
| wdbc-pwl | exact MILP | relu-milp | 40 | 40 | 40 | 38 | 38 | 0.0116 | 0.0211 | 2.02 | 1.38e-14 | 3 | 3 |  |  |  |  | 1 | 1 | 432 | 3 |
| wdbc-pwl | exact: KAN star vs abcrown | abcrown | 40 | 40 | 40 | 38 | 38 | 0.245 | 0.153 | 0.653 |  |  |  | 262 |  | 6 |  |  |  |  |  |
| wdbc-pwl | IBP | relu-ibp | 40 | 40 | 2 | 38 | 0 | 0.00432 | 0.000199 | 0.0397 | -144 | 40 | 0 |  |  |  |  |  |  |  |  |
| wdbc-pwl | CROWN | relu-crown | 40 | 40 | 40 | 38 | 38 | 0.00572 | 0.000421 | 0.0785 | 0.0238 | 9 | 30 |  |  |  |  |  |  |  |  |
| wdbc-pwl | CROWN-best vs alpha-CROWN | lirpa-alpha | 40 | 40 | 40 | 38 | 38 | 0.00626 | 0.187 | 24.1 | 0.0238 | 1 | 38 |  |  |  |  |  |  |  |  |
| wdbc-pwl | approx star | relu-astar | 40 | 40 | 40 | 38 | 38 | 0.0912 | 0.00691 | 0.0836 | 0.0264 | 0 | 39 | 73 | 7 | 1 |  |  |  |  |  |


## Per-edge tightness: one univariate function vs its hinge terms

Ratios are hinge-wise / native (> 1: native tighter).  `IBP/rng`: hinge-wise IBP width over the exact 1-D range (pwl; cubic: the native certified range).  `DZ/chord`, `tri-max/chord`: DeepZ parallel gap and max vertical width of the CROWN triangle over the native chord-slope parallel gap; `tri-area/strip`: areas; `#tri<nat`: edges where the hinge-wise triangle is tighter (max width); `#area<`: where its area is smaller; `subadd`: gap_phi(sum a_g s_g) / sum |a_g| gap_g (<= 1, (iii)); `tri/conv`: triangle area over the convex-hull area (>= 1, (ii)); `err/chord` (cubic): certified conversion error over the native gap.

| instance | s | layer | stratum | edges | IBP/rng | IBP/rng max | DZ/chord | tri-max/chord | #tri<nat | tri-area/strip | #area< | tri-max/opt | subadd | tri/conv | err/chord |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier-pwl |  | 1 | all | 400 | 65.8 | 2.05e+03 | 1 | 1.67 | 0 | 0.833 | 95 | 1.67 | 1 | 1.67 |  |
| cs1-barrier-pwl |  | 1 | unstable=0 | 295 | 74.2 | 2.05e+03 |  |  |  |  |  |  |  |  |  |
| cs1-barrier-pwl |  | 1 | unstable=1 | 105 | 28.4 | 490 | 1 | 1.67 | 0 | 0.833 | 95 | 1.67 | 1 | 1.67 |  |
| cs1-barrier-pwl |  | 2 | all | 200 | 23.9 | 259 | 1 | 1.42 | 5 | 0.808 | 118 | 1.44 | 0.996 | 1.5 |  |
| cs1-barrier-pwl |  | 2 | unstable=0 | 39 | 27.8 | 81.9 |  |  |  |  |  |  |  |  |  |
| cs1-barrier-pwl |  | 2 | unstable=1 | 79 | 12.7 | 259 | 1 | 1.36 | 0 | 0.68 | 79 | 1.36 | 1 | 1.36 |  |
| cs1-barrier-pwl |  | 2 | unstable=2 | 42 | 12.9 | 55.4 | 1.16 | 1.21 | 5 | 0.827 | 31 | 1.26 | 0.863 | 1.52 |  |
| cs1-barrier-pwl |  | 2 | unstable>=3 | 40 | 29.3 | 42 | 2.59 | 2.49 | 0 | 1.94 | 8 | 2.75 | 0.386 | 3.72 |  |
| cs1-barrier-pwl |  | 2 | opposite-sign | 74 | 24.2 | 55.4 | 1.49 | 1.63 | 5 | 1.06 | 31 | 1.76 | 0.669 | 2.1 |  |
| cs1-barrier-pwl |  | 2 | unstable>=2 same-sign | 8 | 12.7 | 42.5 | 1.15 | 1.17 | 0 | 0.763 | 8 | 1.17 | 0.872 | 1.31 |  |
| cs3-lv-pwl |  | 1 | all | 420 | 29.2 | 4.47e+05 | 1 | 1.15 | 0 | 0.574 | 90 | 1.15 | 1 | 1.15 |  |
| cs3-lv-pwl |  | 1 | unstable=0 | 330 | 30.9 | 4.47e+05 |  |  |  |  |  |  |  |  |  |
| cs3-lv-pwl |  | 1 | unstable=1 | 90 | 27.7 | 1.91e+05 | 1 | 1.15 | 0 | 0.574 | 90 | 1.15 | 1 | 1.15 |  |
| cs3-lv-pwl |  | 2 | all | 420 | 27.9 | 7.41e+03 | 1.21 | 1.58 | 3 | 0.926 | 182 | 1.65 | 0.828 | 1.78 |  |
| cs3-lv-pwl |  | 2 | unstable=0 | 112 | 17.4 | 137 |  |  |  |  |  |  |  |  |  |
| cs3-lv-pwl |  | 2 | unstable=1 | 120 | 20.6 | 586 | 1 | 1.31 | 0 | 0.656 | 120 | 1.31 | 1 | 1.31 |  |
| cs3-lv-pwl |  | 2 | unstable=2 | 90 | 54.6 | 5.75e+03 | 1.3 | 1.44 | 3 | 0.946 | 51 | 1.63 | 0.768 | 1.88 |  |
| cs3-lv-pwl |  | 2 | unstable>=3 | 98 | 46.8 | 7.41e+03 | 2.08 | 2.33 | 0 | 1.62 | 11 | 2.62 | 0.482 | 3.14 |  |
| cs3-lv-pwl |  | 2 | opposite-sign | 159 | 45.3 | 7.41e+03 | 1.72 | 1.87 | 3 | 1.26 | 33 | 1.96 | 0.58 | 2.47 |  |
| cs3-lv-pwl |  | 2 | unstable>=2 same-sign | 29 | 112 | 2.87e+03 | 1.16 | 1.3 | 0 | 0.84 | 29 | 1.3 | 0.864 | 1.45 |  |
| cs5b-tab4-pwl |  | 1 | all | 960 | 7.97 | 2.86e+03 | 1 | 1.42 | 0 | 0.711 | 36 | 1.42 | 1 | 1.42 |  |
| cs5b-tab4-pwl |  | 1 | unstable=0 | 924 | 7.97 | 2.86e+03 |  |  |  |  |  |  |  |  |  |
| cs5b-tab4-pwl |  | 1 | unstable=1 | 36 | 8.71 | 58.6 | 1 | 1.42 | 0 | 0.711 | 36 | 1.42 | 1 | 1.42 |  |
| cs5b-tab4-pwl |  | 2 | all | 720 | 13.9 | 1.39e+03 | 1 | 1.38 | 0 | 0.689 | 240 | 1.38 | 1 | 1.38 |  |
| cs5b-tab4-pwl |  | 2 | unstable=0 | 480 | 13.7 | 1.39e+03 |  |  |  |  |  |  |  |  |  |
| cs5b-tab4-pwl |  | 2 | unstable=1 | 240 | 15.4 | 199 | 1 | 1.38 | 0 | 0.689 | 240 | 1.38 | 1 | 1.38 |  |
| cs2-toy-pwl |  | 1 | all | 360 | 26.2 | 519 | 1 | 1.67 | 18 | 0.833 | 360 | 1.67 | 1 | 1.67 |  |
| cs2-toy-pwl |  | 1 | unstable=1 | 180 | 26.2 | 519 | 1 | 1.67 | 0 | 0.833 | 180 | 1.67 | 1 | 1.67 |  |
| cs2-toy-pwl |  | 1 | unstable=2 | 180 | 29.6 | 145 | 1.32 | 1.21 | 18 | 0.833 | 180 | 1.33 | 0.757 | 1.67 |  |
| cs2-toy-pwl |  | 1 | opposite-sign | 102 | 23.4 | 145 | 1.33 | 1.29 | 18 | 0.833 | 102 | 1.33 | 0.75 | 1.67 |  |
| cs2-toy-pwl |  | 1 | unstable>=2 same-sign | 78 | 44.8 | 136 | 1.31 | 1.12 | 0 | 0.833 | 78 | 1.12 | 0.765 | 1.25 |  |
| cs2-toy-pwl |  | 2 | all | 180 | 40.2 | 181 | 3.01 | 2.85 | 1 | 2.2 | 53 | 2.97 | 0.333 | 3.49 |  |
| cs2-toy-pwl |  | 2 | unstable=1 | 6 | 58.8 | 105 | 1 | 1.47 | 0 | 0.737 | 6 | 1.47 | 1 | 1.47 |  |
| cs2-toy-pwl |  | 2 | unstable=2 | 17 | 48.9 | 112 | 1.31 | 1.32 | 1 | 0.95 | 13 | 1.33 | 0.766 | 1.71 |  |
| cs2-toy-pwl |  | 2 | unstable>=3 | 157 | 40 | 181 | 3.56 | 3.46 | 0 | 2.56 | 34 | 3.62 | 0.281 | 4.37 |  |
| cs2-toy-pwl |  | 2 | opposite-sign | 133 | 45.7 | 181 | 4.19 | 3.99 | 1 | 3.1 | 6 | 4.27 | 0.239 | 4.95 |  |
| cs2-toy-pwl |  | 2 | unstable>=2 same-sign | 41 | 18.9 | 81.7 | 1.31 | 1.18 | 0 | 0.957 | 41 | 1.18 | 0.766 | 1.48 |  |
| cs1-ctrl-pwl |  | 1 | all | 400 | 27.9 | 354 | 1 | 1.25 | 0 | 0.625 | 400 | 1.25 | 1 | 1.25 |  |
| cs1-ctrl-pwl |  | 1 | unstable=1 | 400 | 27.9 | 354 | 1 | 1.25 | 0 | 0.625 | 400 | 1.25 | 1 | 1.25 |  |
| cs1-ctrl-pwl |  | 2 | all | 200 | 10.8 | 137 | 2.1 | 2.29 | 2 | 1.53 | 49 | 2.41 | 0.477 | 2.94 |  |
| cs1-ctrl-pwl |  | 2 | unstable=0 | 2 | 10.8 | 10.9 |  |  |  |  |  |  |  |  |  |
| cs1-ctrl-pwl |  | 2 | unstable=1 | 12 | 10.8 | 46.4 | 1 | 1.48 | 0 | 0.739 | 12 | 1.48 | 1 | 1.48 |  |
| cs1-ctrl-pwl |  | 2 | unstable=2 | 40 | 10.8 | 59 | 1.21 | 1.32 | 2 | 0.9 | 27 | 1.51 | 0.826 | 1.66 |  |
| cs1-ctrl-pwl |  | 2 | unstable>=3 | 146 | 36.1 | 137 | 3.13 | 3.55 | 0 | 2.31 | 10 | 3.87 | 0.32 | 4.33 |  |
| cs1-ctrl-pwl |  | 2 | opposite-sign | 170 | 10.8 | 137 | 2.73 | 2.79 | 2 | 1.95 | 21 | 3.22 | 0.366 | 3.49 |  |
| cs1-ctrl-pwl |  | 2 | unstable>=2 same-sign | 16 | 9.65 | 11.1 | 1.11 | 1.29 | 0 | 0.803 | 16 | 1.29 | 0.897 | 1.42 |  |
| e1-annulus-pwl |  | 1 | all | 480 | 4.55 | 144 | 1 | 1.31 | 0 | 0.657 | 174 | 1.31 | 1 | 1.31 |  |
| e1-annulus-pwl |  | 1 | unstable=0 | 306 | 4.31 | 144 |  |  |  |  |  |  |  |  |  |
| e1-annulus-pwl |  | 1 | unstable=1 | 174 | 4.63 | 42.4 | 1 | 1.31 | 0 | 0.657 | 174 | 1.31 | 1 | 1.31 |  |
| e1-annulus-pwl |  | 2 | all | 480 | 4.79 | 84.7 | 1 | 1.46 | 11 | 0.827 | 303 | 1.5 | 1 | 1.57 |  |
| e1-annulus-pwl |  | 2 | unstable=0 | 122 | 3.65 | 84.7 |  |  |  |  |  |  |  |  |  |
| e1-annulus-pwl |  | 2 | unstable=1 | 204 | 4.63 | 45.3 | 1 | 1.44 | 0 | 0.718 | 204 | 1.44 | 1 | 1.44 |  |
| e1-annulus-pwl |  | 2 | unstable=2 | 112 | 4.98 | 38.7 | 1.22 | 1.4 | 11 | 0.909 | 90 | 1.54 | 0.817 | 1.78 |  |
| e1-annulus-pwl |  | 2 | unstable>=3 | 42 | 8.22 | 22.7 | 1.69 | 2.09 | 0 | 1.29 | 9 | 2.18 | 0.59 | 2.41 |  |
| e1-annulus-pwl |  | 2 | opposite-sign | 122 | 6.18 | 30.4 | 1.34 | 1.55 | 11 | 0.974 | 67 | 1.74 | 0.747 | 1.95 |  |
| e1-annulus-pwl |  | 2 | unstable>=2 same-sign | 32 | 4.07 | 38.7 | 1.14 | 1.3 | 0 | 0.874 | 32 | 1.3 | 0.875 | 1.44 |  |
| cs4-feynman-pwl |  | 1 | all | 400 | 30.7 | 6.79e+03 | 1 | 1.25 | 0 | 0.625 | 400 | 1.25 | 1 | 1.25 |  |
| cs4-feynman-pwl |  | 1 | unstable=1 | 400 | 30.7 | 6.79e+03 | 1 | 1.25 | 0 | 0.625 | 400 | 1.25 | 1 | 1.25 |  |
| cs4-feynman-pwl |  | 2 | all | 200 | 26.6 | 2.95e+03 | 2.26 | 2.21 | 1 | 1.6 | 74 | 2.4 | 0.442 | 2.99 |  |
| cs4-feynman-pwl |  | 2 | unstable=0 | 3 | 20.4 | 20.4 |  |  |  |  |  |  |  |  |  |
| cs4-feynman-pwl |  | 2 | unstable=1 | 23 | 21.9 | 2.95e+03 | 1 | 1.54 | 0 | 0.768 | 23 | 1.54 | 1 | 1.54 |  |
| cs4-feynman-pwl |  | 2 | unstable=2 | 47 | 13.4 | 1.11e+03 | 1.29 | 1.32 | 1 | 0.928 | 36 | 1.33 | 0.776 | 1.43 |  |
| cs4-feynman-pwl |  | 2 | unstable>=3 | 127 | 38.1 | 1.08e+03 | 3.96 | 4.02 | 0 | 2.94 | 15 | 4.35 | 0.253 | 5.15 |  |
| cs4-feynman-pwl |  | 2 | opposite-sign | 133 | 36.1 | 1.08e+03 | 3.84 | 3.91 | 1 | 2.88 | 10 | 4.27 | 0.26 | 4.89 |  |
| cs4-feynman-pwl |  | 2 | unstable>=2 same-sign | 41 | 14.9 | 1.11e+03 | 1.22 | 1.3 | 0 | 0.917 | 41 | 1.3 | 0.817 | 1.41 |  |
| cs5-moons-pwl |  | 1 | all | 640 | 9.6 | 4.25e+03 | 1 | 1.3 | 0 | 0.652 | 192 | 1.3 | 1 | 1.3 |  |
| cs5-moons-pwl |  | 1 | unstable=0 | 448 | 9.6 | 4.25e+03 |  |  |  |  |  |  |  |  |  |
| cs5-moons-pwl |  | 1 | unstable=1 | 192 | 8.89 | 744 | 1 | 1.3 | 0 | 0.652 | 192 | 1.3 | 1 | 1.3 |  |
| cs5-moons-pwl |  | 2 | all | 640 | 20.2 | 5.41e+03 | 1 | 1.41 | 16 | 0.769 | 355 | 1.46 | 1 | 1.49 |  |
| cs5-moons-pwl |  | 2 | unstable=0 | 238 | 18.7 | 5.41e+03 |  |  |  |  |  |  |  |  |  |
| cs5-moons-pwl |  | 2 | unstable=1 | 264 | 18.8 | 221 | 1 | 1.45 | 0 | 0.724 | 264 | 1.45 | 1 | 1.45 |  |
| cs5-moons-pwl |  | 2 | unstable=2 | 104 | 21.8 | 185 | 1.17 | 1.25 | 16 | 0.804 | 83 | 1.39 | 0.858 | 1.5 |  |
| cs5-moons-pwl |  | 2 | unstable>=3 | 34 | 32.7 | 72.8 | 1.47 | 1.92 | 0 | 1.12 | 8 | 2.04 | 0.678 | 2.13 |  |
| cs5-moons-pwl |  | 2 | opposite-sign | 112 | 24.9 | 185 | 1.3 | 1.4 | 16 | 0.963 | 65 | 1.61 | 0.77 | 1.83 |  |
| cs5-moons-pwl |  | 2 | unstable>=2 same-sign | 26 | 22.6 | 78.8 | 1.14 | 1.21 | 0 | 0.789 | 26 | 1.21 | 0.875 | 1.32 |  |
| cs2-toy-cubic | 1 | 1 | all | 360 | 3.46 | 27.5 | 3.97 | 4.04 | 0 | 3.69 | 0 |  |  |  | 3.59 |
| cs2-toy-cubic | 1 | 1 | unstable=0 | 120 | 3.8 | 27.5 | 3.22 | 3.22 | 0 | 3.22 | 0 |  |  |  | 3.22 |
| cs2-toy-cubic | 1 | 1 | unstable=1 | 240 | 3.45 | 20.4 | 4.73 | 4.8 | 0 | 4.39 | 0 |  |  |  | 3.98 |
| cs2-toy-cubic | 1 | 2 | all | 180 | 1.42 | 44.8 | 2.79 | 3.23 | 0 | 2.55 | 0 |  |  |  | 1.96 |
| cs2-toy-cubic | 1 | 2 | unstable=0 | 35 | 1.44 | 28.2 | 3 | 3 | 0 | 3 | 0 |  |  |  | 3 |
| cs2-toy-cubic | 1 | 2 | unstable=1 | 111 | 1.49 | 44.8 | 3.95 | 4.8 | 0 | 3.7 | 0 |  |  |  | 2.35 |
| cs2-toy-cubic | 1 | 2 | unstable=2 | 33 | 1.38 | 36 | 2.03 | 2.29 | 0 | 1.58 | 0 |  |  |  | 0.646 |
| cs2-toy-cubic | 1 | 2 | unstable>=3 | 1 | 1.42 | 1.42 | 2.06 | 2.22 | 0 | 1.73 | 0 |  |  |  | 0.614 |
| cs2-toy-cubic | 1 | 2 | opposite-sign | 6 | 12.8 | 13.1 | 2.62 | 2.65 | 0 | 2.15 | 0 |  |  |  | 1.22 |
| cs2-toy-cubic | 1 | 2 | unstable>=2 same-sign | 28 | 1.36 | 36 | 1.97 | 2.17 | 0 | 1.55 | 0 |  |  |  | 0.587 |
| cs2-toy-cubic | 2 | 1 | all | 360 | 3.47 | 24.9 | 1.43 | 1.47 | 0 | 1.25 | 0 |  |  |  | 1.04 |
| cs2-toy-cubic | 2 | 1 | unstable=1 | 300 | 3.46 | 24.9 | 1.42 | 1.46 | 0 | 1.22 | 0 |  |  |  | 0.979 |
| cs2-toy-cubic | 2 | 1 | unstable=2 | 60 | 3.77 | 18.8 | 1.94 | 1.96 | 0 | 1.77 | 0 |  |  |  | 1.59 |
| cs2-toy-cubic | 2 | 1 | opposite-sign | 18 | 5.51 | 7.61 | 8.15 | 8.17 | 0 | 8 | 0 |  |  |  | 7.84 |
| cs2-toy-cubic | 2 | 1 | unstable>=2 same-sign | 42 | 3.46 | 18.8 | 1.67 | 1.68 | 0 | 1.5 | 0 |  |  |  | 1.32 |
| cs2-toy-cubic | 2 | 2 | all | 180 | 1.64 | 43.2 | 1.65 | 2.06 | 0 | 1.46 | 0 |  |  |  | 0.557 |
| cs2-toy-cubic | 2 | 2 | unstable=0 | 6 | 1.21 | 27.7 | 2.05 | 2.05 | 0 | 2.05 | 0 |  |  |  | 2.05 |
| cs2-toy-cubic | 2 | 2 | unstable=1 | 65 | 2.49 | 43.2 | 2.16 | 2.78 | 0 | 1.86 | 0 |  |  |  | 1.05 |
| cs2-toy-cubic | 2 | 2 | unstable=2 | 59 | 1.36 | 27.4 | 1.81 | 1.83 | 0 | 1.44 | 0 |  |  |  | 0.704 |
| cs2-toy-cubic | 2 | 2 | unstable>=3 | 50 | 1.28 | 37 | 1.49 | 1.53 | 0 | 1.15 | 0 |  |  |  | 0.167 |
| cs2-toy-cubic | 2 | 2 | opposite-sign | 30 | 1.15 | 13.7 | 2.77 | 2.91 | 0 | 2.16 | 0 |  |  |  | 1.03 |
| cs2-toy-cubic | 2 | 2 | unstable>=2 same-sign | 79 | 1.36 | 37 | 1.51 | 1.55 | 0 | 1.17 | 0 |  |  |  | 0.213 |
| cs2-toy-cubic | 4 | 1 | all | 360 | 3.43 | 25 | 1.46 | 2.06 | 0 | 1.27 | 0 |  |  |  | 0.292 |
| cs2-toy-cubic | 4 | 1 | unstable=2 | 300 | 3.42 | 25 | 1.46 | 1.95 | 0 | 1.27 | 0 |  |  |  | 0.287 |
| cs2-toy-cubic | 4 | 1 | unstable>=3 | 60 | 3.74 | 18.5 | 1.47 | 2.13 | 0 | 1.34 | 0 |  |  |  | 0.353 |
| cs2-toy-cubic | 4 | 1 | opposite-sign | 66 | 2.57 | 8.58 | 2.01 | 2.54 | 0 | 1.82 | 0 |  |  |  | 0.792 |
| cs2-toy-cubic | 4 | 1 | unstable>=2 same-sign | 294 | 3.43 | 25 | 1.45 | 1.95 | 0 | 1.27 | 0 |  |  |  | 0.284 |
| cs2-toy-cubic | 4 | 2 | all | 180 | 1.79 | 52.4 | 1.43 | 1.55 | 0 | 1.13 | 5 |  |  |  | 0.16 |
| cs2-toy-cubic | 4 | 2 | unstable=1 | 10 | 2.49 | 31.5 | 1.82 | 2.89 | 0 | 1.71 | 0 |  |  |  | 0.678 |
| cs2-toy-cubic | 4 | 2 | unstable=2 | 33 | 3.44 | 52.4 | 1.76 | 1.62 | 0 | 1.3 | 0 |  |  |  | 0.355 |
| cs2-toy-cubic | 4 | 2 | unstable>=3 | 137 | 1.59 | 51.9 | 1.4 | 1.49 | 0 | 1.07 | 5 |  |  |  | 0.102 |
| cs2-toy-cubic | 4 | 2 | opposite-sign | 41 | 1.37 | 15.9 | 2 | 1.88 | 0 | 1.52 | 0 |  |  |  | 0.308 |
| cs2-toy-cubic | 4 | 2 | unstable>=2 same-sign | 129 | 1.92 | 52.4 | 1.39 | 1.43 | 0 | 1.07 | 5 |  |  |  | 0.112 |
| cs2-toy-cubic | 8 | 1 | all | 360 | 3.43 | 24.8 | 1.38 | 1.29 | 0 | 1.06 | 18 |  |  |  | 0.0814 |
| cs2-toy-cubic | 8 | 1 | unstable>=3 | 360 | 3.43 | 24.8 | 1.38 | 1.29 | 0 | 1.06 | 18 |  |  |  | 0.0814 |
| cs2-toy-cubic | 8 | 1 | opposite-sign | 78 | 2.83 | 8.73 | 1.75 | 1.8 | 0 | 1.27 | 0 |  |  |  | 0.267 |
| cs2-toy-cubic | 8 | 1 | unstable>=2 same-sign | 282 | 3.44 | 24.8 | 1.37 | 1.24 | 0 | 1.06 | 18 |  |  |  | 0.0764 |
| cs2-toy-cubic | 8 | 2 | all | 180 | 1.79 | 52.2 | 1.36 | 1.33 | 0 | 1.02 | 43 |  |  |  | 0.0415 |
| cs2-toy-cubic | 8 | 2 | unstable=2 | 6 | 2.38 | 8.51 | 1.44 | 1.67 | 0 | 1.18 | 0 |  |  |  | 0.248 |
| cs2-toy-cubic | 8 | 2 | unstable>=3 | 174 | 1.73 | 52.2 | 1.36 | 1.33 | 0 | 1.02 | 43 |  |  |  | 0.0393 |
| cs2-toy-cubic | 8 | 2 | opposite-sign | 49 | 1.38 | 16.1 | 1.59 | 1.54 | 0 | 1.2 | 7 |  |  |  | 0.0803 |
| cs2-toy-cubic | 8 | 2 | unstable>=2 same-sign | 131 | 2 | 52.2 | 1.35 | 1.26 | 0 | 1.01 | 36 |  |  |  | 0.0309 |
| magic-pwl |  | 1 | all | 4000 | 12 | 7.93e+03 | 1 | 1.42 | 0 | 0.711 | 170 | 1.42 | 1 | 1.42 |  |
| magic-pwl |  | 1 | unstable=0 | 3830 | 12 | 7.93e+03 |  |  |  |  |  |  |  |  |  |
| magic-pwl |  | 1 | unstable=1 | 170 | 13.2 | 258 | 1 | 1.42 | 0 | 0.711 | 170 | 1.42 | 1 | 1.42 |  |
| magic-pwl |  | 2 | all | 800 | 8.08 | 5.4e+03 | 1 | 1.37 | 8 | 0.695 | 498 | 1.38 | 1 | 1.38 |  |
| magic-pwl |  | 2 | unstable=0 | 302 | 6.37 | 5.4e+03 |  |  |  |  |  |  |  |  |  |
| magic-pwl |  | 2 | unstable=1 | 462 | 8.4 | 419 | 1 | 1.39 | 0 | 0.693 | 462 | 1.39 | 1 | 1.39 |  |
| magic-pwl |  | 2 | unstable=2 | 36 | 8.55 | 63.8 | 1.08 | 1.17 | 8 | 0.7 | 36 | 1.21 | 0.927 | 1.31 |  |
| magic-pwl |  | 2 | opposite-sign | 27 | 6.09 | 32.3 | 1.06 | 1.17 | 8 | 0.656 | 27 | 1.21 | 0.942 | 1.31 |  |
| magic-pwl |  | 2 | unstable>=2 same-sign | 9 | 14.1 | 63.8 | 1.21 | 1.2 | 0 | 0.744 | 9 | 1.2 | 0.827 | 1.25 |  |
| cs4-feynman-cubic | 1 | 1 | all | 400 | 2.51 | 31 | 7.42 | 8.21 | 0 | 6.92 | 0 |  |  |  | 6.75 |
| cs4-feynman-cubic | 1 | 1 | unstable=0 | 150 | 2.82 | 24.5 | 6.84 | 6.84 | 0 | 6.84 | 0 |  |  |  | 6.84 |
| cs4-feynman-cubic | 1 | 1 | unstable=1 | 250 | 2.46 | 31 | 8.07 | 9.03 | 0 | 7.53 | 0 |  |  |  | 6.59 |
| cs4-feynman-cubic | 1 | 2 | all | 200 | 2.4 | 71.9 | 3.98 | 4.51 | 0 | 3.76 | 1 |  |  |  | 3.05 |
| cs4-feynman-cubic | 1 | 2 | unstable=0 | 70 | 2.51 | 71.9 | 3.54 | 3.54 | 0 | 3.54 | 0 |  |  |  | 3.54 |
| cs4-feynman-cubic | 1 | 2 | unstable=1 | 124 | 2.34 | 32.1 | 4.58 | 5.45 | 0 | 4.15 | 1 |  |  |  | 2.89 |
| cs4-feynman-cubic | 1 | 2 | unstable=2 | 6 | 5.06 | 12.3 | 2.8 | 2.73 | 0 | 2.32 | 0 |  |  |  | 1.26 |
| cs4-feynman-cubic | 1 | 2 | opposite-sign | 2 | 5.06 | 5.54 | 2.98 | 2.93 | 0 | 2.32 | 0 |  |  |  | 1.26 |
| cs4-feynman-cubic | 1 | 2 | unstable>=2 same-sign | 4 | 6.6 | 12.3 | 2.22 | 2.1 | 0 | 1.9 | 0 |  |  |  | 1.49 |
| cs4-feynman-cubic | 2 | 1 | all | 400 | 2.55 | 31 | 3.09 | 3.7 | 0 | 2.68 | 0 |  |  |  | 1.87 |
| cs4-feynman-cubic | 2 | 1 | unstable=0 | 90 | 4.06 | 13.3 | 2.13 | 2.13 | 0 | 2.13 | 0 |  |  |  | 2.13 |
| cs4-feynman-cubic | 2 | 1 | unstable=1 | 310 | 2.27 | 31 | 3.23 | 3.82 | 0 | 2.72 | 0 |  |  |  | 1.8 |
| cs4-feynman-cubic | 2 | 2 | all | 200 | 2.48 | 110 | 2.26 | 2.74 | 0 | 1.95 | 0 |  |  |  | 1 |
| cs4-feynman-cubic | 2 | 2 | unstable=0 | 17 | 3.32 | 110 | 2.98 | 2.98 | 0 | 2.98 | 0 |  |  |  | 2.98 |
| cs4-feynman-cubic | 2 | 2 | unstable=1 | 102 | 2.51 | 41.4 | 2.4 | 3.38 | 0 | 2.32 | 0 |  |  |  | 1.2 |
| cs4-feynman-cubic | 2 | 2 | unstable=2 | 69 | 2.38 | 32.7 | 1.79 | 2.02 | 0 | 1.4 | 0 |  |  |  | 0.605 |
| cs4-feynman-cubic | 2 | 2 | unstable>=3 | 12 | 4.89 | 11.8 | 1.58 | 1.84 | 0 | 1.34 | 0 |  |  |  | 0.334 |
| cs4-feynman-cubic | 2 | 2 | opposite-sign | 25 | 2.46 | 32.7 | 3.43 | 3.26 | 0 | 2.72 | 0 |  |  |  | 1.56 |
| cs4-feynman-cubic | 2 | 2 | unstable>=2 same-sign | 56 | 2.39 | 28.6 | 1.64 | 1.88 | 0 | 1.29 | 0 |  |  |  | 0.43 |
| cs4-feynman-cubic | 4 | 1 | all | 400 | 2.55 | 35.5 | 1.74 | 2.17 | 0 | 1.44 | 5 |  |  |  | 0.479 |
| cs4-feynman-cubic | 4 | 1 | unstable=1 | 150 | 2.94 | 26.6 | 1.84 | 2.64 | 0 | 1.62 | 0 |  |  |  | 0.59 |
| cs4-feynman-cubic | 4 | 1 | unstable=2 | 250 | 2.23 | 35.5 | 1.72 | 1.78 | 0 | 1.27 | 5 |  |  |  | 0.427 |
| cs4-feynman-cubic | 4 | 1 | opposite-sign | 27 | 2.89 | 9.57 | 3.62 | 3.23 | 0 | 2.93 | 0 |  |  |  | 1.84 |
| cs4-feynman-cubic | 4 | 1 | unstable>=2 same-sign | 223 | 2.19 | 35.5 | 1.68 | 1.69 | 0 | 1.23 | 5 |  |  |  | 0.422 |
| cs4-feynman-cubic | 4 | 2 | all | 200 | 2.58 | 113 | 1.56 | 1.73 | 0 | 1.21 | 1 |  |  |  | 0.288 |
| cs4-feynman-cubic | 4 | 2 | unstable=0 | 2 | 57 | 113 | 2.39 | 2.39 | 0 | 2.39 | 0 |  |  |  | 2.39 |
| cs4-feynman-cubic | 4 | 2 | unstable=1 | 24 | 3.41 | 54.5 | 2.2 | 2.75 | 0 | 1.83 | 0 |  |  |  | 1.03 |
| cs4-feynman-cubic | 4 | 2 | unstable=2 | 56 | 2.61 | 26.4 | 1.59 | 1.75 | 0 | 1.22 | 0 |  |  |  | 0.322 |
| cs4-feynman-cubic | 4 | 2 | unstable>=3 | 118 | 2.57 | 45.6 | 1.46 | 1.6 | 0 | 1.17 | 1 |  |  |  | 0.186 |
| cs4-feynman-cubic | 4 | 2 | opposite-sign | 50 | 2.57 | 45.6 | 2.09 | 2.19 | 0 | 1.57 | 0 |  |  |  | 0.507 |
| cs4-feynman-cubic | 4 | 2 | unstable>=2 same-sign | 124 | 2.58 | 31.4 | 1.43 | 1.54 | 0 | 1.14 | 1 |  |  |  | 0.205 |
| cs4-feynman-cubic | 8 | 1 | all | 400 | 2.54 | 36.3 | 1.4 | 1.51 | 0 | 1.09 | 10 |  |  |  | 0.127 |
| cs4-feynman-cubic | 8 | 1 | unstable>=3 | 400 | 2.54 | 36.3 | 1.4 | 1.51 | 0 | 1.09 | 10 |  |  |  | 0.127 |
| cs4-feynman-cubic | 8 | 1 | opposite-sign | 79 | 2.95 | 27.1 | 1.92 | 2 | 0 | 1.55 | 0 |  |  |  | 0.461 |
| cs4-feynman-cubic | 8 | 1 | unstable>=2 same-sign | 321 | 2.37 | 36.3 | 1.39 | 1.35 | 0 | 1.08 | 10 |  |  |  | 0.118 |
| cs4-feynman-cubic | 8 | 2 | all | 200 | 2.63 | 127 | 1.37 | 1.37 | 0 | 1.04 | 22 |  |  |  | 0.079 |
| cs4-feynman-cubic | 8 | 2 | unstable=1 | 3 | 1.3 | 127 | 1.7 | 1.81 | 0 | 1.35 | 0 |  |  |  | 0.89 |
| cs4-feynman-cubic | 8 | 2 | unstable=2 | 17 | 3.29 | 62 | 1.55 | 1.85 | 0 | 1.22 | 0 |  |  |  | 0.353 |
| cs4-feynman-cubic | 8 | 2 | unstable>=3 | 180 | 2.63 | 46.5 | 1.36 | 1.35 | 0 | 1.03 | 22 |  |  |  | 0.0716 |
| cs4-feynman-cubic | 8 | 2 | opposite-sign | 65 | 2.58 | 46.5 | 1.59 | 1.64 | 0 | 1.21 | 5 |  |  |  | 0.116 |
| cs4-feynman-cubic | 8 | 2 | unstable>=2 same-sign | 132 | 2.75 | 62 | 1.35 | 1.25 | 0 | 1.02 | 17 |  |  |  | 0.0606 |
| cs1-barrier-cubic | 1 | 1 | all | 400 | 2.66 | 58.5 | 22.7 | 23.6 | 0 | 21.9 | 0 |  |  |  | 21.3 |
| cs1-barrier-cubic | 1 | 1 | unstable=0 | 155 | 2.81 | 58.5 | 23.6 | 23.6 | 0 | 23.6 | 0 |  |  |  | 23.6 |
| cs1-barrier-cubic | 1 | 1 | unstable=1 | 245 | 2.66 | 44.2 | 21.3 | 23.6 | 0 | 20.4 | 0 |  |  |  | 18.7 |
| cs1-barrier-cubic | 1 | 2 | all | 200 | 1.66 | 38 | 11.1 | 11.5 | 0 | 10.8 | 0 |  |  |  | 10.1 |
| cs1-barrier-cubic | 1 | 2 | unstable=0 | 135 | 1.68 | 38 | 10.8 | 10.8 | 0 | 10.8 | 0 |  |  |  | 10.8 |
| cs1-barrier-cubic | 1 | 2 | unstable=1 | 64 | 1.61 | 13.2 | 11.8 | 13.3 | 0 | 11.1 | 0 |  |  |  | 9.76 |
| cs1-barrier-cubic | 1 | 2 | unstable=2 | 1 | 4.94 | 4.94 | 3.22 | 2.78 | 0 | 2.63 | 0 |  |  |  | 1.86 |
| cs1-barrier-cubic | 1 | 2 | unstable>=2 same-sign | 1 | 4.94 | 4.94 | 3.22 | 2.78 | 0 | 2.63 | 0 |  |  |  | 1.86 |
| cs1-barrier-cubic | 2 | 1 | all | 400 | 2.37 | 76.9 | 8.02 | 9.19 | 0 | 7.51 | 0 |  |  |  | 6.31 |
| cs1-barrier-cubic | 2 | 1 | unstable=0 | 120 | 2.89 | 76.9 | 6.44 | 6.44 | 0 | 6.44 | 0 |  |  |  | 6.44 |
| cs1-barrier-cubic | 2 | 1 | unstable=1 | 280 | 1.94 | 46.6 | 8.47 | 9.9 | 0 | 7.96 | 0 |  |  |  | 6.01 |
| cs1-barrier-cubic | 2 | 2 | all | 200 | 1.42 | 40.4 | 4.43 | 4.99 | 0 | 3.96 | 0 |  |  |  | 3.14 |
| cs1-barrier-cubic | 2 | 2 | unstable=0 | 77 | 1.48 | 7.5 | 6.89 | 6.89 | 0 | 6.89 | 0 |  |  |  | 6.89 |
| cs1-barrier-cubic | 2 | 2 | unstable=1 | 117 | 1.34 | 40.4 | 4.09 | 4.71 | 0 | 3.7 | 0 |  |  |  | 2.4 |
| cs1-barrier-cubic | 2 | 2 | unstable=2 | 5 | 3.06 | 3.96 | 1.79 | 2.18 | 0 | 1.38 | 0 |  |  |  | 0.639 |
| cs1-barrier-cubic | 2 | 2 | unstable>=3 | 1 | 4.83 | 4.83 | 1.73 | 2.17 | 0 | 1.39 | 0 |  |  |  | 0.353 |
| cs1-barrier-cubic | 2 | 2 | unstable>=2 same-sign | 6 | 3.35 | 4.83 | 1.76 | 2.18 | 0 | 1.38 | 0 |  |  |  | 0.572 |
| cs1-barrier-cubic | 4 | 1 | all | 400 | 1.93 | 69.4 | 3.34 | 4.19 | 0 | 3.01 | 0 |  |  |  | 1.81 |
| cs1-barrier-cubic | 4 | 1 | unstable=0 | 45 | 2.8 | 69.4 | 1.7 | 1.7 | 0 | 1.7 | 0 |  |  |  | 1.7 |
| cs1-barrier-cubic | 4 | 1 | unstable=1 | 345 | 1.85 | 60.6 | 3.36 | 4.26 | 0 | 3.06 | 0 |  |  |  | 1.82 |
| cs1-barrier-cubic | 4 | 1 | unstable>=3 | 10 | 3.4 | 48.3 | 1.66 | 2.43 | 0 | 1.44 | 0 |  |  |  | 0.369 |
| cs1-barrier-cubic | 4 | 1 | opposite-sign | 4 | 6.41 | 48.3 | 3.27 | 3.04 | 0 | 2.62 | 0 |  |  |  | 1.47 |
| cs1-barrier-cubic | 4 | 1 | unstable>=2 same-sign | 6 | 3.03 | 16.7 | 1.58 | 2.17 | 0 | 1.36 | 0 |  |  |  | 0.268 |
| cs1-barrier-cubic | 4 | 2 | all | 200 | 1.39 | 41.4 | 2.06 | 2.57 | 0 | 1.79 | 0 |  |  |  | 0.99 |
| cs1-barrier-cubic | 4 | 2 | unstable=0 | 28 | 1.4 | 7.49 | 4.15 | 4.15 | 0 | 4.15 | 0 |  |  |  | 4.15 |
| cs1-barrier-cubic | 4 | 2 | unstable=1 | 101 | 1.6 | 25.7 | 2.54 | 3.23 | 0 | 2.17 | 0 |  |  |  | 1.3 |
| cs1-barrier-cubic | 4 | 2 | unstable=2 | 58 | 1.19 | 41.4 | 1.8 | 1.91 | 0 | 1.38 | 0 |  |  |  | 0.514 |
| cs1-barrier-cubic | 4 | 2 | unstable>=3 | 13 | 2.35 | 5.01 | 1.51 | 1.56 | 0 | 1.17 | 0 |  |  |  | 0.165 |
| cs1-barrier-cubic | 4 | 2 | opposite-sign | 14 | 1.03 | 2.86 | 2.78 | 2.8 | 0 | 2.29 | 0 |  |  |  | 1.18 |
| cs1-barrier-cubic | 4 | 2 | unstable>=2 same-sign | 57 | 1.22 | 41.4 | 1.72 | 1.75 | 0 | 1.3 | 0 |  |  |  | 0.426 |
| cs1-barrier-cubic | 8 | 1 | all | 400 | 1.91 | 68.1 | 1.54 | 2.05 | 0 | 1.33 | 15 |  |  |  | 0.506 |
| cs1-barrier-cubic | 8 | 1 | unstable=1 | 290 | 1.81 | 68.1 | 1.53 | 2.12 | 0 | 1.32 | 9 |  |  |  | 0.506 |
| cs1-barrier-cubic | 8 | 1 | unstable=2 | 100 | 2 | 60.9 | 1.93 | 1.78 | 0 | 1.41 | 6 |  |  |  | 0.506 |
| cs1-barrier-cubic | 8 | 1 | unstable>=3 | 10 | 3.39 | 47.6 | 1.41 | 1.68 | 0 | 1.1 | 0 |  |  |  | 0.0817 |
| cs1-barrier-cubic | 8 | 1 | opposite-sign | 9 | 1.42 | 47.6 | 3.38 | 2.98 | 0 | 2.78 | 0 |  |  |  | 1.89 |
| cs1-barrier-cubic | 8 | 1 | unstable>=2 same-sign | 101 | 2.05 | 60.9 | 1.91 | 1.75 | 0 | 1.38 | 6 |  |  |  | 0.49 |
| cs1-barrier-cubic | 8 | 2 | all | 200 | 1.37 | 41.8 | 1.53 | 1.68 | 0 | 1.24 | 2 |  |  |  | 0.264 |
| cs1-barrier-cubic | 8 | 2 | unstable=0 | 7 | 1.41 | 2.5 | 1.71 | 1.71 | 0 | 1.71 | 0 |  |  |  | 1.71 |
| cs1-barrier-cubic | 8 | 2 | unstable=1 | 46 | 1.41 | 7.61 | 2.29 | 3.12 | 0 | 1.95 | 0 |  |  |  | 0.929 |
| cs1-barrier-cubic | 8 | 2 | unstable=2 | 60 | 1.8 | 25.9 | 1.54 | 1.64 | 0 | 1.24 | 1 |  |  |  | 0.288 |
| cs1-barrier-cubic | 8 | 2 | unstable>=3 | 87 | 1.24 | 41.8 | 1.43 | 1.41 | 0 | 1.09 | 1 |  |  |  | 0.131 |
| cs1-barrier-cubic | 8 | 2 | opposite-sign | 23 | 1.03 | 2.86 | 1.84 | 1.88 | 0 | 1.42 | 0 |  |  |  | 0.336 |
| cs1-barrier-cubic | 8 | 2 | unstable>=2 same-sign | 124 | 1.52 | 41.8 | 1.44 | 1.44 | 0 | 1.12 | 2 |  |  |  | 0.16 |
| cs1-ctrl-cubic | 1 | 1 | all | 400 | 4.55 | 137 | 6.38 | 6.82 | 0 | 6.38 | 0 |  |  |  | 6.35 |
| cs1-ctrl-cubic | 1 | 1 | unstable=0 | 150 | 4.42 | 137 | 6.38 | 6.38 | 0 | 6.38 | 0 |  |  |  | 6.38 |
| cs1-ctrl-cubic | 1 | 1 | unstable=1 | 250 | 4.59 | 23.6 | 6.89 | 7.56 | 0 | 6.21 | 0 |  |  |  | 4.66 |
| cs1-ctrl-cubic | 1 | 2 | all | 200 | 1.33 | 14.2 | 6.18 | 6.62 | 0 | 5.94 | 0 |  |  |  | 5.58 |
| cs1-ctrl-cubic | 1 | 2 | unstable=0 | 106 | 1.3 | 6.98 | 7.44 | 7.44 | 0 | 7.44 | 0 |  |  |  | 7.44 |
| cs1-ctrl-cubic | 1 | 2 | unstable=1 | 94 | 1.35 | 14.2 | 5.41 | 6.13 | 0 | 5.01 | 0 |  |  |  | 4.31 |
| cs1-ctrl-cubic | 2 | 1 | all | 400 | 4.7 | 143 | 3.16 | 3.73 | 0 | 2.76 | 0 |  |  |  | 1.95 |
| cs1-ctrl-cubic | 2 | 1 | unstable=0 | 90 | 4.47 | 143 | 4.16 | 4.16 | 0 | 4.16 | 0 |  |  |  | 4.16 |
| cs1-ctrl-cubic | 2 | 1 | unstable=1 | 310 | 4.79 | 38.4 | 3.1 | 3.71 | 0 | 2.59 | 0 |  |  |  | 1.59 |
| cs1-ctrl-cubic | 2 | 2 | all | 200 | 1.15 | 14.2 | 2.72 | 3.18 | 0 | 2.49 | 0 |  |  |  | 1.68 |
| cs1-ctrl-cubic | 2 | 2 | unstable=0 | 44 | 1.11 | 6.73 | 2.9 | 2.9 | 0 | 2.9 | 0 |  |  |  | 2.9 |
| cs1-ctrl-cubic | 2 | 2 | unstable=1 | 123 | 1.21 | 14.2 | 3.33 | 4.02 | 0 | 2.88 | 0 |  |  |  | 1.73 |
| cs1-ctrl-cubic | 2 | 2 | unstable=2 | 32 | 1.06 | 6.14 | 1.8 | 2.05 | 0 | 1.43 | 0 |  |  |  | 0.616 |
| cs1-ctrl-cubic | 2 | 2 | unstable>=3 | 1 | 2.43 | 2.43 | 2.54 | 3.31 | 0 | 2.48 | 0 |  |  |  | 1.61 |
| cs1-ctrl-cubic | 2 | 2 | opposite-sign | 7 | 1.05 | 1.08 | 2.98 | 3.04 | 0 | 2.46 | 0 |  |  |  | 1.45 |
| cs1-ctrl-cubic | 2 | 2 | unstable>=2 same-sign | 26 | 1.19 | 6.14 | 1.76 | 1.97 | 0 | 1.31 | 0 |  |  |  | 0.543 |
| cs1-ctrl-cubic | 4 | 1 | all | 400 | 5 | 150 | 1.74 | 2.37 | 0 | 1.55 | 0 |  |  |  | 0.5 |
| cs1-ctrl-cubic | 4 | 1 | unstable=1 | 150 | 4.45 | 150 | 2.05 | 2.75 | 0 | 1.89 | 0 |  |  |  | 0.799 |
| cs1-ctrl-cubic | 4 | 1 | unstable=2 | 250 | 5.22 | 23.6 | 1.71 | 1.8 | 0 | 1.26 | 0 |  |  |  | 0.416 |
| cs1-ctrl-cubic | 4 | 1 | opposite-sign | 48 | 8.46 | 22.4 | 3.65 | 3.65 | 0 | 3.01 | 0 |  |  |  | 1.81 |
| cs1-ctrl-cubic | 4 | 1 | unstable>=2 same-sign | 202 | 4.95 | 23.6 | 1.69 | 1.73 | 0 | 1.24 | 0 |  |  |  | 0.415 |
| cs1-ctrl-cubic | 4 | 2 | all | 200 | 1.15 | 14.4 | 1.74 | 2.03 | 0 | 1.45 | 1 |  |  |  | 0.527 |
| cs1-ctrl-cubic | 4 | 2 | unstable=0 | 11 | 1.25 | 6.25 | 2.03 | 2.03 | 0 | 2.03 | 0 |  |  |  | 2.03 |
| cs1-ctrl-cubic | 4 | 2 | unstable=1 | 64 | 1.06 | 11.1 | 2.35 | 3.3 | 0 | 2.16 | 0 |  |  |  | 1.28 |
| cs1-ctrl-cubic | 4 | 2 | unstable=2 | 73 | 1.31 | 14.4 | 1.79 | 1.89 | 0 | 1.34 | 0 |  |  |  | 0.44 |
| cs1-ctrl-cubic | 4 | 2 | unstable>=3 | 52 | 1.1 | 6.14 | 1.46 | 1.68 | 0 | 1.17 | 1 |  |  |  | 0.182 |
| cs1-ctrl-cubic | 4 | 2 | opposite-sign | 20 | 1.08 | 8.4 | 2.14 | 2.38 | 0 | 1.73 | 1 |  |  |  | 0.679 |
| cs1-ctrl-cubic | 4 | 2 | unstable>=2 same-sign | 105 | 1.28 | 14.4 | 1.57 | 1.71 | 0 | 1.24 | 0 |  |  |  | 0.303 |
| cs1-ctrl-cubic | 8 | 1 | all | 400 | 4.98 | 153 | 1.41 | 1.52 | 0 | 1.12 | 0 |  |  |  | 0.141 |
| cs1-ctrl-cubic | 8 | 1 | unstable>=3 | 400 | 4.98 | 153 | 1.41 | 1.52 | 0 | 1.12 | 0 |  |  |  | 0.141 |
| cs1-ctrl-cubic | 8 | 1 | opposite-sign | 102 | 5.49 | 153 | 1.92 | 1.9 | 0 | 1.51 | 0 |  |  |  | 0.55 |
| cs1-ctrl-cubic | 8 | 1 | unstable>=2 same-sign | 298 | 4.95 | 37.9 | 1.39 | 1.4 | 0 | 1.1 | 0 |  |  |  | 0.122 |
| cs1-ctrl-cubic | 8 | 2 | all | 200 | 1.16 | 14.3 | 1.43 | 1.51 | 0 | 1.11 | 12 |  |  |  | 0.146 |
| cs1-ctrl-cubic | 8 | 2 | unstable=1 | 18 | 1.26 | 6.38 | 2.13 | 2.84 | 0 | 1.79 | 0 |  |  |  | 0.768 |
| cs1-ctrl-cubic | 8 | 2 | unstable=2 | 36 | 1.01 | 6.58 | 1.66 | 1.69 | 0 | 1.28 | 0 |  |  |  | 0.413 |
| cs1-ctrl-cubic | 8 | 2 | unstable>=3 | 146 | 1.21 | 14.3 | 1.4 | 1.41 | 0 | 1.06 | 12 |  |  |  | 0.113 |
| cs1-ctrl-cubic | 8 | 2 | opposite-sign | 47 | 1.12 | 11.3 | 1.64 | 1.74 | 0 | 1.22 | 4 |  |  |  | 0.21 |
| cs1-ctrl-cubic | 8 | 2 | unstable>=2 same-sign | 135 | 1.2 | 14.3 | 1.4 | 1.36 | 0 | 1.06 | 8 |  |  |  | 0.12 |
| drybean-pwl |  | 1 | all | 3840 | 12.6 | 3.12e+03 | 1 | 1.27 | 0 | 0.635 | 156 | 1.27 | 1 | 1.27 |  |
| drybean-pwl |  | 1 | unstable=0 | 3684 | 12.8 | 3.12e+03 |  |  |  |  |  |  |  |  |  |
| drybean-pwl |  | 1 | unstable=1 | 156 | 10.4 | 165 | 1 | 1.27 | 0 | 0.635 | 156 | 1.27 | 1 | 1.27 |  |
| drybean-pwl |  | 2 | all | 1680 | 12.6 | 1.9e+03 | 1 | 1.34 | 34 | 0.716 | 990 | 1.36 | 1 | 1.42 |  |
| drybean-pwl |  | 2 | unstable=0 | 651 | 16.9 | 1.9e+03 |  |  |  |  |  |  |  |  |  |
| drybean-pwl |  | 2 | unstable=1 | 875 | 12.1 | 1.03e+03 | 1 | 1.34 | 0 | 0.672 | 875 | 1.34 | 1 | 1.34 |  |
| drybean-pwl |  | 2 | unstable=2 | 126 | 9.77 | 173 | 1.21 | 1.25 | 33 | 0.775 | 111 | 1.36 | 0.824 | 1.48 |  |
| drybean-pwl |  | 2 | unstable>=3 | 28 | 10.2 | 80.5 | 1.62 | 1.84 | 1 | 1.22 | 4 | 2.09 | 0.619 | 2.38 |  |
| drybean-pwl |  | 2 | opposite-sign | 121 | 9.14 | 163 | 1.24 | 1.33 | 34 | 0.851 | 82 | 1.4 | 0.807 | 1.58 |  |
| drybean-pwl |  | 2 | unstable>=2 same-sign | 33 | 19.7 | 173 | 1.12 | 1.29 | 0 | 0.859 | 33 | 1.29 | 0.894 | 1.33 |  |
| cs3-lv-cubic | 1 | 1 | all | 420 | 3.3 | 103 | 41.9 | 43 | 0 | 40.4 | 0 |  |  |  | 37.9 |
| cs3-lv-cubic | 1 | 1 | unstable=0 | 180 | 3.12 | 76.8 | 38.7 | 38.7 | 0 | 38.7 | 0 |  |  |  | 38.7 |
| cs3-lv-cubic | 1 | 1 | unstable=1 | 240 | 3.31 | 103 | 41.9 | 43 | 0 | 40.4 | 0 |  |  |  | 37.8 |
| cs3-lv-cubic | 1 | 2 | all | 420 | 3.44 | 115 | 26.4 | 26.7 | 0 | 26 | 0 |  |  |  | 26 |
| cs3-lv-cubic | 1 | 2 | unstable=0 | 366 | 3.57 | 115 | 26.7 | 26.7 | 0 | 26.7 | 0 |  |  |  | 26.7 |
| cs3-lv-cubic | 1 | 2 | unstable=1 | 54 | 2.68 | 81.7 | 25.1 | 27.4 | 0 | 23.9 | 0 |  |  |  | 20.2 |
| cs3-lv-cubic | 2 | 1 | all | 420 | 2.5 | 77.5 | 21 | 21.8 | 0 | 20.5 | 0 |  |  |  | 19 |
| cs3-lv-cubic | 2 | 1 | unstable=0 | 150 | 3.01 | 51.9 | 10.2 | 10.2 | 0 | 10.2 | 0 |  |  |  | 10.2 |
| cs3-lv-cubic | 2 | 1 | unstable=1 | 270 | 2.5 | 77.5 | 26.6 | 27.5 | 0 | 25.4 | 0 |  |  |  | 23 |
| cs3-lv-cubic | 2 | 2 | all | 420 | 2.93 | 133 | 11.5 | 12 | 0 | 11.4 | 0 |  |  |  | 10.9 |
| cs3-lv-cubic | 2 | 2 | unstable=0 | 288 | 2.87 | 133 | 11.3 | 11.3 | 0 | 11.3 | 0 |  |  |  | 11.3 |
| cs3-lv-cubic | 2 | 2 | unstable=1 | 132 | 3.29 | 67.3 | 12.9 | 15.8 | 0 | 12.3 | 0 |  |  |  | 9.89 |
| cs3-lv-cubic | 4 | 1 | all | 420 | 1.82 | 62.7 | 6.76 | 8.16 | 0 | 6.35 | 0 |  |  |  | 4.81 |
| cs3-lv-cubic | 4 | 1 | unstable=0 | 70 | 3.27 | 51.1 | 2.62 | 2.62 | 0 | 2.62 | 0 |  |  |  | 2.62 |
| cs3-lv-cubic | 4 | 1 | unstable=1 | 350 | 1.67 | 62.7 | 8.23 | 9.06 | 0 | 7.76 | 0 |  |  |  | 6.46 |
| cs3-lv-cubic | 4 | 2 | all | 420 | 2.86 | 141 | 4.36 | 5.05 | 0 | 4.03 | 0 |  |  |  | 3.19 |
| cs3-lv-cubic | 4 | 2 | unstable=0 | 166 | 2.88 | 141 | 4.78 | 4.78 | 0 | 4.78 | 0 |  |  |  | 4.78 |
| cs3-lv-cubic | 4 | 2 | unstable=1 | 250 | 2.86 | 122 | 4.33 | 5.19 | 0 | 3.77 | 0 |  |  |  | 2.47 |
| cs3-lv-cubic | 4 | 2 | unstable=2 | 4 | 2.31 | 3.31 | 1.64 | 1.79 | 0 | 1.23 | 0 |  |  |  | 0.604 |
| cs3-lv-cubic | 4 | 2 | unstable>=2 same-sign | 4 | 2.31 | 3.31 | 1.64 | 1.79 | 0 | 1.23 | 0 |  |  |  | 0.604 |
| cs3-lv-cubic | 8 | 1 | all | 420 | 1.6 | 61.7 | 2.32 | 3.34 | 0 | 2.16 | 2 |  |  |  | 1.3 |
| cs3-lv-cubic | 8 | 1 | unstable=1 | 350 | 1.32 | 61.7 | 2.57 | 3.74 | 0 | 2.42 | 0 |  |  |  | 1.77 |
| cs3-lv-cubic | 8 | 1 | unstable=2 | 70 | 2.45 | 55.2 | 1.84 | 1.66 | 0 | 1.38 | 2 |  |  |  | 0.782 |
| cs3-lv-cubic | 8 | 1 | opposite-sign | 7 | 2.52 | 23.5 | 4.47 | 4.48 | 0 | 3.88 | 0 |  |  |  | 3.13 |
| cs3-lv-cubic | 8 | 1 | unstable>=2 same-sign | 63 | 2.4 | 55.2 | 1.81 | 1.58 | 0 | 1.35 | 2 |  |  |  | 0.749 |
| cs3-lv-cubic | 8 | 2 | all | 420 | 2.74 | 144 | 2.1 | 2.62 | 0 | 1.89 | 0 |  |  |  | 0.944 |
| cs3-lv-cubic | 8 | 2 | unstable=0 | 70 | 2.32 | 144 | 3.21 | 3.21 | 0 | 3.21 | 0 |  |  |  | 3.21 |
| cs3-lv-cubic | 8 | 2 | unstable=1 | 212 | 2.79 | 123 | 2.62 | 3.43 | 0 | 2.31 | 0 |  |  |  | 1.25 |
| cs3-lv-cubic | 8 | 2 | unstable=2 | 124 | 3.04 | 64.6 | 1.74 | 1.79 | 0 | 1.32 | 0 |  |  |  | 0.417 |
| cs3-lv-cubic | 8 | 2 | unstable>=3 | 14 | 2.45 | 26.1 | 1.45 | 1.69 | 0 | 1.18 | 0 |  |  |  | 0.16 |
| cs3-lv-cubic | 8 | 2 | opposite-sign | 6 | 1.01 | 3.81 | 3.31 | 3.44 | 0 | 2.7 | 0 |  |  |  | 1.38 |
| cs3-lv-cubic | 8 | 2 | unstable>=2 same-sign | 132 | 3.04 | 64.6 | 1.69 | 1.77 | 0 | 1.3 | 0 |  |  |  | 0.384 |
| e1-annulus-cubic | 1 | 1 | all | 480 | 3.27 | 406 | 16 | 17.1 | 0 | 15.1 | 0 |  |  |  | 14.5 |
| e1-annulus-cubic | 1 | 1 | unstable=0 | 306 | 3.66 | 118 | 41.6 | 41.6 | 0 | 41.6 | 0 |  |  |  | 41.6 |
| e1-annulus-cubic | 1 | 1 | unstable=1 | 174 | 2.61 | 406 | 8.84 | 9.34 | 0 | 8.51 | 0 |  |  |  | 7.63 |
| e1-annulus-cubic | 1 | 2 | all | 480 | 4.74 | 149 | 2.41 | 2.71 | 0 | 2.08 | 7 |  |  |  | 1.1 |
| e1-annulus-cubic | 1 | 2 | unstable=0 | 108 | 5.35 | 149 | 10.4 | 10.4 | 0 | 10.4 | 0 |  |  |  | 10.4 |
| e1-annulus-cubic | 1 | 2 | unstable=1 | 168 | 4.19 | 88.3 | 3.09 | 3.77 | 0 | 2.84 | 0 |  |  |  | 1.91 |
| e1-annulus-cubic | 1 | 2 | unstable=2 | 92 | 5.06 | 31 | 1.63 | 1.88 | 0 | 1.3 | 3 |  |  |  | 0.542 |
| e1-annulus-cubic | 1 | 2 | unstable>=3 | 112 | 5.17 | 50.8 | 2 | 2.12 | 0 | 1.5 | 4 |  |  |  | 0.268 |
| e1-annulus-cubic | 1 | 2 | opposite-sign | 135 | 4.96 | 50.8 | 2.05 | 2.16 | 0 | 1.58 | 1 |  |  |  | 0.319 |
| e1-annulus-cubic | 1 | 2 | unstable>=2 same-sign | 69 | 5.44 | 31 | 1.45 | 1.63 | 0 | 1.22 | 6 |  |  |  | 0.513 |
| e1-annulus-cubic | 2 | 1 | all | 480 | 3.15 | 204 | 6.03 | 6.8 | 0 | 5.4 | 0 |  |  |  | 4.08 |
| e1-annulus-cubic | 2 | 1 | unstable=0 | 240 | 3.18 | 96.3 | 16.7 | 16.7 | 0 | 16.7 | 0 |  |  |  | 16.7 |
| e1-annulus-cubic | 2 | 1 | unstable=1 | 216 | 3.13 | 204 | 3.85 | 4.9 | 0 | 3.61 | 0 |  |  |  | 2.27 |
| e1-annulus-cubic | 2 | 1 | unstable=2 | 24 | 2.98 | 4.9 | 1.96 | 1.97 | 0 | 1.48 | 0 |  |  |  | 1.11 |
| e1-annulus-cubic | 2 | 1 | opposite-sign | 12 | 3.08 | 4.4 | 4.02 | 4.1 | 0 | 3.25 | 0 |  |  |  | 2 |
| e1-annulus-cubic | 2 | 1 | unstable>=2 same-sign | 12 | 2.24 | 4.9 | 1.52 | 1.63 | 0 | 1.29 | 0 |  |  |  | 0.543 |
| e1-annulus-cubic | 2 | 2 | all | 480 | 5.26 | 187 | 2.06 | 2.23 | 0 | 1.62 | 17 |  |  |  | 0.334 |
| e1-annulus-cubic | 2 | 2 | unstable=0 | 44 | 5.2 | 75 | 7.09 | 7.09 | 0 | 7.09 | 0 |  |  |  | 7.09 |
| e1-annulus-cubic | 2 | 2 | unstable=1 | 124 | 4.35 | 187 | 2.97 | 3.95 | 0 | 2.69 | 0 |  |  |  | 1.82 |
| e1-annulus-cubic | 2 | 2 | unstable=2 | 72 | 5.18 | 118 | 1.59 | 1.9 | 0 | 1.24 | 0 |  |  |  | 0.347 |
| e1-annulus-cubic | 2 | 2 | unstable>=3 | 240 | 5.57 | 64.2 | 1.75 | 1.87 | 0 | 1.41 | 17 |  |  |  | 0.141 |
| e1-annulus-cubic | 2 | 2 | opposite-sign | 194 | 5.62 | 118 | 2.04 | 1.98 | 0 | 1.52 | 11 |  |  |  | 0.145 |
| e1-annulus-cubic | 2 | 2 | unstable>=2 same-sign | 118 | 5.24 | 104 | 1.47 | 1.65 | 0 | 1.16 | 6 |  |  |  | 0.227 |
| e1-annulus-cubic | 4 | 1 | all | 480 | 3.07 | 143 | 2.66 | 3.33 | 0 | 2.25 | 0 |  |  |  | 1.12 |
| e1-annulus-cubic | 4 | 1 | unstable=0 | 126 | 3.47 | 83.2 | 22.5 | 22.5 | 0 | 22.5 | 0 |  |  |  | 22.5 |
| e1-annulus-cubic | 4 | 1 | unstable=1 | 192 | 2.9 | 143 | 2.9 | 3.64 | 0 | 2.58 | 0 |  |  |  | 1.21 |
| e1-annulus-cubic | 4 | 1 | unstable=2 | 114 | 3.04 | 28.6 | 1.72 | 2.11 | 0 | 1.35 | 0 |  |  |  | 0.458 |
| e1-annulus-cubic | 4 | 1 | unstable>=3 | 48 | 3.06 | 14 | 1.46 | 1.6 | 0 | 1.18 | 0 |  |  |  | 0.254 |
| e1-annulus-cubic | 4 | 1 | opposite-sign | 42 | 2.78 | 14 | 1.99 | 2.35 | 0 | 1.67 | 0 |  |  |  | 0.646 |
| e1-annulus-cubic | 4 | 1 | unstable>=2 same-sign | 120 | 3.45 | 28.6 | 1.58 | 1.84 | 0 | 1.29 | 0 |  |  |  | 0.321 |
| e1-annulus-cubic | 4 | 2 | all | 480 | 5.52 | 193 | 1.68 | 1.75 | 0 | 1.31 | 31 |  |  |  | 0.0916 |
| e1-annulus-cubic | 4 | 2 | unstable=0 | 14 | 3.09 | 13.5 | 1.59 | 1.59 | 0 | 1.59 | 0 |  |  |  | 1.59 |
| e1-annulus-cubic | 4 | 2 | unstable=1 | 60 | 4.42 | 76.7 | 2.41 | 3.02 | 0 | 2.07 | 0 |  |  |  | 1.49 |
| e1-annulus-cubic | 4 | 2 | unstable=2 | 64 | 5.03 | 193 | 1.8 | 1.95 | 0 | 1.35 | 0 |  |  |  | 0.434 |
| e1-annulus-cubic | 4 | 2 | unstable>=3 | 342 | 5.8 | 139 | 1.49 | 1.62 | 0 | 1.16 | 31 |  |  |  | 0.056 |
| e1-annulus-cubic | 4 | 2 | opposite-sign | 239 | 5.53 | 121 | 1.84 | 1.81 | 0 | 1.38 | 17 |  |  |  | 0.0458 |
| e1-annulus-cubic | 4 | 2 | unstable>=2 same-sign | 167 | 5.88 | 193 | 1.43 | 1.49 | 0 | 1.11 | 14 |  |  |  | 0.116 |
| e1-annulus-cubic | 8 | 1 | all | 480 | 3.08 | 128 | 1.6 | 1.87 | 0 | 1.27 | 0 |  |  |  | 0.279 |
| e1-annulus-cubic | 8 | 1 | unstable=0 | 48 | 3.34 | 9.68 | 6.11 | 6.11 | 0 | 6.11 | 0 |  |  |  | 6.11 |
| e1-annulus-cubic | 8 | 1 | unstable=1 | 132 | 3.09 | 128 | 3.06 | 4.4 | 0 | 2.9 | 0 |  |  |  | 1.41 |
| e1-annulus-cubic | 8 | 1 | unstable=2 | 84 | 3.44 | 30.5 | 1.6 | 1.98 | 0 | 1.27 | 0 |  |  |  | 0.282 |
| e1-annulus-cubic | 8 | 1 | unstable>=3 | 216 | 2.96 | 28.2 | 1.42 | 1.5 | 0 | 1.08 | 0 |  |  |  | 0.127 |
| e1-annulus-cubic | 8 | 1 | opposite-sign | 65 | 2.71 | 17.5 | 1.66 | 1.74 | 0 | 1.26 | 0 |  |  |  | 0.17 |
| e1-annulus-cubic | 8 | 1 | unstable>=2 same-sign | 235 | 3.28 | 30.5 | 1.42 | 1.55 | 0 | 1.13 | 0 |  |  |  | 0.144 |
| e1-annulus-cubic | 8 | 2 | all | 480 | 5.57 | 196 | 1.45 | 1.54 | 0 | 1.12 | 67 |  |  |  | 0.0239 |
| e1-annulus-cubic | 8 | 2 | unstable=1 | 22 | 3.91 | 77.5 | 1.66 | 2.67 | 0 | 1.6 | 0 |  |  |  | 0.601 |
| e1-annulus-cubic | 8 | 2 | unstable=2 | 36 | 5.43 | 34.4 | 1.73 | 1.69 | 0 | 1.32 | 0 |  |  |  | 0.401 |
| e1-annulus-cubic | 8 | 2 | unstable>=3 | 422 | 5.66 | 196 | 1.42 | 1.49 | 0 | 1.08 | 67 |  |  |  | 0.0195 |
| e1-annulus-cubic | 8 | 2 | opposite-sign | 257 | 5.53 | 123 | 1.72 | 1.73 | 0 | 1.26 | 40 |  |  |  | 0.0129 |
| e1-annulus-cubic | 8 | 2 | unstable>=2 same-sign | 201 | 5.84 | 196 | 1.38 | 1.33 | 0 | 1.04 | 27 |  |  |  | 0.0563 |
| mnist-d1-pwl |  | 1 | all | 31360 | 1.29 | 1.8e+04 | 1 | 2 | 0 | 1 | 0 | 2 | 1 | 2 |  |
| mnist-d1-pwl |  | 1 | unstable=0 | 31330 | 1.29 | 1.8e+04 |  |  |  |  |  |  |  |  |  |
| mnist-d1-pwl |  | 1 | unstable=1 | 30 | 3.7 | 59.8 | 1 | 2 | 0 | 1 | 0 | 2 | 1 | 2 |  |
| wdbc-pwl |  | 1 | all | 7200 | 8.02 | 2.05e+05 | 1 | 1.4 | 0 | 0.699 | 222 | 1.4 | 1 | 1.4 |  |
| wdbc-pwl |  | 1 | unstable=0 | 6978 | 8.02 | 2.05e+05 |  |  |  |  |  |  |  |  |  |
| wdbc-pwl |  | 1 | unstable=1 | 222 | 8.35 | 262 | 1 | 1.4 | 0 | 0.699 | 222 | 1.4 | 1 | 1.4 |  |
| wdbc-pwl |  | 2 | all | 480 | 9.5 | 305 | 1 | 1.31 | 0 | 0.657 | 176 | 1.31 | 1 | 1.31 |  |
| wdbc-pwl |  | 2 | unstable=0 | 304 | 9.89 | 305 |  |  |  |  |  |  |  |  |  |
| wdbc-pwl |  | 2 | unstable=1 | 176 | 8.85 | 242 | 1 | 1.31 | 0 | 0.657 | 176 | 1.31 | 1 | 1.31 |  |
| cs5b-tab4-cubic | 1 | 1 | all | 960 | 6.05 | 1.11e+03 | 666 | 666 | 0 | 666 | 0 |  |  |  | 666 |
| cs5b-tab4-cubic | 1 | 1 | unstable=0 | 948 | 6.07 | 1.11e+03 | 678 | 678 | 0 | 678 | 0 |  |  |  | 678 |
| cs5b-tab4-cubic | 1 | 1 | unstable=1 | 12 | 5 | 36.8 | 133 | 140 | 0 | 132 | 0 |  |  |  | 124 |
| cs5b-tab4-cubic | 1 | 2 | all | 720 | 6.63 | 273 | 45.3 | 45.6 | 0 | 45.1 | 0 |  |  |  | 44.2 |
| cs5b-tab4-cubic | 1 | 2 | unstable=0 | 585 | 6.47 | 269 | 55.5 | 55.5 | 0 | 55.5 | 0 |  |  |  | 55.5 |
| cs5b-tab4-cubic | 1 | 2 | unstable=1 | 135 | 7.7 | 273 | 17.7 | 19.3 | 0 | 17.4 | 0 |  |  |  | 16.8 |
| cs5b-tab4-cubic | 2 | 1 | all | 960 | 3.59 | 651 | 204 | 204 | 0 | 204 | 0 |  |  |  | 204 |
| cs5b-tab4-cubic | 2 | 1 | unstable=0 | 924 | 3.63 | 651 | 206 | 206 | 0 | 206 | 0 |  |  |  | 206 |
| cs5b-tab4-cubic | 2 | 1 | unstable=1 | 36 | 2.62 | 38.2 | 59.3 | 65.9 | 0 | 58.3 | 0 |  |  |  | 51.5 |
| cs5b-tab4-cubic | 2 | 2 | all | 720 | 6.65 | 327 | 13.7 | 14.4 | 0 | 13.2 | 0 |  |  |  | 12 |
| cs5b-tab4-cubic | 2 | 2 | unstable=0 | 456 | 6.58 | 307 | 18.5 | 18.5 | 0 | 18.5 | 0 |  |  |  | 18.5 |
| cs5b-tab4-cubic | 2 | 2 | unstable=1 | 258 | 6.9 | 327 | 8.99 | 9.41 | 0 | 8.4 | 0 |  |  |  | 6.93 |
| cs5b-tab4-cubic | 2 | 2 | unstable=2 | 6 | 3.59 | 8.45 | 1.75 | 1.78 | 0 | 1.46 | 0 |  |  |  | 1.12 |
| cs5b-tab4-cubic | 2 | 2 | opposite-sign | 2 | 8.35 | 8.45 | 8.47 | 8.43 | 0 | 7.78 | 0 |  |  |  | 6.97 |
| cs5b-tab4-cubic | 2 | 2 | unstable>=2 same-sign | 4 | 3.47 | 3.61 | 1.53 | 1.54 | 0 | 1.29 | 0 |  |  |  | 1.01 |
| cs5b-tab4-cubic | 4 | 1 | all | 960 | 2.63 | 538 | 52.5 | 52.5 | 0 | 52.5 | 0 |  |  |  | 52.5 |
| cs5b-tab4-cubic | 4 | 1 | unstable=0 | 852 | 2.65 | 538 | 53.5 | 53.5 | 0 | 53.5 | 0 |  |  |  | 53.5 |
| cs5b-tab4-cubic | 4 | 1 | unstable=1 | 108 | 2.56 | 49.8 | 16.6 | 20.1 | 0 | 15.9 | 0 |  |  |  | 11.6 |
| cs5b-tab4-cubic | 4 | 2 | all | 720 | 7.01 | 341 | 4.89 | 5.19 | 0 | 4.57 | 3 |  |  |  | 3.69 |
| cs5b-tab4-cubic | 4 | 2 | unstable=0 | 309 | 7.05 | 341 | 7.5 | 7.5 | 0 | 7.5 | 0 |  |  |  | 7.5 |
| cs5b-tab4-cubic | 4 | 2 | unstable=1 | 312 | 7.53 | 328 | 4.13 | 5.09 | 0 | 3.88 | 0 |  |  |  | 2.54 |
| cs5b-tab4-cubic | 4 | 2 | unstable=2 | 87 | 6.18 | 188 | 1.95 | 2.06 | 0 | 1.5 | 3 |  |  |  | 0.655 |
| cs5b-tab4-cubic | 4 | 2 | unstable>=3 | 12 | 7.23 | 168 | 1.5 | 2.09 | 0 | 1.33 | 0 |  |  |  | 0.34 |
| cs5b-tab4-cubic | 4 | 2 | opposite-sign | 25 | 6.01 | 168 | 4.37 | 4.53 | 0 | 3.79 | 0 |  |  |  | 2.19 |
| cs5b-tab4-cubic | 4 | 2 | unstable>=2 same-sign | 74 | 6.27 | 188 | 1.7 | 1.88 | 0 | 1.35 | 3 |  |  |  | 0.445 |
| cs5b-tab4-cubic | 8 | 1 | all | 960 | 2.51 | 586 | 13.5 | 13.6 | 0 | 13.5 | 0 |  |  |  | 13.5 |
| cs5b-tab4-cubic | 8 | 1 | unstable=0 | 618 | 2.56 | 586 | 13.8 | 13.8 | 0 | 13.8 | 0 |  |  |  | 13.8 |
| cs5b-tab4-cubic | 8 | 1 | unstable=1 | 342 | 2.4 | 223 | 5.83 | 8.3 | 0 | 5.6 | 0 |  |  |  | 3.36 |
| cs5b-tab4-cubic | 8 | 2 | all | 720 | 7.14 | 349 | 2.17 | 2.46 | 6 | 1.84 | 10 |  |  |  | 1.09 |
| cs5b-tab4-cubic | 8 | 2 | unstable=0 | 141 | 8.42 | 349 | 3.05 | 3.05 | 0 | 3.05 | 0 |  |  |  | 3.05 |
| cs5b-tab4-cubic | 8 | 2 | unstable=1 | 297 | 6.61 | 337 | 3.09 | 3.76 | 0 | 2.66 | 0 |  |  |  | 1.55 |
| cs5b-tab4-cubic | 8 | 2 | unstable=2 | 138 | 8.98 | 249 | 1.75 | 1.7 | 3 | 1.35 | 7 |  |  |  | 0.449 |
| cs5b-tab4-cubic | 8 | 2 | unstable>=3 | 144 | 6.45 | 193 | 1.46 | 1.68 | 3 | 1.15 | 3 |  |  |  | 0.151 |
| cs5b-tab4-cubic | 8 | 2 | opposite-sign | 48 | 6.54 | 172 | 2.19 | 2.06 | 0 | 1.68 | 0 |  |  |  | 0.516 |
| cs5b-tab4-cubic | 8 | 2 | unstable>=2 same-sign | 234 | 7.44 | 249 | 1.5 | 1.63 | 6 | 1.2 | 10 |  |  |  | 0.239 |
| cs5-moons-cubic | 1 | 1 | all | 640 | 2.75 | 381 | 27.4 | 27.5 | 0 | 27.4 | 0 |  |  |  | 27.1 |
| cs5-moons-cubic | 1 | 1 | unstable=0 | 472 | 2.75 | 381 | 29.4 | 29.4 | 0 | 29.4 | 0 |  |  |  | 29.4 |
| cs5-moons-cubic | 1 | 1 | unstable=1 | 168 | 2.72 | 147 | 20.5 | 21.5 | 0 | 20.3 | 0 |  |  |  | 18.2 |
| cs5-moons-cubic | 1 | 2 | all | 640 | 3.94 | 381 | 7.02 | 7.52 | 0 | 6.57 | 0 |  |  |  | 5.57 |
| cs5-moons-cubic | 1 | 2 | unstable=0 | 318 | 3.73 | 381 | 29.4 | 29.4 | 0 | 29.4 | 0 |  |  |  | 29.4 |
| cs5-moons-cubic | 1 | 2 | unstable=1 | 274 | 4.38 | 151 | 3.74 | 4.47 | 0 | 3.47 | 0 |  |  |  | 2.28 |
| cs5-moons-cubic | 1 | 2 | unstable=2 | 48 | 3.67 | 79.7 | 1.55 | 1.77 | 0 | 1.27 | 0 |  |  |  | 0.658 |
| cs5-moons-cubic | 1 | 2 | opposite-sign | 15 | 3.4 | 69.7 | 2.02 | 2.03 | 0 | 1.56 | 0 |  |  |  | 0.935 |
| cs5-moons-cubic | 1 | 2 | unstable>=2 same-sign | 33 | 3.73 | 79.7 | 1.53 | 1.57 | 0 | 1.23 | 0 |  |  |  | 0.455 |
| cs5-moons-cubic | 2 | 1 | all | 640 | 2.58 | 246 | 8.63 | 9.6 | 0 | 8.32 | 0 |  |  |  | 7.53 |
| cs5-moons-cubic | 2 | 1 | unstable=0 | 368 | 2.54 | 246 | 14.4 | 14.4 | 0 | 14.4 | 0 |  |  |  | 14.4 |
| cs5-moons-cubic | 2 | 1 | unstable=1 | 272 | 2.66 | 121 | 6.44 | 7.7 | 0 | 5.97 | 0 |  |  |  | 4.3 |
| cs5-moons-cubic | 2 | 2 | all | 640 | 3.91 | 388 | 3.05 | 3.56 | 0 | 2.78 | 2 |  |  |  | 1.88 |
| cs5-moons-cubic | 2 | 2 | unstable=0 | 198 | 3.17 | 380 | 13.8 | 13.8 | 0 | 13.8 | 0 |  |  |  | 13.8 |
| cs5-moons-cubic | 2 | 2 | unstable=1 | 242 | 3.99 | 388 | 3.21 | 4.18 | 0 | 2.96 | 0 |  |  |  | 1.9 |
| cs5-moons-cubic | 2 | 2 | unstable=2 | 118 | 4 | 155 | 1.72 | 1.83 | 0 | 1.32 | 1 |  |  |  | 0.569 |
| cs5-moons-cubic | 2 | 2 | unstable>=3 | 82 | 4.32 | 81.6 | 1.45 | 1.73 | 0 | 1.16 | 1 |  |  |  | 0.225 |
| cs5-moons-cubic | 2 | 2 | opposite-sign | 62 | 3.7 | 82.7 | 2.18 | 2.43 | 0 | 1.73 | 0 |  |  |  | 0.632 |
| cs5-moons-cubic | 2 | 2 | unstable>=2 same-sign | 138 | 4.52 | 155 | 1.55 | 1.7 | 0 | 1.2 | 2 |  |  |  | 0.316 |
| cs5-moons-cubic | 4 | 1 | all | 640 | 2.46 | 242 | 3.45 | 4.04 | 0 | 3.11 | 0 |  |  |  | 1.8 |
| cs5-moons-cubic | 4 | 1 | unstable=0 | 216 | 2.38 | 242 | 6.19 | 6.19 | 0 | 6.19 | 0 |  |  |  | 6.19 |
| cs5-moons-cubic | 4 | 1 | unstable=1 | 312 | 2.53 | 89 | 3.35 | 4.02 | 0 | 2.86 | 0 |  |  |  | 1.72 |
| cs5-moons-cubic | 4 | 1 | unstable=2 | 112 | 2.36 | 42.7 | 1.84 | 1.93 | 0 | 1.43 | 0 |  |  |  | 0.547 |
| cs5-moons-cubic | 4 | 1 | opposite-sign | 19 | 2.01 | 6.2 | 3.92 | 3.79 | 0 | 3.43 | 0 |  |  |  | 2.05 |
| cs5-moons-cubic | 4 | 1 | unstable>=2 same-sign | 93 | 2.54 | 42.7 | 1.81 | 1.8 | 0 | 1.35 | 0 |  |  |  | 0.502 |
| cs5-moons-cubic | 4 | 2 | all | 640 | 4.44 | 398 | 1.85 | 2.06 | 0 | 1.51 | 16 |  |  |  | 0.519 |
| cs5-moons-cubic | 4 | 2 | unstable=0 | 94 | 3.05 | 193 | 7.94 | 7.94 | 0 | 7.94 | 0 |  |  |  | 7.94 |
| cs5-moons-cubic | 4 | 2 | unstable=1 | 192 | 4.58 | 398 | 3.59 | 4.55 | 0 | 3.24 | 0 |  |  |  | 1.96 |
| cs5-moons-cubic | 4 | 2 | unstable=2 | 116 | 5.63 | 382 | 1.73 | 1.85 | 0 | 1.33 | 0 |  |  |  | 0.387 |
| cs5-moons-cubic | 4 | 2 | unstable>=3 | 238 | 4.41 | 166 | 1.41 | 1.49 | 0 | 1.09 | 16 |  |  |  | 0.12 |
| cs5-moons-cubic | 4 | 2 | opposite-sign | 113 | 3.89 | 382 | 1.78 | 1.76 | 0 | 1.33 | 4 |  |  |  | 0.205 |
| cs5-moons-cubic | 4 | 2 | unstable>=2 same-sign | 241 | 4.98 | 245 | 1.46 | 1.5 | 0 | 1.15 | 12 |  |  |  | 0.19 |
| cs5-moons-cubic | 8 | 1 | all | 640 | 2.44 | 243 | 1.73 | 2.33 | 0 | 1.49 | 0 |  |  |  | 0.519 |
| cs5-moons-cubic | 8 | 1 | unstable=0 | 104 | 2.49 | 243 | 8.36 | 8.36 | 0 | 8.36 | 0 |  |  |  | 8.36 |
| cs5-moons-cubic | 8 | 1 | unstable=1 | 232 | 2.33 | 112 | 3.31 | 4.01 | 0 | 2.85 | 0 |  |  |  | 1.52 |
| cs5-moons-cubic | 8 | 1 | unstable=2 | 120 | 2.8 | 80.8 | 1.58 | 1.54 | 0 | 1.26 | 0 |  |  |  | 0.339 |
| cs5-moons-cubic | 8 | 1 | unstable>=3 | 184 | 2.35 | 42.8 | 1.46 | 1.61 | 0 | 1.15 | 0 |  |  |  | 0.163 |
| cs5-moons-cubic | 8 | 1 | opposite-sign | 51 | 2.11 | 31.7 | 2.12 | 2.12 | 0 | 1.66 | 0 |  |  |  | 0.569 |
| cs5-moons-cubic | 8 | 1 | unstable>=2 same-sign | 253 | 2.61 | 80.8 | 1.48 | 1.52 | 0 | 1.15 | 0 |  |  |  | 0.18 |
| cs5-moons-cubic | 8 | 2 | all | 640 | 4.36 | 402 | 1.48 | 1.6 | 0 | 1.17 | 75 |  |  |  | 0.134 |
| cs5-moons-cubic | 8 | 2 | unstable=0 | 36 | 2.12 | 192 | 3.19 | 3.19 | 0 | 3.19 | 0 |  |  |  | 3.19 |
| cs5-moons-cubic | 8 | 2 | unstable=1 | 134 | 5.79 | 211 | 2.77 | 3.48 | 0 | 2.51 | 0 |  |  |  | 1.24 |
| cs5-moons-cubic | 8 | 2 | unstable=2 | 70 | 4.01 | 402 | 1.63 | 1.86 | 0 | 1.32 | 0 |  |  |  | 0.421 |
| cs5-moons-cubic | 8 | 2 | unstable>=3 | 400 | 4.7 | 380 | 1.37 | 1.4 | 0 | 1.05 | 75 |  |  |  | 0.0557 |
| cs5-moons-cubic | 8 | 2 | opposite-sign | 148 | 4.35 | 380 | 1.53 | 1.57 | 0 | 1.16 | 26 |  |  |  | 0.0551 |
| cs5-moons-cubic | 8 | 2 | unstable>=2 same-sign | 322 | 4.77 | 402 | 1.38 | 1.37 | 0 | 1.06 | 49 |  |  |  | 0.0748 |
| drybean-cubic | 1 | 1 | all | 3840 | 10.9 | 3.78e+03 | 1.3e+03 | 1.3e+03 | 0 | 1.3e+03 | 0 |  |  |  | 1.3e+03 |
| drybean-cubic | 1 | 1 | unstable=0 | 3714 | 10.9 | 3.78e+03 | 1.32e+03 | 1.32e+03 | 0 | 1.32e+03 | 0 |  |  |  | 1.32e+03 |
| drybean-cubic | 1 | 1 | unstable=1 | 126 | 11.4 | 2.53e+03 | 904 | 923 | 0 | 902 | 0 |  |  |  | 893 |
| drybean-cubic | 1 | 2 | all | 1680 | 8.44 | 1.11e+03 | 7.87 | 8.21 | 0 | 7.77 | 0 |  |  |  | 7.4 |
| drybean-cubic | 1 | 2 | unstable=0 | 1078 | 8.33 | 817 | 8.11 | 8.11 | 0 | 8.11 | 0 |  |  |  | 8.11 |
| drybean-cubic | 1 | 2 | unstable=1 | 602 | 8.69 | 1.11e+03 | 7.56 | 8.37 | 0 | 7.14 | 0 |  |  |  | 5.97 |
| drybean-cubic | 2 | 1 | all | 3840 | 6.59 | 2.18e+03 | 342 | 342 | 0 | 342 | 0 |  |  |  | 341 |
| drybean-cubic | 2 | 1 | unstable=0 | 3654 | 6.58 | 2.18e+03 | 337 | 337 | 0 | 337 | 0 |  |  |  | 337 |
| drybean-cubic | 2 | 1 | unstable=1 | 186 | 6.69 | 1.31e+03 | 376 | 387 | 0 | 373 | 0 |  |  |  | 360 |
| drybean-cubic | 2 | 2 | all | 1680 | 9.27 | 1.06e+03 | 3.23 | 3.65 | 98 | 3.1 | 105 |  |  |  | 2.5 |
| drybean-cubic | 2 | 2 | unstable=0 | 567 | 8.19 | 1.05e+03 | 3.65 | 3.65 | 7 | 3.65 | 7 |  |  |  | 3.65 |
| drybean-cubic | 2 | 2 | unstable=1 | 994 | 10.4 | 1.06e+03 | 3.13 | 3.91 | 42 | 2.86 | 42 |  |  |  | 1.92 |
| drybean-cubic | 2 | 2 | unstable=2 | 119 | 4.83 | 338 | 1.29 | 1.19 | 49 | 1.11 | 56 |  |  |  | 0.798 |
| drybean-cubic | 2 | 2 | opposite-sign | 20 | 8.69 | 36.2 | 4.69 | 4.65 | 0 | 4.03 | 0 |  |  |  | 3.2 |
| drybean-cubic | 2 | 2 | unstable>=2 same-sign | 99 | 2.35 | 338 | 1.06 | 1.15 | 49 | 0.956 | 56 |  |  |  | 0.744 |
| drybean-cubic | 4 | 1 | all | 3840 | 5.28 | 1.9e+03 | 92.2 | 94.4 | 0 | 91.5 | 0 |  |  |  | 89.5 |
| drybean-cubic | 4 | 1 | unstable=0 | 3408 | 5.28 | 1.9e+03 | 90.4 | 90.4 | 0 | 90.4 | 0 |  |  |  | 90.4 |
| drybean-cubic | 4 | 1 | unstable=1 | 432 | 5.25 | 1.14e+03 | 95.8 | 102 | 0 | 94.3 | 0 |  |  |  | 87.9 |
| drybean-cubic | 4 | 2 | all | 1680 | 9.65 | 1.16e+03 | 1.91 | 2.35 | 217 | 1.6 | 280 |  |  |  | 0.797 |
| drybean-cubic | 4 | 2 | unstable=0 | 63 | 10.3 | 351 | 1.39 | 1.39 | 7 | 1.39 | 7 |  |  |  | 1.39 |
| drybean-cubic | 4 | 2 | unstable=1 | 819 | 8.95 | 1.16e+03 | 2.59 | 3.3 | 42 | 2.32 | 63 |  |  |  | 1.24 |
| drybean-cubic | 4 | 2 | unstable=2 | 532 | 11.4 | 1.15e+03 | 1.68 | 1.81 | 70 | 1.32 | 91 |  |  |  | 0.492 |
| drybean-cubic | 4 | 2 | unstable>=3 | 266 | 5.85 | 1.15e+03 | 1.41 | 1.5 | 98 | 1.15 | 119 |  |  |  | 0.336 |
| drybean-cubic | 4 | 2 | opposite-sign | 150 | 9.58 | 391 | 2.6 | 2.72 | 0 | 2.16 | 0 |  |  |  | 0.94 |
| drybean-cubic | 4 | 2 | unstable>=2 same-sign | 648 | 10.5 | 1.15e+03 | 1.53 | 1.63 | 168 | 1.24 | 210 |  |  |  | 0.361 |
| drybean-cubic | 8 | 1 | all | 3840 | 5.08 | 1.9e+03 | 22.9 | 26 | 0 | 22.3 | 0 |  |  |  | 20 |
| drybean-cubic | 8 | 1 | unstable=0 | 3042 | 5.05 | 1.9e+03 | 27.2 | 27.2 | 0 | 27.2 | 0 |  |  |  | 27.2 |
| drybean-cubic | 8 | 1 | unstable=1 | 798 | 5.11 | 1.12e+03 | 21.8 | 25.6 | 0 | 20.7 | 0 |  |  |  | 17 |
| drybean-cubic | 8 | 2 | all | 1680 | 9.68 | 1.19e+03 | 1.46 | 1.53 | 323 | 1.15 | 362 |  |  |  | 0.261 |
| drybean-cubic | 8 | 2 | unstable=0 | 7 | 98.8 | 246 | 0.217 | 0.217 | 7 | 0.217 | 7 |  |  |  | 0.217 |
| drybean-cubic | 8 | 2 | unstable=1 | 119 | 8.74 | 361 | 1.6 | 2.51 | 0 | 1.54 | 0 |  |  |  | 0.449 |
| drybean-cubic | 8 | 2 | unstable=2 | 560 | 9.36 | 1.19e+03 | 1.72 | 1.67 | 57 | 1.31 | 79 |  |  |  | 0.388 |
| drybean-cubic | 8 | 2 | unstable>=3 | 994 | 9.74 | 1.17e+03 | 1.4 | 1.37 | 259 | 1.07 | 276 |  |  |  | 0.151 |
| drybean-cubic | 8 | 2 | opposite-sign | 270 | 7.32 | 411 | 1.84 | 1.94 | 1 | 1.37 | 9 |  |  |  | 0.303 |
| drybean-cubic | 8 | 2 | unstable>=2 same-sign | 1284 | 9.96 | 1.19e+03 | 1.42 | 1.39 | 315 | 1.09 | 346 |  |  |  | 0.219 |
| magic-cubic | 1 | 1 | all | 4000 | 11.7 | 2.59e+03 | 1.12e+03 | 1.12e+03 | 0 | 1.12e+03 | 0 |  |  |  | 1.12e+03 |
| magic-cubic | 1 | 1 | unstable=0 | 3930 | 11.6 | 2.59e+03 | 1.13e+03 | 1.13e+03 | 0 | 1.13e+03 | 0 |  |  |  | 1.13e+03 |
| magic-cubic | 1 | 1 | unstable=1 | 70 | 17.1 | 805 | 854 | 860 | 0 | 851 | 0 |  |  |  | 842 |
| magic-cubic | 1 | 2 | all | 800 | 8.87 | 420 | 7.88 | 8.15 | 2 | 7.78 | 2 |  |  |  | 7.35 |
| magic-cubic | 1 | 2 | unstable=0 | 480 | 8.88 | 420 | 9.3 | 9.3 | 0 | 9.3 | 0 |  |  |  | 9.3 |
| magic-cubic | 1 | 2 | unstable=1 | 320 | 8.8 | 159 | 6.42 | 7.29 | 2 | 6.14 | 2 |  |  |  | 5.12 |
| magic-cubic | 2 | 1 | all | 4000 | 7.05 | 1.84e+03 | 307 | 308 | 0 | 307 | 0 |  |  |  | 306 |
| magic-cubic | 2 | 1 | unstable=0 | 3830 | 7.03 | 1.84e+03 | 303 | 303 | 0 | 303 | 0 |  |  |  | 303 |
| magic-cubic | 2 | 1 | unstable=1 | 170 | 7.99 | 332 | 383 | 389 | 0 | 378 | 0 |  |  |  | 361 |
| magic-cubic | 2 | 2 | all | 800 | 9.8 | 527 | 3.51 | 4.11 | 20 | 3.27 | 24 |  |  |  | 2.58 |
| magic-cubic | 2 | 2 | unstable=0 | 224 | 12.5 | 400 | 4.36 | 4.36 | 2 | 4.36 | 2 |  |  |  | 4.36 |
| magic-cubic | 2 | 2 | unstable=1 | 524 | 8.91 | 527 | 3.49 | 4.3 | 16 | 3.19 | 18 |  |  |  | 2.22 |
| magic-cubic | 2 | 2 | unstable=2 | 52 | 5.16 | 121 | 1.73 | 1.73 | 2 | 1.38 | 4 |  |  |  | 0.862 |
| magic-cubic | 2 | 2 | opposite-sign | 11 | 3.41 | 42.5 | 4.48 | 4.19 | 0 | 3.62 | 0 |  |  |  | 2.9 |
| magic-cubic | 2 | 2 | unstable>=2 same-sign | 41 | 5.93 | 121 | 1.64 | 1.58 | 2 | 1.3 | 4 |  |  |  | 0.767 |
| magic-cubic | 4 | 1 | all | 4000 | 5.76 | 1.74e+03 | 80.7 | 83.1 | 0 | 79.9 | 0 |  |  |  | 76 |
| magic-cubic | 4 | 1 | unstable=0 | 3590 | 5.77 | 1.74e+03 | 73.2 | 73.2 | 0 | 73.2 | 0 |  |  |  | 73.2 |
| magic-cubic | 4 | 1 | unstable=1 | 410 | 5.72 | 781 | 101 | 107 | 0 | 98.1 | 0 |  |  |  | 89.2 |
| magic-cubic | 4 | 2 | all | 800 | 10.2 | 565 | 1.85 | 2.2 | 58 | 1.6 | 70 |  |  |  | 0.844 |
| magic-cubic | 4 | 2 | unstable=0 | 46 | 17 | 190 | 1.79 | 1.79 | 4 | 1.79 | 4 |  |  |  | 1.79 |
| magic-cubic | 4 | 2 | unstable=1 | 383 | 10.4 | 428 | 2.32 | 3.06 | 7 | 2.08 | 11 |  |  |  | 1.16 |
| magic-cubic | 4 | 2 | unstable=2 | 293 | 10.6 | 565 | 1.68 | 1.76 | 41 | 1.27 | 41 |  |  |  | 0.481 |
| magic-cubic | 4 | 2 | unstable>=3 | 78 | 5.37 | 144 | 1.45 | 1.76 | 6 | 1.2 | 14 |  |  |  | 0.248 |
| magic-cubic | 4 | 2 | opposite-sign | 62 | 8.04 | 111 | 2.8 | 3.1 | 0 | 2.36 | 0 |  |  |  | 1.2 |
| magic-cubic | 4 | 2 | unstable>=2 same-sign | 309 | 8.72 | 565 | 1.56 | 1.63 | 47 | 1.22 | 55 |  |  |  | 0.374 |
| magic-cubic | 8 | 1 | all | 4000 | 5.31 | 1.74e+03 | 22.4 | 25.8 | 0 | 21.6 | 0 |  |  |  | 18.3 |
| magic-cubic | 8 | 1 | unstable=0 | 3230 | 5.13 | 1.74e+03 | 16.5 | 16.5 | 0 | 16.5 | 0 |  |  |  | 16.5 |
| magic-cubic | 8 | 1 | unstable=1 | 770 | 6.16 | 893 | 26.8 | 30.5 | 0 | 25.6 | 0 |  |  |  | 22 |
| magic-cubic | 8 | 2 | all | 800 | 10.3 | 571 | 1.47 | 1.59 | 100 | 1.19 | 112 |  |  |  | 0.249 |
| magic-cubic | 8 | 2 | unstable=0 | 6 | 0.161 | 0.267 | 0.161 | 0.161 | 6 | 0.161 | 6 |  |  |  | 0.161 |
| magic-cubic | 8 | 2 | unstable=1 | 74 | 18.4 | 432 | 1.88 | 2.82 | 0 | 1.72 | 0 |  |  |  | 0.691 |
| magic-cubic | 8 | 2 | unstable=2 | 246 | 10.7 | 298 | 1.64 | 1.78 | 28 | 1.3 | 34 |  |  |  | 0.405 |
| magic-cubic | 8 | 2 | unstable>=3 | 474 | 8.72 | 571 | 1.41 | 1.46 | 66 | 1.08 | 72 |  |  |  | 0.148 |
| magic-cubic | 8 | 2 | opposite-sign | 124 | 9.69 | 357 | 1.91 | 1.92 | 0 | 1.45 | 0 |  |  |  | 0.4 |
| magic-cubic | 8 | 2 | unstable>=2 same-sign | 596 | 9.22 | 571 | 1.42 | 1.49 | 94 | 1.1 | 106 |  |  |  | 0.206 |
| wdbc-cubic | 1 | 1 | all | 7200 | 5.87 | 5.32e+03 | 1.1e+03 | 1.1e+03 | 0 | 1.1e+03 | 0 |  |  |  | 1.1e+03 |
| wdbc-cubic | 1 | 1 | unstable=0 | 6942 | 5.79 | 5.32e+03 | 1.1e+03 | 1.1e+03 | 0 | 1.1e+03 | 0 |  |  |  | 1.1e+03 |
| wdbc-cubic | 1 | 1 | unstable=1 | 258 | 8.18 | 1.59e+03 | 1.07e+03 | 1.09e+03 | 0 | 1.06e+03 | 0 |  |  |  | 1.02e+03 |
| wdbc-cubic | 1 | 2 | all | 480 | 5.76 | 2.96e+03 | 9.29 | 9.74 | 0 | 9.12 | 0 |  |  |  | 8.77 |
| wdbc-cubic | 1 | 2 | unstable=0 | 334 | 5.6 | 2.96e+03 | 9.76 | 9.76 | 0 | 9.76 | 0 |  |  |  | 9.76 |
| wdbc-cubic | 1 | 2 | unstable=1 | 146 | 6.19 | 2.96e+03 | 8.44 | 9.38 | 0 | 8.09 | 0 |  |  |  | 6.55 |
| wdbc-cubic | 2 | 1 | all | 7200 | 3.02 | 1.21e+03 | 317 | 319 | 0 | 317 | 0 |  |  |  | 316 |
| wdbc-cubic | 2 | 1 | unstable=0 | 6792 | 3 | 1.21e+03 | 317 | 317 | 0 | 317 | 0 |  |  |  | 317 |
| wdbc-cubic | 2 | 1 | unstable=1 | 408 | 3.22 | 736 | 316 | 323 | 0 | 311 | 0 |  |  |  | 305 |
| wdbc-cubic | 2 | 2 | all | 480 | 6.14 | 3.4e+03 | 3.75 | 4.08 | 0 | 3.62 | 0 |  |  |  | 3.18 |
| wdbc-cubic | 2 | 2 | unstable=0 | 194 | 5.63 | 3.4e+03 | 4.14 | 4.14 | 0 | 4.14 | 0 |  |  |  | 4.14 |
| wdbc-cubic | 2 | 2 | unstable=1 | 286 | 6.45 | 3.4e+03 | 3.52 | 3.96 | 0 | 3.17 | 0 |  |  |  | 2.62 |
| wdbc-cubic | 4 | 1 | all | 7200 | 1.94 | 900 | 79.9 | 82 | 0 | 79.1 | 0 |  |  |  | 76.3 |
| wdbc-cubic | 4 | 1 | unstable=0 | 6426 | 1.94 | 900 | 82.3 | 82.3 | 0 | 82.3 | 0 |  |  |  | 82.3 |
| wdbc-cubic | 4 | 1 | unstable=1 | 774 | 1.97 | 683 | 76.3 | 81.7 | 0 | 73.8 | 0 |  |  |  | 67.3 |
| wdbc-cubic | 4 | 2 | all | 480 | 6.3 | 3.59e+03 | 1.85 | 2.09 | 48 | 1.63 | 57 |  |  |  | 1.19 |
| wdbc-cubic | 4 | 2 | unstable=0 | 54 | 2.04 | 3.59e+03 | 1.95 | 1.95 | 6 | 1.95 | 6 |  |  |  | 1.95 |
| wdbc-cubic | 4 | 2 | unstable=1 | 285 | 6.3 | 2.42e+03 | 2.23 | 2.63 | 11 | 1.97 | 15 |  |  |  | 1.33 |
| wdbc-cubic | 4 | 2 | unstable=2 | 139 | 6.97 | 3.59e+03 | 1.66 | 1.73 | 31 | 1.28 | 36 |  |  |  | 0.535 |
| wdbc-cubic | 4 | 2 | unstable>=3 | 2 | 6.16 | 7.76 | 1.41 | 2.17 | 0 | 1.32 | 0 |  |  |  | 0.362 |
| wdbc-cubic | 4 | 2 | opposite-sign | 22 | 12 | 232 | 3.11 | 3.27 | 0 | 2.58 | 0 |  |  |  | 1.31 |
| wdbc-cubic | 4 | 2 | unstable>=2 same-sign | 119 | 6.45 | 3.59e+03 | 1.61 | 1.57 | 31 | 1.23 | 36 |  |  |  | 0.496 |
| wdbc-cubic | 8 | 1 | all | 7200 | 1.65 | 777 | 21.3 | 24.7 | 0 | 20.4 | 0 |  |  |  | 16.7 |
| wdbc-cubic | 8 | 1 | unstable=0 | 5766 | 1.63 | 777 | 25.2 | 25.2 | 0 | 25.2 | 0 |  |  |  | 25.2 |
| wdbc-cubic | 8 | 1 | unstable=1 | 1434 | 1.73 | 677 | 20.7 | 24.6 | 0 | 19.8 | 0 |  |  |  | 15.3 |
| wdbc-cubic | 8 | 2 | all | 480 | 6.45 | 3.62e+03 | 1.4 | 1.4 | 139 | 1.11 | 158 |  |  |  | 0.389 |
| wdbc-cubic | 8 | 2 | unstable=0 | 7 | 7.33 | 3.62e+03 | 0.359 | 0.359 | 7 | 0.359 | 7 |  |  |  | 0.359 |
| wdbc-cubic | 8 | 2 | unstable=1 | 103 | 4.15 | 2.45e+03 | 1.31 | 1.52 | 23 | 1.28 | 32 |  |  |  | 0.706 |
| wdbc-cubic | 8 | 2 | unstable=2 | 188 | 6.37 | 503 | 1.48 | 1.44 | 61 | 1.25 | 65 |  |  |  | 0.454 |
| wdbc-cubic | 8 | 2 | unstable>=3 | 182 | 7.07 | 3.62e+03 | 1.39 | 1.31 | 48 | 1.07 | 54 |  |  |  | 0.172 |
| wdbc-cubic | 8 | 2 | opposite-sign | 39 | 8.87 | 236 | 1.9 | 1.94 | 0 | 1.45 | 2 |  |  |  | 0.357 |
| wdbc-cubic | 8 | 2 | unstable>=2 same-sign | 331 | 6.43 | 3.62e+03 | 1.39 | 1.34 | 109 | 1.08 | 117 |  |  |  | 0.321 |
| mnist-d1-cubic | 1 | 1 | all | 31360 | 4.93 | 7.38e+03 | 459 | 460 | 0 | 459 | 0 |  |  |  | 459 |
| mnist-d1-cubic | 1 | 1 | unstable=0 | 31330 | 4.92 | 7.38e+03 | 459 | 459 | 0 | 459 | 0 |  |  |  | 459 |
| mnist-d1-cubic | 1 | 1 | unstable=1 | 30 | 9.32 | 186 | 490 | 517 | 0 | 490 | 0 |  |  |  | 463 |
| mnist-d1-cubic | 4 | 1 | all | 31360 | 1.59 | 5.98e+03 | 65.2 | 65.7 | 0 | 65.1 | 0 |  |  |  | 64.9 |
| mnist-d1-cubic | 4 | 1 | unstable=0 | 30670 | 1.57 | 5.98e+03 | 65.6 | 65.6 | 0 | 65.6 | 0 |  |  |  | 65.6 |
| mnist-d1-cubic | 4 | 1 | unstable=1 | 690 | 3.66 | 1.3e+03 | 60.6 | 65.7 | 0 | 58.1 | 0 |  |  |  | 51.2 |
| fashion-fckan-cubic | 1 | 1 | all | 31360 | 8.64 | 2.59e+04 | 807 | 807 | 0 | 807 | 0 |  |  |  | 807 |
| fashion-fckan-cubic | 1 | 1 | unstable=0 | 31040 | 8.57 | 2.59e+04 | 810 | 810 | 0 | 810 | 0 |  |  |  | 810 |
| fashion-fckan-cubic | 1 | 1 | unstable=1 | 320 | 13.2 | 2.07e+03 | 574 | 601 | 0 | 574 | 0 |  |  |  | 556 |
| fashion-fckan-cubic | 4 | 1 | all | 31360 | 2.25 | 2.45e+03 | 56.6 | 58.4 | 0 | 55.7 | 0 |  |  |  | 53.1 |
| fashion-fckan-cubic | 4 | 1 | unstable=0 | 29110 | 2.09 | 2.45e+03 | 55 | 55 | 0 | 55 | 0 |  |  |  | 55 |
| fashion-fckan-cubic | 4 | 1 | unstable=1 | 2250 | 6.11 | 1.45e+03 | 59.1 | 64.2 | 0 | 56.9 | 0 |  |  |  | 50.2 |
| mnist-depth2-cubic | 1 | 1 | all | 50176 | 2.67 | 5.11e+04 | 243 | 243 | 0 | 243 | 0 |  |  |  | 243 |
| mnist-depth2-cubic | 1 | 1 | unstable=0 | 50096 | 2.65 | 5.11e+04 | 241 | 241 | 0 | 241 | 0 |  |  |  | 241 |
| mnist-depth2-cubic | 1 | 1 | unstable=1 | 80 | 8.25 | 1.13e+03 | 842 | 861 | 0 | 842 | 0 |  |  |  | 822 |
| mnist-depth2-cubic | 1 | 2 | all | 640 | 5.47 | 851 | 413 | 413 | 0 | 413 | 0 |  |  |  | 413 |
| mnist-depth2-cubic | 1 | 2 | unstable=0 | 630 | 5.47 | 851 | 413 | 413 | 0 | 413 | 0 |  |  |  | 413 |
| mnist-depth2-cubic | 1 | 2 | unstable=1 | 10 | 5.65 | 83.5 | 441 | 445 | 0 | 437 | 0 |  |  |  | 429 |
| mnist-depth2-cubic | 4 | 1 | all | 50176 | 1.19 | 4.52e+03 | 29.1 | 29.1 | 0 | 29.1 | 0 |  |  |  | 29.1 |
| mnist-depth2-cubic | 4 | 1 | unstable=0 | 49360 | 1.18 | 4.52e+03 | 26.9 | 26.9 | 0 | 26.9 | 0 |  |  |  | 26.9 |
| mnist-depth2-cubic | 4 | 1 | unstable=1 | 816 | 3.87 | 706 | 58.8 | 63.2 | 0 | 56.5 | 0 |  |  |  | 49.6 |
| mnist-depth2-cubic | 4 | 2 | all | 640 | 2.03 | 289 | 30.6 | 30.6 | 0 | 30.4 | 0 |  |  |  | 30.2 |
| mnist-depth2-cubic | 4 | 2 | unstable=0 | 560 | 1.89 | 289 | 28.9 | 28.9 | 0 | 28.9 | 0 |  |  |  | 28.9 |
| mnist-depth2-cubic | 4 | 2 | unstable=1 | 80 | 2.34 | 179 | 48.6 | 50.8 | 0 | 46.7 | 0 |  |  |  | 43.3 |


## End-to-end tightness vs depth

Per network and matched relaxation class: median over 24 queries of (converted / native) certified output-width ratio and gap to the attack margin (< 1: the converted pipeline is tighter).

| net | depth | arm | pair | s | n | KAN wr | ReLU wr | wr R/K | #R tighter | gap R/K | #R gap< | KAN s | ReLU s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ladder-cubic-d1 | 1 | cubic | IBP | 1 | 24 | 1 | 3.37 | 3.37 | 0 | 3.95e+03 | 0 | 0.00273 | 7.51e-05 |
| ladder-cubic-d1 | 1 | cubic | IBP | 2 | 24 | 1 | 3.62 | 3.62 | 0 | 4.45e+03 | 0 | 0.00273 | 8.89e-05 |
| ladder-cubic-d1 | 1 | cubic | IBP | 4 | 24 | 1 | 3.45 | 3.45 | 0 | 4.37e+03 | 0 | 0.00273 | 8.87e-05 |
| ladder-cubic-d1 | 1 | cubic | IBP | 8 | 24 | 1 | 3.39 | 3.39 | 0 | 4.28e+03 | 0 | 0.00273 | 9.21e-05 |
| ladder-cubic-d1 | 1 | cubic | CROWN | 1 | 24 | 1.07 | 2.08 | 1.97 | 1 | 1.58e+03 | 1 | 0.0026 | 0.000179 |
| ladder-cubic-d1 | 1 | cubic | CROWN | 2 | 24 | 1.07 | 1.48 | 1.41 | 0 | 435 | 0 | 0.0026 | 0.000196 |
| ladder-cubic-d1 | 1 | cubic | CROWN | 4 | 24 | 1.07 | 1.2 | 1.08 | 2 | 116 | 2 | 0.0026 | 0.000196 |
| ladder-cubic-d1 | 1 | cubic | CROWN | 8 | 24 | 1.07 | 1.12 | 1.04 | 4 | 31.1 | 2 | 0.0026 | 0.000199 |
| ladder-cubic-d1 | 1 | cubic | CROWN vs alpha-CROWN | 1 | 24 | 1.07 | 2.06 | 1.93 | 1 | 1.58e+03 | 1 | 0.0026 | 0.0522 |
| ladder-cubic-d1 | 1 | cubic | CROWN vs alpha-CROWN | 2 | 24 | 1.07 | 1.39 | 1.29 | 1 | 435 | 0 | 0.0026 | 0.0526 |
| ladder-cubic-d1 | 1 | cubic | CROWN vs alpha-CROWN | 4 | 24 | 1.07 | 1.11 | 1.01 | 9 | 116 | 2 | 0.0026 | 0.0592 |
| ladder-cubic-d1 | 1 | cubic | CROWN vs alpha-CROWN | 8 | 24 | 1.07 | 1.03 | 0.983 | 21 | 31.1 | 2 | 0.0026 | 0.0632 |
| ladder-cubic-d1 | 1 | cubic | approx star | 1 | 24 | 1 | 2.06 | 2.06 | 0 | 1.89e+03 | 0 | 0.0094 | 0.00124 |
| ladder-cubic-d1 | 1 | cubic | approx star | 2 | 24 | 1 | 1.38 | 1.38 | 0 | 535 | 0 | 0.0094 | 0.00355 |
| ladder-cubic-d1 | 1 | cubic | approx star | 4 | 24 | 1 | 1.1 | 1.1 | 0 | 137 | 0 | 0.0094 | 0.00415 |
| ladder-cubic-d1 | 1 | cubic | approx star | 8 | 24 | 1 | 1.03 | 1.03 | 0 | 35.4 | 0 | 0.0094 | 0.00713 |
| ladder-cubic-d2 | 2 | cubic | IBP | 1 | 24 | 1.85 | 37.3 | 14.4 | 0 | 43.3 | 0 | 0.0124 | 0.000228 |
| ladder-cubic-d2 | 2 | cubic | IBP | 2 | 24 | 1.85 | 55.5 | 22 | 0 | 58.7 | 0 | 0.0124 | 0.000368 |
| ladder-cubic-d2 | 2 | cubic | IBP | 4 | 24 | 1.85 | 59.7 | 23.9 | 0 | 61.7 | 0 | 0.0124 | 0.000465 |
| ladder-cubic-d2 | 2 | cubic | IBP | 8 | 24 | 1.85 | 60 | 23.8 | 0 | 60.6 | 0 | 0.0124 | 0.000723 |
| ladder-cubic-d2 | 2 | cubic | CROWN | 1 | 24 | 1.42 | 6.19 | 3.88 | 0 | 8.42 | 0 | 0.0123 | 0.000387 |
| ladder-cubic-d2 | 2 | cubic | CROWN | 2 | 24 | 1.42 | 3.1 | 1.95 | 0 | 5.03 | 0 | 0.0123 | 0.000611 |
| ladder-cubic-d2 | 2 | cubic | CROWN | 4 | 24 | 1.42 | 1.95 | 1.37 | 0 | 2.67 | 2 | 0.0123 | 0.000743 |
| ladder-cubic-d2 | 2 | cubic | CROWN | 8 | 24 | 1.42 | 1.69 | 1.19 | 2 | 1.66 | 4 | 0.0123 | 0.00108 |
| ladder-cubic-d2 | 2 | cubic | CROWN vs alpha-CROWN | 1 | 24 | 1.42 | 5.33 | 3.45 | 0 | 7.53 | 1 | 0.0123 | 0.18 |
| ladder-cubic-d2 | 2 | cubic | CROWN vs alpha-CROWN | 2 | 24 | 1.42 | 2.47 | 1.61 | 0 | 4.09 | 3 | 0.0123 | 0.182 |
| ladder-cubic-d2 | 2 | cubic | CROWN vs alpha-CROWN | 4 | 24 | 1.42 | 1.44 | 1.04 | 9 | 1.01 | 12 | 0.0123 | 0.183 |
| ladder-cubic-d2 | 2 | cubic | CROWN vs alpha-CROWN | 8 | 24 | 1.42 | 1.23 | 0.877 | 21 | 0.623 | 17 | 0.0123 | 0.186 |
| ladder-cubic-d2 | 2 | cubic | approx star | 1 | 24 | 1.2 | 5.18 | 3.92 | 0 | 16.7 | 0 | 0.0274 | 0.0193 |
| ladder-cubic-d2 | 2 | cubic | approx star | 2 | 24 | 1.2 | 2.45 | 1.89 | 0 | 5.59 | 0 | 0.0274 | 0.0292 |
| ladder-cubic-d2 | 2 | cubic | approx star | 4 | 24 | 1.2 | 1.42 | 1.19 | 0 | 2.04 | 2 | 0.0274 | 0.0465 |
| ladder-cubic-d2 | 2 | cubic | approx star | 8 | 24 | 1.2 | 1.21 | 0.996 | 13 | 1.27 | 11 | 0.0274 | 0.0815 |
| ladder-cubic-d3 | 3 | cubic | IBP | 1 | 24 | 1.83 | 81 | 35.6 | 0 | 111 | 0 | 0.0161 | 0.000573 |
| ladder-cubic-d3 | 3 | cubic | IBP | 2 | 24 | 1.83 | 121 | 50.9 | 0 | 150 | 0 | 0.0161 | 0.000551 |
| ladder-cubic-d3 | 3 | cubic | IBP | 4 | 24 | 1.83 | 139 | 55.8 | 0 | 167 | 0 | 0.0161 | 0.00102 |
| ladder-cubic-d3 | 3 | cubic | IBP | 8 | 24 | 1.83 | 145 | 58 | 0 | 172 | 0 | 0.0161 | 0.00201 |
| ladder-cubic-d3 | 3 | cubic | CROWN | 1 | 24 | 1.63 | 8.08 | 4.17 | 0 | 9.94 | 0 | 0.0161 | 0.000958 |
| ladder-cubic-d3 | 3 | cubic | CROWN | 2 | 24 | 1.63 | 3.7 | 2.32 | 0 | 4.15 | 0 | 0.0161 | 0.000856 |
| ladder-cubic-d3 | 3 | cubic | CROWN | 4 | 24 | 1.63 | 2.36 | 1.42 | 0 | 2.37 | 1 | 0.0161 | 0.00166 |
| ladder-cubic-d3 | 3 | cubic | CROWN | 8 | 24 | 1.63 | 2.08 | 1.26 | 3 | 1.68 | 2 | 0.0161 | 0.00353 |
| ladder-cubic-d3 | 3 | cubic | CROWN vs alpha-CROWN | 1 | 24 | 1.63 | 5.63 | 3.13 | 0 | 7.42 | 0 | 0.0161 | 0.33 |
| ladder-cubic-d3 | 3 | cubic | CROWN vs alpha-CROWN | 2 | 24 | 1.63 | 2.71 | 1.5 | 2 | 2.45 | 1 | 0.0161 | 0.319 |
| ladder-cubic-d3 | 3 | cubic | CROWN vs alpha-CROWN | 4 | 24 | 1.63 | 1.61 | 0.949 | 16 | 0.846 | 15 | 0.0161 | 0.325 |
| ladder-cubic-d3 | 3 | cubic | CROWN vs alpha-CROWN | 8 | 24 | 1.63 | 1.22 | 0.792 | 23 | 0.482 | 19 | 0.0161 | 0.359 |
| ladder-cubic-d3 | 3 | cubic | approx star | 1 | 24 | 1.3 | 5.57 | 3.69 | 0 | 11.2 | 0 | 0.0424 | 0.0442 |
| ladder-cubic-d3 | 3 | cubic | approx star | 2 | 24 | 1.3 | 2.68 | 1.76 | 0 | 3.83 | 0 | 0.0424 | 0.0477 |
| ladder-cubic-d3 | 3 | cubic | approx star | 4 | 24 | 1.3 | 1.6 | 1.15 | 2 | 1.39 | 8 | 0.0424 | 0.0818 |
| ladder-cubic-d3 | 3 | cubic | approx star | 8 | 24 | 1.3 | 1.2 | 0.983 | 14 | 0.76 | 16 | 0.0424 | 0.196 |
| ladder-cubic-d4 | 4 | cubic | IBP | 1 | 24 | 3.64 | 619 | 169 | 0 | 239 | 0 | 0.0193 | 0.000741 |
| ladder-cubic-d4 | 4 | cubic | IBP | 2 | 24 | 3.64 | 823 | 217 | 0 | 367 | 0 | 0.0193 | 0.000904 |
| ladder-cubic-d4 | 4 | cubic | IBP | 4 | 24 | 3.64 | 903 | 242 | 0 | 401 | 0 | 0.0193 | 0.00163 |
| ladder-cubic-d4 | 4 | cubic | IBP | 8 | 24 | 3.64 | 997 | 262 | 0 | 430 | 0 | 0.0193 | 0.00338 |
| ladder-cubic-d4 | 4 | cubic | CROWN | 1 | 24 | 2.02 | 30.1 | 12.1 | 0 | 23.6 | 0 | 0.0191 | 0.00117 |
| ladder-cubic-d4 | 4 | cubic | CROWN | 2 | 24 | 2.02 | 8.85 | 3.34 | 0 | 7.22 | 0 | 0.0191 | 0.0014 |
| ladder-cubic-d4 | 4 | cubic | CROWN | 4 | 24 | 2.02 | 4.49 | 1.94 | 0 | 3.09 | 0 | 0.0191 | 0.00244 |
| ladder-cubic-d4 | 4 | cubic | CROWN | 8 | 24 | 2.02 | 3.78 | 1.5 | 1 | 2.31 | 3 | 0.0191 | 0.00575 |
| ladder-cubic-d4 | 4 | cubic | CROWN vs alpha-CROWN | 1 | 24 | 2.02 | 17.4 | 6.54 | 0 | 11.9 | 0 | 0.0191 | 0.491 |
| ladder-cubic-d4 | 4 | cubic | CROWN vs alpha-CROWN | 2 | 24 | 2.02 | 4.86 | 1.88 | 0 | 2.77 | 0 | 0.0191 | 0.493 |
| ladder-cubic-d4 | 4 | cubic | CROWN vs alpha-CROWN | 4 | 24 | 2.02 | 2.56 | 0.989 | 12 | 0.945 | 14 | 0.0191 | 0.486 |
| ladder-cubic-d4 | 4 | cubic | CROWN vs alpha-CROWN | 8 | 24 | 2.02 | 1.89 | 0.766 | 20 | 0.522 | 19 | 0.0191 | 0.552 |
| ladder-cubic-d4 | 4 | cubic | approx star | 1 | 24 | 1.75 | 16.5 | 7.72 | 0 | 23.7 | 0 | 0.0557 | 0.0705 |
| ladder-cubic-d4 | 4 | cubic | approx star | 2 | 24 | 1.75 | 4.57 | 2.44 | 0 | 6.44 | 0 | 0.0557 | 0.1 |
| ladder-cubic-d4 | 4 | cubic | approx star | 4 | 24 | 1.75 | 2.46 | 1.23 | 0 | 1.49 | 2 | 0.0557 | 0.145 |
| ladder-cubic-d4 | 4 | cubic | approx star | 8 | 24 | 1.75 | 1.79 | 0.936 | 16 | 0.802 | 17 | 0.0557 | 0.35 |
| e3-D1 | 1 | pwl | IBP |  | 24 | 1 | 6.12 | 6.09 | 0 | 260 | 0 | 9e-05 | 3.26e-05 |
| e3-D1 | 1 | pwl | CROWN |  | 24 | 1 | 1 | 1 | 3 | 1.15 | 4 | 0.000158 | 0.00014 |
| e3-D1 | 1 | pwl | CROWN vs alpha-CROWN |  | 24 | 1 | 1 | 1 | 10 | 0.095 | 10 | 0.000158 | 0.0552 |
| e3-D1 | 1 | pwl | approx star |  | 24 | 1 | 1 | 1 | 10 | 0.208 | 10 | 0.00648 | 0.00114 |
| e3-D2 | 2 | pwl | IBP |  | 24 | 1.89 | 67.3 | 30.4 | 0 | 63.1 | 0 | 0.00269 | 4.23e-05 |
| e3-D2 | 2 | pwl | CROWN |  | 24 | 1.17 | 1.16 | 1 | 9 | 1 | 9 | 0.00273 | 0.000296 |
| e3-D2 | 2 | pwl | CROWN vs alpha-CROWN |  | 24 | 1.17 | 1.01 | 0.865 | 19 | 0.0303 | 19 | 0.00273 | 0.145 |
| e3-D2 | 2 | pwl | approx star |  | 24 | 1.1 | 1.01 | 0.923 | 19 | 0.0304 | 19 | 0.0153 | 0.00484 |
| e3-D3 | 3 | pwl | IBP |  | 24 | 3 | 491 | 160 | 0 | 156 | 0 | 0.00641 | 5.76e-05 |
| e3-D3 | 3 | pwl | CROWN |  | 24 | 1.5 | 1.32 | 0.947 | 16 | 0.643 | 20 | 0.00562 | 0.000494 |
| e3-D3 | 3 | pwl | CROWN vs alpha-CROWN |  | 24 | 1.5 | 1.08 | 0.723 | 23 | 0.0413 | 23 | 0.00562 | 0.297 |
| e3-D3 | 3 | pwl | approx star |  | 24 | 1.31 | 1.07 | 0.828 | 23 | 0.046 | 23 | 0.0274 | 0.00771 |
| e3-D4 | 4 | pwl | IBP |  | 24 | 2.92 | 3.11e+03 | 1.19e+03 | 0 | 1.13e+03 | 0 | 0.00998 | 6.57e-05 |
| e3-D4 | 4 | pwl | CROWN |  | 24 | 1.83 | 2.54 | 1.18 | 10 | 0.542 | 18 | 0.00852 | 0.000738 |
| e3-D4 | 4 | pwl | CROWN vs alpha-CROWN |  | 24 | 1.83 | 1.45 | 0.768 | 22 | 0.2 | 24 | 0.00852 | 0.497 |
| e3-D4 | 4 | pwl | approx star |  | 24 | 1.54 | 1.31 | 0.838 | 24 | 0.254 | 24 | 0.0422 | 0.0164 |
| e3-D5 | 5 | pwl | IBP |  | 24 | 3.07 | 4.32e+04 | 1.36e+04 | 0 | 1.53e+04 | 0 | 0.0135 | 7.57e-05 |
| e3-D5 | 5 | pwl | CROWN |  | 24 | 2.83 | 5.41 | 1.6 | 6 | 1.23 | 10 | 0.0121 | 0.000994 |
| e3-D5 | 5 | pwl | CROWN vs alpha-CROWN |  | 24 | 2.83 | 2.13 | 0.806 | 13 | 0.406 | 19 | 0.0121 | 0.736 |
| e3-D5 | 5 | pwl | approx star |  | 24 | 2.16 | 1.87 | 0.861 | 13 | 0.439 | 19 | 0.0613 | 0.025 |
| e3-D6 | 6 | pwl | IBP |  | 24 | 2.26 | 3.85e+05 | 1.43e+05 | 0 | 1.58e+05 | 0 | 0.0184 | 8.08e-05 |
| e3-D6 | 6 | pwl | CROWN |  | 24 | 2.46 | 16.8 | 4.66 | 2 | 5.34 | 4 | 0.0187 | 0.00114 |
| e3-D6 | 6 | pwl | CROWN vs alpha-CROWN |  | 24 | 2.46 | 3.79 | 1.12 | 9 | 1.47 | 9 | 0.0187 | 0.957 |
| e3-D6 | 6 | pwl | approx star |  | 24 | 2.02 | 2.68 | 1.15 | 9 | 1.03 | 12 | 0.0893 | 0.0601 |
| ladder-pwl-d1 | 1 | pwl | IBP |  | 24 | 1 | 7.8 | 7.76 | 0 | 1.1e+05 | 0 | 0.000105 | 3.34e-05 |
| ladder-pwl-d1 | 1 | pwl | CROWN |  | 24 | 1 | 1 | 1 | 0 | -4.89e-11 | 10 | 0.000163 | 0.000142 |
| ladder-pwl-d1 | 1 | pwl | CROWN vs alpha-CROWN |  | 24 | 1 | 1 | 1 | 10 | -3.54e-11 | 10 | 0.000163 | 0.0559 |
| ladder-pwl-d1 | 1 | pwl | approx star |  | 24 | 1 | 1 | 1 | 10 | 1.6e-11 | 10 | 0.0067 | 0.00125 |
| ladder-pwl-d2 | 2 | pwl | IBP |  | 24 | 2.34 | 87.2 | 37.4 | 0 | 63.8 | 0 | 0.00603 | 4.56e-05 |
| ladder-pwl-d2 | 2 | pwl | CROWN |  | 24 | 1.62 | 1.74 | 1.13 | 7 | 1.28 | 10 | 0.00613 | 0.000284 |
| ladder-pwl-d2 | 2 | pwl | CROWN vs alpha-CROWN |  | 24 | 1.62 | 1.24 | 0.813 | 24 | 0.604 | 24 | 0.00613 | 0.188 |
| ladder-pwl-d2 | 2 | pwl | approx star |  | 24 | 1.41 | 1.24 | 0.877 | 24 | 0.657 | 24 | 0.022 | 0.012 |
| ladder-pwl-d3 | 3 | pwl | IBP |  | 24 | 4.52 | 5.4e+03 | 1.14e+03 | 0 | 1.13e+03 | 0 | 0.00719 | 5.78e-05 |
| ladder-pwl-d3 | 3 | pwl | CROWN |  | 24 | 2.24 | 2.66 | 0.985 | 13 | 0.984 | 13 | 0.00741 | 0.00051 |
| ladder-pwl-d3 | 3 | pwl | CROWN vs alpha-CROWN |  | 24 | 2.24 | 1.79 | 0.8 | 20 | 0.795 | 16 | 0.00741 | 0.325 |
| ladder-pwl-d3 | 3 | pwl | approx star |  | 24 | 1.87 | 1.62 | 0.929 | 18 | 0.81 | 19 | 0.031 | 0.015 |
| ladder-pwl-d4 | 4 | pwl | IBP |  | 24 | 2.63 | 8e+03 | 3.18e+03 | 0 | 3.58e+03 | 0 | 0.00938 | 6.39e-05 |
| ladder-pwl-d4 | 4 | pwl | CROWN |  | 24 | 2.2 | 4.24 | 2.1 | 5 | 2.32 | 7 | 0.0096 | 0.000537 |
| ladder-pwl-d4 | 4 | pwl | CROWN vs alpha-CROWN |  | 24 | 2.2 | 2.41 | 1.09 | 11 | 1.03 | 12 | 0.0096 | 0.525 |
| ladder-pwl-d4 | 4 | pwl | approx star |  | 24 | 1.75 | 2.13 | 1.22 | 11 | 1.03 | 12 | 0.0396 | 0.0309 |


## Ablation: finer conversion of the 784-input cubic nets

Native members (side kan) from the main run; converted members at the main run's s = 1, 4 and at the ablation's finer s (s = 8; depth-2: layer-1 s = 4, layer-2 s = 16 / 64).  `gap` = attack margin - certified margin (median).

| instance | side | member | n | proved | falsified | T/O | med s | med gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist-d1-cubic | kan | crown-best | 16 | 11 | 4 | 0 | 9.6 | 0.0597 |
| mnist-d1-cubic | kan | ibp | 16 | 9 | 4 | 0 | 4.97 | 1.57 |
| mnist-d1-cubic | kan | star-approx | 16 | 11 | 4 | 0 | 7.64 | 0.0276 |
| mnist-d1-cubic | relu | abcrown@s1 | 16 | 1 | 4 | 0 | 3.69 |  |
| mnist-d1-cubic | relu | abcrown@s4 | 16 | 10 | 4 | 0 | 25.1 |  |
| mnist-d1-cubic | relu | abcrown@s8 | 16 | 11 | 4 | 0 | 49.7 |  |
| mnist-d1-cubic | relu | lirpa-alpha@s1 | 16 | 1 | 4 | 0 | 2.05 | 11.9 |
| mnist-d1-cubic | relu | lirpa-alpha@s4 | 16 | 10 | 4 | 0 | 7.62 | 0.824 |
| mnist-d1-cubic | relu | lirpa-alpha@s8 | 16 | 11 | 4 | 0 | 25.5 | 0.248 |
| mnist-d1-cubic | relu | relu-crown@s1 | 16 | 1 | 4 | 0 | 0.0371 | 11.9 |
| mnist-d1-cubic | relu | relu-crown@s4 | 16 | 10 | 4 | 0 | 0.114 | 0.895 |
| mnist-d1-cubic | relu | relu-crown@s8 | 16 | 11 | 4 | 0 | 0.233 | 0.29 |
| fashion-fckan-cubic | kan | crown-best | 16 | 9 | 7 | 0 | 9.51 | 0.131 |
| fashion-fckan-cubic | kan | ibp | 16 | 7 | 7 | 0 | 5.01 | 1.99 |
| fashion-fckan-cubic | kan | star-approx | 16 | 9 | 7 | 0 | 7.46 | 0.0478 |
| fashion-fckan-cubic | relu | abcrown@s1 | 16 | 0 | 7 | 0 | 3.63 |  |
| fashion-fckan-cubic | relu | abcrown@s4 | 16 | 6 | 7 | 0 | 4.55 |  |
| fashion-fckan-cubic | relu | abcrown@s8 | 16 | 0 | 7 | 8 | 39 |  |
| fashion-fckan-cubic | relu | lirpa-alpha@s1 | 16 | 0 | 7 | 0 | 3.13 | 16.7 |
| fashion-fckan-cubic | relu | lirpa-alpha@s4 | 16 | 6 | 7 | 0 | 11.4 | 1.14 |
| fashion-fckan-cubic | relu | lirpa-alpha@s8 | 16 | 8 | 7 | 0 | 35.2 | 0.317 |
| fashion-fckan-cubic | relu | relu-crown@s1 | 16 | 0 | 7 | 0 | 0.0455 | 16.7 |
| fashion-fckan-cubic | relu | relu-crown@s4 | 16 | 6 | 7 | 0 | 0.165 | 1.27 |
| fashion-fckan-cubic | relu | relu-crown@s8 | 16 | 7 | 7 | 0 | 0.375 | 0.442 |
| mnist-depth2-cubic | kan | crown-best | 16 | 16 | 0 | 0 | 11.3 | 0.0777 |
| mnist-depth2-cubic | kan | ibp | 16 | 11 | 0 | 0 | 11.4 | 2.51 |
| mnist-depth2-cubic | kan | star-approx | 16 | 16 | 0 | 0 | 21.3 | 0.104 |
| mnist-depth2-cubic | relu | abcrown@s1 | 16 | 0 | 0 | 0 | 3.76 |  |
| mnist-depth2-cubic | relu | abcrown@s4 | 16 | 11 | 0 | 0 | 27.9 |  |
| mnist-depth2-cubic | relu | abcrown@s4-16 | 16 | 15 | 0 | 0 | 34.4 |  |
| mnist-depth2-cubic | relu | abcrown@s4-64 | 16 | 14 | 0 | 1 | 51.8 |  |
| mnist-depth2-cubic | relu | lirpa-alpha@s1 | 16 | 0 | 0 | 0 | 3.93 | 23.4 |
| mnist-depth2-cubic | relu | lirpa-alpha@s4 | 16 | 11 | 0 | 0 | 10.9 | 2.68 |
| mnist-depth2-cubic | relu | lirpa-alpha@s4-16 | 16 | 15 | 0 | 0 | 16.6 | 0.808 |
| mnist-depth2-cubic | relu | lirpa-alpha@s4-64 | 16 | 15 | 0 | 0 | 29.6 | 0.595 |
| mnist-depth2-cubic | relu | relu-crown@s1 | 16 | 0 | 0 | 0 | 0.0895 | 23.6 |
| mnist-depth2-cubic | relu | relu-crown@s4 | 16 | 10 | 0 | 0 | 0.277 | 2.69 |
| mnist-depth2-cubic | relu | relu-crown@s4-16 | 16 | 15 | 0 | 0 | 0.439 | 0.822 |
| mnist-depth2-cubic | relu | relu-crown@s4-64 | 16 | 15 | 0 | 0 | 1.4 | 0.609 |

| instance | s | hinges | params nnz | convert s | glob err width |
|---:|---:|---:|---:|---:|---:|
| mnist-depth2-cubic | [4, 16] | 8305 | 3166874 | 43.2 | [3.025777251018988, 0.852739430516673] |
| mnist-depth2-cubic | [4, 64] | 9447 | 12210372 | 46.7 | [3.025777251018988, 0.08955082563440177] |
| mnist-d1-cubic | 8 | 17610 | 210576 | 59.2 | [1.2351665826240612] |
| fashion-fckan-cubic | 8 | 26707 | 319741 | 84.4 | [1.4563884257552624] |


## Per instance x member (both sides)

| instance | side | member | n | R/P | F | U | T/O | E | err | med s | tot s | med bound | med gap | med wr | med LPs | med stars | med nodes | med bin | med unstable | med BaB doms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier-cubic | kan | crown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00854 | 0.344 |  |  | 1.09 |  |  |  |  |  |  |
| cs1-barrier-cubic | kan | ibp | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00933 | 0.377 |  |  | 1.43 |  |  |  |  |  |  |
| cs1-barrier-cubic | kan | pwa-milp-K4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.123 | 6.47 |  |  | 1.01 |  |  | 11 |  |  |  |
| cs1-barrier-cubic | kan | star-approx | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0259 | 1.03 |  |  | 1.05 | 16 | 1 |  |  |  |  |
| cs1-barrier-cubic | kan | star-hybrid | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.118 | 4.98 |  |  | 1.02 | 90 | 6 |  |  |  |  |
| cs1-barrier-cubic | relu | abcrown@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.188 | 8.95 |  |  |  |  |  |  |  | 4 | 0 |
| cs1-barrier-cubic | relu | abcrown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.191 | 9.14 |  |  |  |  |  |  |  | 9 | 0 |
| cs1-barrier-cubic | relu | lirpa-alpha@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.171 | 7.73 |  |  | 2.23 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | lirpa-alpha@s2 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.179 | 7.4 |  |  | 1.39 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | lirpa-alpha@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.182 | 7.44 |  |  | 1.13 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | lirpa-alpha@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.188 | 7.78 |  |  | 1.05 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | lirpa-crown@s1 | 40 | 32 | 0 | 8 | 0 | 0 | 0 | 0.00364 | 0.148 |  |  | 2.28 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | lirpa-crown@s2 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.00359 | 0.143 |  |  | 1.45 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | lirpa-crown@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00344 | 0.139 |  |  | 1.18 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | lirpa-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00368 | 0.145 |  |  | 1.1 |  |  |  |  |  |  |
| cs1-barrier-cubic | relu | relu-astar@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.0101 | 0.393 |  |  | 2.23 | 10 |  |  |  | 4 |  |
| cs1-barrier-cubic | relu | relu-astar@s2 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.0126 | 0.504 |  |  | 1.39 | 12 |  |  |  | 5 |  |
| cs1-barrier-cubic | relu | relu-astar@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0177 | 0.723 |  |  | 1.13 | 20 |  |  |  | 9 |  |
| cs1-barrier-cubic | relu | relu-astar@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0267 | 1.19 |  |  | 1.05 | 32 |  |  |  | 15 |  |
| cs1-barrier-cubic | relu | relu-crown-glob@s1 | 40 | 27 | 0 | 13 | 0 | 0 | 0 | 0.000285 | 0.0113 |  |  | 3.64 |  |  |  |  | 6 |  |
| cs1-barrier-cubic | relu | relu-crown-glob@s2 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.000285 | 0.0106 |  |  | 2.04 |  |  |  |  | 7 |  |
| cs1-barrier-cubic | relu | relu-crown-glob@s4 | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.000309 | 0.0122 |  |  | 1.37 |  |  |  |  | 10 |  |
| cs1-barrier-cubic | relu | relu-crown-glob@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.000366 | 0.0144 |  |  | 1.15 |  |  |  |  | 16 |  |
| cs1-barrier-cubic | relu | relu-crown@s1 | 40 | 32 | 0 | 8 | 0 | 0 | 0 | 0.000532 | 0.0208 |  |  | 2.28 |  |  |  |  | 4 |  |
| cs1-barrier-cubic | relu | relu-crown@s2 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.000495 | 0.0192 |  |  | 1.45 |  |  |  |  | 5 |  |
| cs1-barrier-cubic | relu | relu-crown@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.000547 | 0.0205 |  |  | 1.18 |  |  |  |  | 9 |  |
| cs1-barrier-cubic | relu | relu-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000747 | 0.029 |  |  | 1.1 |  |  |  |  | 15 |  |
| cs1-barrier-cubic | relu | relu-ibp-glob@s1 | 40 | 8 | 0 | 32 | 0 | 0 | 0 | 0.00011 | 0.0045 |  |  | 8.49 |  |  |  |  | 7 |  |
| cs1-barrier-cubic | relu | relu-ibp-glob@s2 | 40 | 21 | 0 | 19 | 0 | 0 | 0 | 7.88e-05 | 0.00299 |  |  | 7.24 |  |  |  |  | 11 |  |
| cs1-barrier-cubic | relu | relu-ibp-glob@s4 | 40 | 22 | 0 | 18 | 0 | 0 | 0 | 0.000121 | 0.00492 |  |  | 6.9 |  |  |  |  | 18 |  |
| cs1-barrier-cubic | relu | relu-ibp-glob@s8 | 40 | 22 | 0 | 18 | 0 | 0 | 0 | 0.00012 | 0.00515 |  |  | 6.85 |  |  |  |  | 34 |  |
| cs1-barrier-cubic | relu | relu-ibp@s1 | 40 | 24 | 0 | 16 | 0 | 0 | 0 | 0.000365 | 0.0145 |  |  | 6.99 |  |  |  |  | 6 |  |
| cs1-barrier-cubic | relu | relu-ibp@s2 | 40 | 23 | 0 | 17 | 0 | 0 | 0 | 0.000324 | 0.0126 |  |  | 6.5 |  |  |  |  | 10 |  |
| cs1-barrier-cubic | relu | relu-ibp@s4 | 40 | 22 | 0 | 18 | 0 | 0 | 0 | 0.000366 | 0.0138 |  |  | 6.64 |  |  |  |  | 18 |  |
| cs1-barrier-cubic | relu | relu-ibp@s8 | 40 | 22 | 0 | 18 | 0 | 0 | 0 | 0.000517 | 0.0205 |  |  | 6.78 |  |  |  |  | 34 |  |
| cs1-barrier-cubic | relu | relu-milp@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.00492 | 0.21 |  |  | 2.21 |  |  | 2 | 4 | 4 |  |
| cs1-barrier-cubic | relu | relu-milp@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00986 | 0.492 |  |  | 1.11 |  |  | 2 | 9 | 9 |  |
| cs1-barrier-cubic | relu | relu-star@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.0412 | 2.12 |  |  | 2.21 | 49 | 11 |  |  | 4 |  |
| cs1-barrier-cubic | relu | relu-star@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.164 | 8.65 |  |  | 1.11 | 196 | 28 |  |  | 9 |  |
| cs1-barrier-pwl | kan | crown | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00281 | 0.121 |  |  | 1.09 |  |  |  |  |  |  |
| cs1-barrier-pwl | kan | exact-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0334 | 1.69 |  |  | 1 |  |  | 24 | 140 |  |  |
| cs1-barrier-pwl | kan | ibp | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.00392 | 0.158 |  |  | 1.44 |  |  |  |  |  |  |
| cs1-barrier-pwl | kan | star-approx | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0185 | 0.764 |  |  | 1.05 | 16 | 1 |  |  |  |  |
| cs1-barrier-pwl | kan | star-exact | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.207 | 11 |  |  | 1 | 258 | 18 |  |  |  |  |
| cs1-barrier-pwl | relu | abcrown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.232 | 10.6 |  |  |  |  |  |  |  | 8 | 0 |
| cs1-barrier-pwl | relu | lirpa-alpha | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.18 | 8.47 |  |  | 1.01 |  |  |  |  |  |  |
| cs1-barrier-pwl | relu | lirpa-crown | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00341 | 0.14 |  |  | 1.04 |  |  |  |  |  |  |
| cs1-barrier-pwl | relu | relu-astar | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0154 | 0.69 |  |  | 1.01 | 18 |  |  |  | 8 |  |
| cs1-barrier-pwl | relu | relu-crown | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.000407 | 0.016 |  |  | 1.04 |  |  |  |  | 8 |  |
| cs1-barrier-pwl | relu | relu-ibp | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 9.55e-05 | 0.00373 |  |  | 563 |  |  |  |  | 95 |  |
| cs1-barrier-pwl | relu | relu-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0104 | 0.624 |  |  | 1 |  |  | 2 | 8 | 8 |  |
| cs1-barrier-pwl | relu | relu-star | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0892 | 8.66 |  |  | 1 | 129 | 18 |  |  | 8 |  |
| cs1-ctrl-cubic | kan | crown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00878 | 0.354 |  |  | 1.17 |  |  |  |  |  |  |
| cs1-ctrl-cubic | kan | ibp | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00938 | 0.396 |  |  | 1.45 |  |  |  |  |  |  |
| cs1-ctrl-cubic | kan | pwa-milp-K4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0987 | 5.08 |  |  | 1.01 |  |  | 6 |  |  |  |
| cs1-ctrl-cubic | kan | star-approx | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0272 | 1.04 |  |  | 1.06 | 16 | 1 |  |  |  |  |
| cs1-ctrl-cubic | kan | star-hybrid | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.175 | 6.95 |  |  | 1.03 | 144 | 8 |  |  |  |  |
| cs1-ctrl-cubic | relu | abcrown@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.183 | 8.88 |  |  |  |  |  |  |  | 5 | 0 |
| cs1-ctrl-cubic | relu | abcrown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.277 | 9.98 |  |  |  |  |  |  |  | 14 | 0 |
| cs1-ctrl-cubic | relu | lirpa-alpha@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.198 | 8.4 |  |  | 1.9 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | lirpa-alpha@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.211 | 8.12 |  |  | 1.34 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | lirpa-alpha@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.21 | 8.14 |  |  | 1.1 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | lirpa-alpha@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.219 | 8.72 |  |  | 1.03 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | lirpa-crown@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.00355 | 0.144 |  |  | 1.94 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | lirpa-crown@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00346 | 0.137 |  |  | 1.36 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | lirpa-crown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00351 | 0.141 |  |  | 1.14 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | lirpa-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00383 | 0.157 |  |  | 1.08 |  |  |  |  |  |  |
| cs1-ctrl-cubic | relu | relu-astar@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.011 | 0.451 |  |  | 1.89 | 12 |  |  |  | 5 |  |
| cs1-ctrl-cubic | relu | relu-astar@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0164 | 0.642 |  |  | 1.34 | 18 |  |  |  | 8 |  |
| cs1-ctrl-cubic | relu | relu-astar@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0266 | 1.07 |  |  | 1.1 | 30 |  |  |  | 14 |  |
| cs1-ctrl-cubic | relu | relu-astar@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0525 | 2.06 |  |  | 1.03 | 58 |  |  |  | 28 |  |
| cs1-ctrl-cubic | relu | relu-crown-glob@s1 | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00028 | 0.0111 |  |  | 2.77 |  |  |  |  | 6 |  |
| cs1-ctrl-cubic | relu | relu-crown-glob@s2 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.000288 | 0.0109 |  |  | 1.8 |  |  |  |  | 9 |  |
| cs1-ctrl-cubic | relu | relu-crown-glob@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000327 | 0.0132 |  |  | 1.3 |  |  |  |  | 15 |  |
| cs1-ctrl-cubic | relu | relu-crown-glob@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000428 | 0.0172 |  |  | 1.12 |  |  |  |  | 28 |  |
| cs1-ctrl-cubic | relu | relu-crown@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.000534 | 0.0202 |  |  | 1.94 |  |  |  |  | 5 |  |
| cs1-ctrl-cubic | relu | relu-crown@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000483 | 0.0183 |  |  | 1.36 |  |  |  |  | 8 |  |
| cs1-ctrl-cubic | relu | relu-crown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000551 | 0.0207 |  |  | 1.14 |  |  |  |  | 14 |  |
| cs1-ctrl-cubic | relu | relu-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000814 | 0.0336 |  |  | 1.08 |  |  |  |  | 28 |  |
| cs1-ctrl-cubic | relu | relu-ibp-glob@s1 | 40 | 1 | 0 | 39 | 0 | 0 | 0 | 0.000107 | 0.00427 |  |  | 8.25 |  |  |  |  | 12 |  |
| cs1-ctrl-cubic | relu | relu-ibp-glob@s2 | 40 | 5 | 0 | 35 | 0 | 0 | 0 | 7.9e-05 | 0.003 |  |  | 7.58 |  |  |  |  | 20 |  |
| cs1-ctrl-cubic | relu | relu-ibp-glob@s4 | 40 | 4 | 0 | 36 | 0 | 0 | 0 | 0.000117 | 0.00474 |  |  | 7.63 |  |  |  |  | 39 |  |
| cs1-ctrl-cubic | relu | relu-ibp-glob@s8 | 40 | 4 | 0 | 36 | 0 | 0 | 0 | 0.000106 | 0.00476 |  |  | 7.72 |  |  |  |  | 78 |  |
| cs1-ctrl-cubic | relu | relu-ibp@s1 | 40 | 10 | 0 | 30 | 0 | 0 | 0 | 0.000355 | 0.0137 |  |  | 7.2 |  |  |  |  | 11 |  |
| cs1-ctrl-cubic | relu | relu-ibp@s2 | 40 | 9 | 0 | 31 | 0 | 0 | 0 | 0.000309 | 0.0119 |  |  | 6.96 |  |  |  |  | 18 |  |
| cs1-ctrl-cubic | relu | relu-ibp@s4 | 40 | 5 | 0 | 35 | 0 | 0 | 0 | 0.000357 | 0.0137 |  |  | 7.46 |  |  |  |  | 38 |  |
| cs1-ctrl-cubic | relu | relu-ibp@s8 | 40 | 4 | 0 | 36 | 0 | 0 | 0 | 0.000539 | 0.0226 |  |  | 7.66 |  |  |  |  | 78 |  |
| cs1-ctrl-cubic | relu | relu-milp@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.00566 | 0.239 |  |  | 1.89 |  |  | 2 | 5 | 5 |  |
| cs1-ctrl-cubic | relu | relu-milp@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0109 | 0.435 |  |  | 1.09 |  |  | 2 | 14 | 14 |  |
| cs1-ctrl-cubic | relu | relu-star@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.0611 | 2.94 |  |  | 1.89 | 74 | 16 |  |  | 5 |  |
| cs1-ctrl-cubic | relu | relu-star@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.538 | 22.7 |  |  | 1.09 | 682 | 68 |  |  | 14 |  |
| cs1-ctrl-pwl | kan | crown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00609 | 0.24 |  |  | 1.92 |  |  |  |  |  |  |
| cs1-ctrl-pwl | kan | exact-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.312 | 14.1 |  |  | 1 |  |  | 818 | 140 |  |  |
| cs1-ctrl-pwl | kan | ibp | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00722 | 0.286 |  |  | 2.02 |  |  |  |  |  |  |
| cs1-ctrl-pwl | kan | star-approx | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0247 | 0.943 |  |  | 1.57 | 16 | 1 |  |  |  |  |
| cs1-ctrl-pwl | kan | star-exact | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 2.03 | 99.8 |  |  | 1 | 2480 | 203 |  |  |  |  |
| cs1-ctrl-pwl | relu | abcrown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.278 | 9.91 |  |  |  |  |  |  |  | 37 | 0 |
| cs1-ctrl-pwl | relu | lirpa-alpha | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.217 | 9.51 |  |  | 1.01 |  |  |  |  |  |  |
| cs1-ctrl-pwl | relu | lirpa-crown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0033 | 0.14 |  |  | 1.11 |  |  |  |  |  |  |
| cs1-ctrl-pwl | relu | relu-astar | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0587 | 2.34 |  |  | 1.01 | 76 |  |  |  | 37 |  |
| cs1-ctrl-pwl | relu | relu-crown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000381 | 0.0158 |  |  | 1.11 |  |  |  |  | 37 |  |
| cs1-ctrl-pwl | relu | relu-ibp | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 8.68e-05 | 0.00361 |  |  | 1.26e+03 |  |  |  |  | 97 |  |
| cs1-ctrl-pwl | relu | relu-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0412 | 2.03 |  |  | 1 |  |  | 2 | 37 | 37 |  |
| cs1-ctrl-pwl | relu | relu-star | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 3.74 | 192 |  |  | 1 | 4664 | 203 |  |  | 37 |  |
| cs2-toy-cubic | kan | crown | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00867 | 0.308 |  |  | 1.26 |  |  |  |  |  |  |
| cs2-toy-cubic | kan | ibp | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00943 | 0.348 |  |  | 1.22 |  |  |  |  |  |  |
| cs2-toy-cubic | kan | pwa-milp-K4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0742 | 3.92 |  |  | 1.01 |  |  | 4 |  |  |  |
| cs2-toy-cubic | kan | star-approx | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0269 | 0.933 |  |  | 1.05 | 16 | 1 |  |  |  |  |
| cs2-toy-cubic | kan | star-hybrid | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.344 | 13.2 |  |  | 1.02 | 279 | 19 |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-alpha@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.193 | 7.73 |  |  | 1.98 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-alpha@s2 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.188 | 6.9 |  |  | 1.22 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-alpha@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.214 | 7.57 |  |  | 1.07 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-alpha@s8 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.218 | 7.79 |  |  | 1.03 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-crown@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00361 | 0.134 |  |  | 2.11 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-crown@s2 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00346 | 0.129 |  |  | 1.4 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-crown@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00355 | 0.126 |  |  | 1.36 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | lirpa-crown@s8 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00412 | 0.145 |  |  | 1.25 |  |  |  |  |  |  |
| cs2-toy-cubic | relu | relu-astar@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0178 | 0.609 |  |  | 1.96 | 20 |  |  |  | 9 |  |
| cs2-toy-cubic | relu | relu-astar@s2 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0265 | 0.944 |  |  | 1.22 | 30 |  |  |  | 14 |  |
| cs2-toy-cubic | relu | relu-astar@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0501 | 1.74 |  |  | 1.07 | 54 |  |  |  | 26 |  |
| cs2-toy-cubic | relu | relu-astar@s8 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0948 | 3.37 |  |  | 1.03 | 106 |  |  |  | 52 |  |
| cs2-toy-cubic | relu | relu-crown-glob@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000268 | 0.00927 |  |  | 2.91 |  |  |  |  | 10 |  |
| cs2-toy-cubic | relu | relu-crown-glob@s2 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000305 | 0.0105 |  |  | 1.67 |  |  |  |  | 15 |  |
| cs2-toy-cubic | relu | relu-crown-glob@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000324 | 0.0115 |  |  | 1.45 |  |  |  |  | 27 |  |
| cs2-toy-cubic | relu | relu-crown-glob@s8 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000548 | 0.0213 |  |  | 1.28 |  |  |  |  | 52 |  |
| cs2-toy-cubic | relu | relu-crown@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000553 | 0.0188 |  |  | 2.11 |  |  |  |  | 9 |  |
| cs2-toy-cubic | relu | relu-crown@s2 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000515 | 0.0179 |  |  | 1.4 |  |  |  |  | 14 |  |
| cs2-toy-cubic | relu | relu-crown@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000651 | 0.0226 |  |  | 1.36 |  |  |  |  | 26 |  |
| cs2-toy-cubic | relu | relu-crown@s8 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00112 | 0.0408 |  |  | 1.25 |  |  |  |  | 52 |  |
| cs2-toy-cubic | relu | relu-ibp-glob@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 7.8e-05 | 0.00277 |  |  | 17.4 |  |  |  |  | 18 |  |
| cs2-toy-cubic | relu | relu-ibp-glob@s2 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 7.9e-05 | 0.00278 |  |  | 17.5 |  |  |  |  | 32 |  |
| cs2-toy-cubic | relu | relu-ibp-glob@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 8.49e-05 | 0.00296 |  |  | 19.5 |  |  |  |  | 60 |  |
| cs2-toy-cubic | relu | relu-ibp-glob@s8 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000123 | 0.00476 |  |  | 19.3 |  |  |  |  | 115 |  |
| cs2-toy-cubic | relu | relu-ibp@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000371 | 0.0129 |  |  | 16.2 |  |  |  |  | 17 |  |
| cs2-toy-cubic | relu | relu-ibp@s2 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000332 | 0.0118 |  |  | 16.8 |  |  |  |  | 30 |  |
| cs2-toy-cubic | relu | relu-ibp@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000428 | 0.0152 |  |  | 19.2 |  |  |  |  | 60 |  |
| cs2-toy-cubic | relu | relu-ibp@s8 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000744 | 0.0273 |  |  | 19.2 |  |  |  |  | 115 |  |
| cs2-toy-cubic | relu | relu-milp@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00782 | 0.295 |  |  | 1.93 |  |  | 2 | 9 | 9 |  |
| cs2-toy-cubic | relu | relu-milp@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0202 | 1.06 |  |  | 1.06 |  |  | 2 | 26 | 26 |  |
| cs2-toy-cubic | relu | relu-star@s1 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.338 | 11.1 |  |  | 1.93 | 381 | 65 |  |  | 9 |  |
| cs2-toy-cubic | relu | relu-star@s4 | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 2.72 | 99.1 |  |  | 1.06 | 3173 | 220 |  |  | 26 |  |
| cs2-toy-pwl | kan | crown | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00618 | 0.213 |  |  | 1.39 |  |  |  |  |  |  |
| cs2-toy-pwl | kan | exact-milp | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.366 | 14 |  |  | 1 |  |  | 940 | 140 |  |  |
| cs2-toy-pwl | kan | ibp | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00694 | 0.263 |  |  | 1.15 |  |  |  |  |  |  |
| cs2-toy-pwl | kan | star-approx | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0252 | 0.855 |  |  | 1.12 | 16 | 1 |  |  |  |  |
| cs2-toy-pwl | kan | star-exact | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 3.21 | 138 |  |  | 1 | 4047 | 348 |  |  |  |  |
| cs2-toy-pwl | relu | lirpa-alpha | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.223 | 8.87 |  |  | 1.23 |  |  |  |  |  |  |
| cs2-toy-pwl | relu | lirpa-crown | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.00321 | 0.125 |  |  | 1.97 |  |  |  |  |  |  |
| cs2-toy-pwl | relu | relu-astar | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.0726 | 2.75 |  |  | 1.16 | 93 |  |  |  | 46 |  |
| cs2-toy-pwl | relu | relu-crown | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.000404 | 0.0146 |  |  | 1.97 |  |  |  |  | 46 |  |
| cs2-toy-pwl | relu | relu-ibp | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 9.26e-05 | 0.00327 |  |  | 808 |  |  |  |  | 98 |  |
| cs2-toy-pwl | relu | relu-milp | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 0.192 | 10.5 |  |  | 1 |  |  | 2 | 46 | 46 |  |
| cs2-toy-pwl | relu | relu-star | 36 | 0 | 0 | 0 | 0 | 36 | 0 | 7.19 | 344 |  |  | 1 | 8565 | 348 |  |  | 46 |  |
| cs3-lv-cubic | kan | crown | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0207 | 0.429 |  |  | 1.01 |  |  |  |  |  |  |
| cs3-lv-cubic | kan | ibp | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0214 | 0.453 |  |  | 1.06 |  |  |  |  |  |  |
| cs3-lv-cubic | kan | pwa-milp-K4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 2.14 | 42.3 |  |  | 1.01 |  |  | 852 |  |  |  |
| cs3-lv-cubic | kan | star-approx | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0504 | 1.01 |  |  | 1 | 26 | 1 |  |  |  |  |
| cs3-lv-cubic | kan | star-hybrid | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.231 | 5.18 |  |  | 1 | 146 | 4 |  |  |  |  |
| cs3-lv-cubic | relu | abcrown@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.281 | 5.38 |  |  |  |  |  |  |  | 5 | 0 |
| cs3-lv-cubic | relu | abcrown@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.245 | 4.79 |  |  |  |  |  |  |  | 9 | 0 |
| cs3-lv-cubic | relu | lirpa-alpha@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.216 | 5.18 |  |  | 1.14 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | lirpa-alpha@s2 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.208 | 4.26 |  |  | 1.06 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | lirpa-alpha@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.204 | 4.23 |  |  | 1.02 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | lirpa-alpha@s8 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.205 | 4.3 |  |  | 1.02 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | lirpa-crown@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00352 | 0.0789 |  |  | 1.15 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | lirpa-crown@s2 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00347 | 0.0732 |  |  | 1.07 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | lirpa-crown@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00371 | 0.0746 |  |  | 1.03 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | lirpa-crown@s8 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00363 | 0.0741 |  |  | 1.02 |  |  |  |  |  |  |
| cs3-lv-cubic | relu | relu-astar@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.011 | 0.235 |  |  | 1.14 | 12 |  |  |  | 5 |  |
| cs3-lv-cubic | relu | relu-astar@s2 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0142 | 0.3 |  |  | 1.05 | 14 |  |  |  | 6 |  |
| cs3-lv-cubic | relu | relu-astar@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0199 | 0.412 |  |  | 1.02 | 20 |  |  |  | 9 |  |
| cs3-lv-cubic | relu | relu-astar@s8 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0287 | 0.599 |  |  | 1 | 32 |  |  |  | 15 |  |
| cs3-lv-cubic | relu | relu-crown-glob@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000283 | 0.00585 |  |  | 1.22 |  |  |  |  | 7 |  |
| cs3-lv-cubic | relu | relu-crown-glob@s2 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000285 | 0.0061 |  |  | 1.1 |  |  |  |  | 8 |  |
| cs3-lv-cubic | relu | relu-crown-glob@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000244 | 0.00569 |  |  | 1.04 |  |  |  |  | 10 |  |
| cs3-lv-cubic | relu | relu-crown-glob@s8 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000343 | 0.00707 |  |  | 1.02 |  |  |  |  | 16 |  |
| cs3-lv-cubic | relu | relu-crown@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000576 | 0.0113 |  |  | 1.15 |  |  |  |  | 5 |  |
| cs3-lv-cubic | relu | relu-crown@s2 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00055 | 0.0107 |  |  | 1.07 |  |  |  |  | 6 |  |
| cs3-lv-cubic | relu | relu-crown@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000608 | 0.0126 |  |  | 1.03 |  |  |  |  | 9 |  |
| cs3-lv-cubic | relu | relu-crown@s8 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000565 | 0.0137 |  |  | 1.02 |  |  |  |  | 15 |  |
| cs3-lv-cubic | relu | relu-ibp-glob@s1 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 0.000107 | 0.00226 |  |  | 1.61 |  |  |  |  | 8 |  |
| cs3-lv-cubic | relu | relu-ibp-glob@s2 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 7.96e-05 | 0.00173 |  |  | 1.61 |  |  |  |  | 12 |  |
| cs3-lv-cubic | relu | relu-ibp-glob@s4 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 0.000107 | 0.00231 |  |  | 1.51 |  |  |  |  | 19 |  |
| cs3-lv-cubic | relu | relu-ibp-glob@s8 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 0.000101 | 0.00222 |  |  | 1.48 |  |  |  |  | 32 |  |
| cs3-lv-cubic | relu | relu-ibp@s1 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 0.000411 | 0.00807 |  |  | 1.49 |  |  |  |  | 7 |  |
| cs3-lv-cubic | relu | relu-ibp@s2 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 0.00036 | 0.00719 |  |  | 1.51 |  |  |  |  | 10 |  |
| cs3-lv-cubic | relu | relu-ibp@s4 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 0.000421 | 0.00872 |  |  | 1.47 |  |  |  |  | 17 |  |
| cs3-lv-cubic | relu | relu-ibp@s8 | 21 | 20 | 0 | 1 | 0 | 0 | 0 | 0.000416 | 0.00974 |  |  | 1.46 |  |  |  |  | 32 |  |
| cs3-lv-cubic | relu | relu-milp@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00614 | 0.136 |  |  | 1.14 |  |  | 2 | 5 | 5 |  |
| cs3-lv-cubic | relu | relu-milp@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00971 | 0.224 |  |  | 1.02 |  |  | 2 | 9 | 9 |  |
| cs3-lv-cubic | relu | relu-star@s1 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.077 | 5.69 |  |  | 1.14 | 84 | 18 |  |  | 5 |  |
| cs3-lv-cubic | relu | relu-star@s4 | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.236 | 6.86 |  |  | 1.01 | 264 | 43 |  |  | 9 |  |
| cs3-lv-pwl | kan | crown | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0092 | 0.205 |  |  | 1.02 |  |  |  |  |  |  |
| cs3-lv-pwl | kan | exact-milp | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0845 | 2.09 |  |  | 1 |  |  | 42 | 240 |  |  |
| cs3-lv-pwl | kan | ibp | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0106 | 0.233 |  |  | 1.09 |  |  |  |  |  |  |
| cs3-lv-pwl | kan | star-approx | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0353 | 0.741 |  |  | 1 | 26 | 1 |  |  |  |  |
| cs3-lv-pwl | kan | star-exact | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 1.84 | 45.5 |  |  | 1 | 2301 | 68 |  |  |  |  |
| cs3-lv-pwl | relu | abcrown | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.261 | 5.12 |  |  |  |  |  |  |  | 17 | 0 |
| cs3-lv-pwl | relu | lirpa-alpha | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.222 | 5.41 |  |  | 1.02 |  |  |  |  |  |  |
| cs3-lv-pwl | relu | lirpa-crown | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.00342 | 0.0806 |  |  | 1.02 |  |  |  |  |  |  |
| cs3-lv-pwl | relu | relu-astar | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0279 | 0.625 |  |  | 1 | 36 |  |  |  | 17 |  |
| cs3-lv-pwl | relu | relu-crown | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.000694 | 0.0144 |  |  | 1.02 |  |  |  |  | 17 |  |
| cs3-lv-pwl | relu | relu-ibp | 21 | 0 | 0 | 21 | 0 | 0 | 0 | 0.000105 | 0.00243 |  |  | 87.7 |  |  |  |  | 175 |  |
| cs3-lv-pwl | relu | relu-milp | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.0219 | 0.544 |  |  | 1 |  |  | 2 | 17 | 17 |  |
| cs3-lv-pwl | relu | relu-star | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0.701 | 16.8 |  |  | 1 | 800 | 68 |  |  | 17 |  |
| cs4-feynman-cubic | kan | crown | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.00857 | 0.348 |  |  | 1.17 |  |  |  |  |  |  |
| cs4-feynman-cubic | kan | ibp | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00971 | 0.391 |  |  | 1.43 |  |  |  |  |  |  |
| cs4-feynman-cubic | kan | pwa-milp-K4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0984 | 5.98 |  |  | 1.01 |  |  | 13 |  |  |  |
| cs4-feynman-cubic | kan | star-approx | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.0273 | 1.06 |  |  | 1.05 | 16 | 1 |  |  |  |  |
| cs4-feynman-cubic | kan | star-hybrid | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.225 | 9.28 |  |  | 1.02 | 182 | 10 |  |  |  |  |
| cs4-feynman-cubic | relu | abcrown@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.182 | 8.6 |  |  |  |  |  |  |  | 7 | 0 |
| cs4-feynman-cubic | relu | abcrown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.228 | 10.3 |  |  |  |  |  |  |  | 18 | 0 |
| cs4-feynman-cubic | relu | lirpa-alpha@s1 | 40 | 32 | 0 | 8 | 0 | 0 | 0 | 0.167 | 8.06 |  |  | 1.74 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | lirpa-alpha@s2 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.183 | 7.44 |  |  | 1.22 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | lirpa-alpha@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.21 | 8.13 |  |  | 1.07 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | lirpa-alpha@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.224 | 8.31 |  |  | 1.02 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | lirpa-crown@s1 | 40 | 30 | 0 | 10 | 0 | 0 | 0 | 0.00341 | 0.143 |  |  | 1.89 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | lirpa-crown@s2 | 40 | 34 | 0 | 6 | 0 | 0 | 0 | 0.00363 | 0.143 |  |  | 1.35 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | lirpa-crown@s4 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.00367 | 0.143 |  |  | 1.18 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | lirpa-crown@s8 | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.00368 | 0.15 |  |  | 1.14 |  |  |  |  |  |  |
| cs4-feynman-cubic | relu | relu-astar@s1 | 40 | 32 | 0 | 8 | 0 | 0 | 0 | 0.013 | 0.524 |  |  | 1.74 | 16 |  |  |  | 7 |  |
| cs4-feynman-cubic | relu | relu-astar@s2 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.019 | 0.765 |  |  | 1.22 | 21 |  |  |  | 10 |  |
| cs4-feynman-cubic | relu | relu-astar@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.034 | 1.36 |  |  | 1.07 | 39 |  |  |  | 18 |  |
| cs4-feynman-cubic | relu | relu-astar@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0646 | 2.57 |  |  | 1.02 | 75 |  |  |  | 36 |  |
| cs4-feynman-cubic | relu | relu-crown-glob@s1 | 40 | 24 | 0 | 16 | 0 | 0 | 0 | 0.000288 | 0.0111 |  |  | 2.52 |  |  |  |  | 8 |  |
| cs4-feynman-cubic | relu | relu-crown-glob@s2 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.000291 | 0.0111 |  |  | 1.67 |  |  |  |  | 11 |  |
| cs4-feynman-cubic | relu | relu-crown-glob@s4 | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.000332 | 0.0129 |  |  | 1.28 |  |  |  |  | 19 |  |
| cs4-feynman-cubic | relu | relu-crown-glob@s8 | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.000469 | 0.0192 |  |  | 1.17 |  |  |  |  | 37 |  |
| cs4-feynman-cubic | relu | relu-crown@s1 | 40 | 30 | 0 | 10 | 0 | 0 | 0 | 0.000529 | 0.0203 |  |  | 1.89 |  |  |  |  | 7 |  |
| cs4-feynman-cubic | relu | relu-crown@s2 | 40 | 34 | 0 | 6 | 0 | 0 | 0 | 0.000501 | 0.0194 |  |  | 1.35 |  |  |  |  | 10 |  |
| cs4-feynman-cubic | relu | relu-crown@s4 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.000611 | 0.0234 |  |  | 1.18 |  |  |  |  | 18 |  |
| cs4-feynman-cubic | relu | relu-crown@s8 | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.00094 | 0.0376 |  |  | 1.14 |  |  |  |  | 36 |  |
| cs4-feynman-cubic | relu | relu-ibp-glob@s1 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000107 | 0.00426 |  |  | 7.96 |  |  |  |  | 12 |  |
| cs4-feynman-cubic | relu | relu-ibp-glob@s2 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 7.96e-05 | 0.00308 |  |  | 8 |  |  |  |  | 21 |  |
| cs4-feynman-cubic | relu | relu-ibp-glob@s4 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.00012 | 0.00496 |  |  | 7.87 |  |  |  |  | 40 |  |
| cs4-feynman-cubic | relu | relu-ibp-glob@s8 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000122 | 0.00589 |  |  | 8.05 |  |  |  |  | 77 |  |
| cs4-feynman-cubic | relu | relu-ibp@s1 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000361 | 0.0142 |  |  | 7.03 |  |  |  |  | 11 |  |
| cs4-feynman-cubic | relu | relu-ibp@s2 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000329 | 0.0128 |  |  | 7.31 |  |  |  |  | 20 |  |
| cs4-feynman-cubic | relu | relu-ibp@s4 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000407 | 0.016 |  |  | 7.67 |  |  |  |  | 39 |  |
| cs4-feynman-cubic | relu | relu-ibp@s8 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000649 | 0.0257 |  |  | 7.98 |  |  |  |  | 77 |  |
| cs4-feynman-cubic | relu | relu-milp@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.00636 | 0.29 |  |  | 1.73 |  |  | 2 | 7 | 7 |  |
| cs4-feynman-cubic | relu | relu-milp@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0129 | 0.698 |  |  | 1.05 |  |  | 2 | 18 | 18 |  |
| cs4-feynman-cubic | relu | relu-star@s1 | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.107 | 5.24 |  |  | 1.73 | 128 | 20 |  |  | 7 |  |
| cs4-feynman-cubic | relu | relu-star@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.961 | 38.9 |  |  | 1.05 | 1118 | 94 |  |  | 18 |  |
| cs4-feynman-pwl | kan | crown | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00595 | 0.234 |  |  | 1.16 |  |  |  |  |  |  |
| cs4-feynman-pwl | kan | exact-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.154 | 6.78 |  |  | 1 |  |  | 404 | 140 |  |  |
| cs4-feynman-pwl | kan | ibp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00679 | 0.278 |  |  | 1.03 |  |  |  |  |  |  |
| cs4-feynman-pwl | kan | star-approx | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0254 | 0.963 |  |  | 1.03 | 16 | 1 |  |  |  |  |
| cs4-feynman-pwl | kan | star-exact | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 1.89 | 78 |  |  | 1 | 2330 | 180 |  |  |  |  |
| cs4-feynman-pwl | relu | abcrown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.286 | 12.6 |  |  |  |  |  |  |  | 32 | 0 |
| cs4-feynman-pwl | relu | lirpa-alpha | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.218 | 9.49 |  |  | 1.09 |  |  |  |  |  |  |
| cs4-feynman-pwl | relu | lirpa-crown | 40 | 31 | 0 | 9 | 0 | 0 | 0 | 0.00326 | 0.138 |  |  | 1.51 |  |  |  |  |  |  |
| cs4-feynman-pwl | relu | relu-astar | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.0521 | 2.11 |  |  | 1.07 | 67 |  |  |  | 32 |  |
| cs4-feynman-pwl | relu | relu-crown | 40 | 31 | 0 | 9 | 0 | 0 | 0 | 0.000393 | 0.0153 |  |  | 1.51 |  |  |  |  | 32 |  |
| cs4-feynman-pwl | relu | relu-ibp | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 9.02e-05 | 0.0036 |  |  | 520 |  |  |  |  | 97 |  |
| cs4-feynman-pwl | relu | relu-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0461 | 2.82 |  |  | 1 |  |  | 2 | 32 | 32 |  |
| cs4-feynman-pwl | relu | relu-star | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 2.82 | 141 |  |  | 1 | 3480 | 180 |  |  | 32 |  |
| cs5-moons-cubic | kan | crown | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0174 | 0.702 | 16.1 | 0.544 | 1.21 |  |  |  |  |  |  |
| cs5-moons-cubic | kan | crown-best | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0234 | 0.948 | 16.1 | 0.542 |  |  |  |  |  |  |  |
| cs5-moons-cubic | kan | crown-elide | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0234 | 0.948 | 16.1 | 0.542 |  |  |  |  |  |  |  |
| cs5-moons-cubic | kan | crown-ibp | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0159 | 0.65 | 16.1 | 0.544 | 1.21 |  |  |  |  |  |  |
| cs5-moons-cubic | kan | ibp | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0165 | 0.683 | 14 | 1.73 | 1.63 |  |  |  |  |  |  |
| cs5-moons-cubic | kan | ibp-elide | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0229 | 0.937 | 14.2 | 1.51 |  |  |  |  |  |  |  |
| cs5-moons-cubic | kan | pwa-milp-K4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.254 | 12.1 | 16.4 | 0.101 |  |  |  | 20 | 40 |  |  |
| cs5-moons-cubic | kan | star-approx | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0405 | 1.58 | 16.3 | 0.217 | 1.1 | 21 | 1 |  |  |  |  |
| cs5-moons-cubic | kan | star-hybrid | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.33 | 20.6 | 16.4 | 0.0579 | 1.04 | 224 | 9 |  |  |  |  |
| cs5-moons-cubic | relu | abcrown@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.13 | 5.91 |  |  |  |  |  |  |  | 8 | 0 |
| cs5-moons-cubic | relu | abcrown@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.13 | 5.49 |  |  |  |  |  |  |  | 20 | 0 |
| cs5-moons-cubic | relu | lirpa-alpha@s1 | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.171 | 7.7 | 11.1 | 6.91 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | lirpa-alpha@s2 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.18 | 7.07 | 14.7 | 2.22 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | lirpa-alpha@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.193 | 7.48 | 16 | 0.65 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | lirpa-alpha@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.21 | 8.21 | 16.3 | 0.203 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | lirpa-crown@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.00358 | 0.145 | 10.6 | 7.18 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | lirpa-crown@s2 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00357 | 0.141 | 14.5 | 2.52 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | lirpa-crown@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00381 | 0.154 | 15.7 | 1.03 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | lirpa-crown@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00519 | 0.198 | 15.8 | 0.636 |  |  |  |  |  |  |  |
| cs5-moons-cubic | relu | relu-astar@s1 | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.014 | 0.572 | 11.1 | 6.9 |  | 17 |  |  |  | 8 |  |
| cs5-moons-cubic | relu | relu-astar@s2 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0191 | 0.883 | 14.7 | 2.22 |  | 23 |  |  |  | 11 |  |
| cs5-moons-cubic | relu | relu-astar@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0346 | 1.56 | 16 | 0.65 |  | 41 |  |  |  | 20 |  |
| cs5-moons-cubic | relu | relu-astar@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0703 | 3.1 | 16.3 | 0.203 |  | 84 |  |  |  | 42 |  |
| cs5-moons-cubic | relu | relu-crown-glob@s1 | 40 | 18 | 0 | 22 | 0 | 0 | 0 | 0.000215 | 0.00827 | -2.09 | 19.4 |  |  |  |  |  | 10 |  |
| cs5-moons-cubic | relu | relu-crown-glob@s2 | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.000232 | 0.00984 | 8.18 | 8.95 |  |  |  |  |  | 14 |  |
| cs5-moons-cubic | relu | relu-crown-glob@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.000365 | 0.0162 | 13.9 | 3 |  |  |  |  |  | 22 |  |
| cs5-moons-cubic | relu | relu-crown-glob@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.000929 | 0.0377 | 15.3 | 1.22 |  |  |  |  |  | 43 |  |
| cs5-moons-cubic | relu | relu-crown@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.000522 | 0.0198 | 10.6 | 7.18 |  |  |  |  |  | 8 |  |
| cs5-moons-cubic | relu | relu-crown@s2 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00055 | 0.0219 | 14.5 | 2.52 |  |  |  |  |  | 11 |  |
| cs5-moons-cubic | relu | relu-crown@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.000764 | 0.0333 | 15.7 | 1.03 |  |  |  |  |  | 20 |  |
| cs5-moons-cubic | relu | relu-crown@s8 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.00223 | 0.0946 | 15.8 | 0.636 |  |  |  |  |  | 42 |  |
| cs5-moons-cubic | relu | relu-ibp-glob@s1 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 6.27e-05 | 0.00249 | -109 | 129 |  |  |  |  |  | 16 |  |
| cs5-moons-cubic | relu | relu-ibp-glob@s2 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 7.22e-05 | 0.00303 | -104 | 125 |  |  |  |  |  | 28 |  |
| cs5-moons-cubic | relu | relu-ibp-glob@s4 | 40 | 1 | 0 | 39 | 0 | 0 | 0 | 0.000105 | 0.00526 | -102 | 124 |  |  |  |  |  | 54 |  |
| cs5-moons-cubic | relu | relu-ibp-glob@s8 | 40 | 3 | 0 | 37 | 0 | 0 | 0 | 0.000217 | 0.00991 | -102 | 124 |  |  |  |  |  | 103 |  |
| cs5-moons-cubic | relu | relu-ibp@s1 | 40 | 1 | 0 | 39 | 0 | 0 | 0 | 0.000384 | 0.0146 | -72.2 | 89.9 |  |  |  |  |  | 12 |  |
| cs5-moons-cubic | relu | relu-ibp@s2 | 40 | 4 | 0 | 36 | 0 | 0 | 0 | 0.000406 | 0.0162 | -88.1 | 108 |  |  |  |  |  | 26 |  |
| cs5-moons-cubic | relu | relu-ibp@s4 | 40 | 4 | 0 | 36 | 0 | 0 | 0 | 0.000564 | 0.0248 | -96.3 | 118 |  |  |  |  |  | 52 |  |
| cs5-moons-cubic | relu | relu-ibp@s8 | 40 | 3 | 0 | 37 | 0 | 0 | 0 | 0.00153 | 0.0676 | -100 | 122 |  |  |  |  |  | 102 |  |
| cs5-moons-cubic | relu | relu-milp@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.00492 | 0.251 | 11.4 | 6.48 |  |  |  | 1 | 8 | 8 |  |
| cs5-moons-cubic | relu | relu-milp@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0145 | 0.829 | 16.1 | 0.52 |  |  |  | 1 | 20 | 20 |  |
| cs5-moons-cubic | relu | relu-star@s1 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.187 | 20.7 | 11.4 | 6.48 |  | 205 | 47 |  |  | 8 |  |
| cs5-moons-cubic | relu | relu-star@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 1.54 | 170 | 16.1 | 0.52 |  | 1704 | 156 |  |  | 20 |  |
| cs5-moons-pwl | kan | crown | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00728 | 0.317 | 9.06 | 1.94 | 1.54 |  |  |  |  |  |  |
| cs5-moons-pwl | kan | crown-best | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00938 | 0.413 | 9.06 | 1.88 |  |  |  |  |  |  |  |
| cs5-moons-pwl | kan | crown-elide | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00938 | 0.413 | 9.06 | 1.88 |  |  |  |  |  |  |  |
| cs5-moons-pwl | kan | crown-ibp | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00608 | 0.28 | 9.06 | 1.94 | 1.54 |  |  |  |  |  |  |
| cs5-moons-pwl | kan | exact-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0177 | 1.61 | 10.4 | 0.00326 |  |  |  | 6 | 120 |  |  |
| cs5-moons-pwl | kan | ibp | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00644 | 0.298 | 7.25 | 3.87 | 2.41 |  |  |  |  |  |  |
| cs5-moons-pwl | kan | ibp-elide | 40 | 35 | 0 | 5 | 0 | 0 | 0 | 0.00919 | 0.399 | 7.28 | 3.69 |  |  |  |  |  |  |  |
| cs5-moons-pwl | kan | star-approx | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.026 | 1.11 | 9.21 | 1.07 | 1.42 | 21 | 1 |  |  |  |  |
| cs5-moons-pwl | kan | star-exact | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.31 | 23.8 | 10.4 | 0.00326 | 1 | 380 | 14 |  |  |  |  |
| cs5-moons-pwl | relu | abcrown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.129 | 5.8 |  |  |  |  |  |  |  | 8 | 0 |
| cs5-moons-pwl | relu | lirpa-alpha | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.186 | 8.18 | 9.5 | 0.701 |  |  |  |  |  |  |  |
| cs5-moons-pwl | relu | lirpa-crown | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.00308 | 0.134 | 8.08 | 2.73 |  |  |  |  |  |  |  |
| cs5-moons-pwl | relu | relu-astar | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.0119 | 0.6 | 9.56 | 0.628 |  | 16 |  |  |  | 8 |  |
| cs5-moons-pwl | relu | relu-crown | 40 | 33 | 0 | 7 | 0 | 0 | 0 | 0.000228 | 0.00957 | 8.08 | 2.73 |  |  |  |  |  | 8 |  |
| cs5-moons-pwl | relu | relu-ibp | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 5.14e-05 | 0.00208 | -1.47e+03 | 1.49e+03 |  |  |  |  |  | 63 |  |
| cs5-moons-pwl | relu | relu-milp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00601 | 0.603 | 10.4 | 0.00326 |  |  |  | 1 | 8 | 8 |  |
| cs5-moons-pwl | relu | relu-star | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0691 | 7.98 | 10.4 | 0.00326 |  | 78 | 14 |  |  | 8 |  |
| cs5b-tab4-cubic | kan | crown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0208 | 0.831 | 18 | 0.0722 | 1.06 |  |  |  |  |  |  |
| cs5b-tab4-cubic | kan | crown-best | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0284 | 1.14 | 18 | 0.0678 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | kan | crown-elide | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0284 | 1.14 | 18 | 0.0678 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | kan | crown-ibp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.019 | 0.765 | 18 | 0.0722 | 1.06 |  |  |  |  |  |  |
| cs5b-tab4-cubic | kan | ibp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0185 | 0.749 | 16.7 | 1.2 | 1.94 |  |  |  |  |  |  |
| cs5b-tab4-cubic | kan | ibp-elide | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0262 | 1.05 | 16.7 | 0.916 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | kan | pwa-milp-K4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 2.08 | 82 | 18.1 | 0.00779 |  |  |  | 906 | 40 |  |  |
| cs5b-tab4-cubic | kan | star-approx | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0455 | 1.76 | 18 | 0.0469 | 1.04 | 22 | 1 |  |  |  |  |
| cs5b-tab4-cubic | kan | star-hybrid | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0734 | 4.34 | 18.1 | 0.044 | 1.04 | 50 | 2 |  |  |  |  |
| cs5b-tab4-cubic | relu | abcrown@s1 | 40 | 29 | 0 | 11 | 0 | 0 | 0 | 0.133 | 4.45 |  |  |  |  |  |  |  | 4 | 0 |
| cs5b-tab4-cubic | relu | abcrown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.146 | 5.9 |  |  |  |  |  |  |  | 5 | 0 |
| cs5b-tab4-cubic | relu | lirpa-alpha@s1 | 40 | 28 | 0 | 12 | 0 | 0 | 0 | 0.184 | 8.16 | 5.04 | 11.6 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | lirpa-alpha@s2 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.182 | 7.12 | 14.2 | 3.55 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | lirpa-alpha@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.176 | 7.01 | 17.1 | 1 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | lirpa-alpha@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.198 | 7.93 | 17.8 | 0.242 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | lirpa-crown@s1 | 40 | 25 | 0 | 15 | 0 | 0 | 0 | 0.00334 | 0.143 | 4.2 | 12.4 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | lirpa-crown@s2 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.00353 | 0.139 | 13.7 | 3.77 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | lirpa-crown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00368 | 0.146 | 17 | 1.05 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | lirpa-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00455 | 0.179 | 17.7 | 0.304 |  |  |  |  |  |  |  |
| cs5b-tab4-cubic | relu | relu-astar@s1 | 40 | 28 | 0 | 12 | 0 | 0 | 0 | 0.00995 | 0.398 | 5.04 | 11.5 |  | 10 |  |  |  | 4 |  |
| cs5b-tab4-cubic | relu | relu-astar@s2 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.00927 | 0.397 | 14.2 | 3.55 |  | 10 |  |  |  | 4 |  |
| cs5b-tab4-cubic | relu | relu-astar@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.012 | 0.521 | 17.1 | 1 |  | 12 |  |  |  | 5 |  |
| cs5b-tab4-cubic | relu | relu-astar@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0186 | 0.905 | 17.8 | 0.242 |  | 18 |  |  |  | 8 |  |
| cs5b-tab4-cubic | relu | relu-crown-glob@s1 | 40 | 6 | 0 | 34 | 0 | 0 | 0 | 0.000211 | 0.00811 | -9.16 | 27.2 |  |  |  |  |  | 8 |  |
| cs5b-tab4-cubic | relu | relu-crown-glob@s2 | 40 | 29 | 0 | 11 | 0 | 0 | 0 | 0.000222 | 0.00869 | 4.05 | 11.8 |  |  |  |  |  | 8 |  |
| cs5b-tab4-cubic | relu | relu-crown-glob@s4 | 40 | 39 | 0 | 1 | 0 | 0 | 0 | 0.000279 | 0.0111 | 14 | 3.68 |  |  |  |  |  | 7 |  |
| cs5b-tab4-cubic | relu | relu-crown-glob@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000532 | 0.0223 | 17 | 1 |  |  |  |  |  | 10 |  |
| cs5b-tab4-cubic | relu | relu-crown@s1 | 40 | 25 | 0 | 15 | 0 | 0 | 0 | 0.000505 | 0.0188 | 4.2 | 12.4 |  |  |  |  |  | 4 |  |
| cs5b-tab4-cubic | relu | relu-crown@s2 | 40 | 38 | 0 | 2 | 0 | 0 | 0 | 0.000523 | 0.0201 | 13.7 | 3.77 |  |  |  |  |  | 4 |  |
| cs5b-tab4-cubic | relu | relu-crown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.000673 | 0.0271 | 17 | 1.05 |  |  |  |  |  | 5 |  |
| cs5b-tab4-cubic | relu | relu-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00141 | 0.0578 | 17.7 | 0.304 |  |  |  |  |  | 8 |  |
| cs5b-tab4-cubic | relu | relu-ibp-glob@s1 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 6.36e-05 | 0.00252 | -122 | 142 |  |  |  |  |  | 9 |  |
| cs5b-tab4-cubic | relu | relu-ibp-glob@s2 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 7.86e-05 | 0.00345 | -69.2 | 87.5 |  |  |  |  |  | 10 |  |
| cs5b-tab4-cubic | relu | relu-ibp-glob@s4 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000121 | 0.00581 | -37.3 | 52.6 |  |  |  |  |  | 12 |  |
| cs5b-tab4-cubic | relu | relu-ibp-glob@s8 | 40 | 2 | 0 | 38 | 0 | 0 | 0 | 0.00032 | 0.0137 | -27.8 | 42.2 |  |  |  |  |  | 19 |  |
| cs5b-tab4-cubic | relu | relu-ibp@s1 | 40 | 0 | 0 | 40 | 0 | 0 | 0 | 0.000376 | 0.0142 | -58.4 | 77.1 |  |  |  |  |  | 6 |  |
| cs5b-tab4-cubic | relu | relu-ibp@s2 | 40 | 1 | 0 | 39 | 0 | 0 | 0 | 0.000395 | 0.0152 | -33.8 | 50.5 |  |  |  |  |  | 6 |  |
| cs5b-tab4-cubic | relu | relu-ibp@s4 | 40 | 3 | 0 | 37 | 0 | 0 | 0 | 0.000529 | 0.0213 | -25.4 | 40.2 |  |  |  |  |  | 9 |  |
| cs5b-tab4-cubic | relu | relu-ibp@s8 | 40 | 5 | 0 | 35 | 0 | 0 | 0 | 0.00115 | 0.0468 | -24.5 | 39.2 |  |  |  |  |  | 18 |  |
| cs5b-tab4-cubic | relu | relu-milp@s1 | 40 | 29 | 0 | 11 | 0 | 0 | 0 | 0.0076 | 0.333 | 5.26 | 11.3 |  |  |  | 2 | 4 | 4 |  |
| cs5b-tab4-cubic | relu | relu-milp@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.02 | 0.841 | 17.1 | 0.929 |  |  |  | 2 | 5 | 5 |  |
| cs5b-tab4-cubic | relu | relu-star@s1 | 40 | 29 | 0 | 11 | 0 | 0 | 0 | 0.0597 | 4.55 | 5.26 | 11.3 |  | 62 | 16 |  |  | 4 |  |
| cs5b-tab4-cubic | relu | relu-star@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0678 | 11.5 | 17.1 | 0.929 |  | 74 | 16 |  |  | 5 |  |
| cs5b-tab4-pwl | kan | crown | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.00371 | 0.164 | 9.37 | 0.135 | 1.14 |  |  |  |  |  |  |
| cs5b-tab4-pwl | kan | crown-best | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.00619 | 0.263 | 9.38 | 0.128 |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | kan | crown-elide | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.00619 | 0.262 | 9.38 | 0.128 |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | kan | crown-ibp | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.00287 | 0.123 | 9.37 | 0.135 | 1.14 |  |  |  |  |  |  |
| cs5b-tab4-pwl | kan | exact-milp | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.006 | 0.386 | 9.63 | 5.33e-15 |  |  |  | 2 | 120 |  |  |
| cs5b-tab4-pwl | kan | ibp | 40 | 37 | 1 | 2 | 0 | 0 | 0 | 0.00296 | 0.132 | 7.73 | 1.25 | 2.03 |  |  |  |  |  |  |
| cs5b-tab4-pwl | kan | ibp-elide | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.0054 | 0.233 | 8.03 | 1.11 |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | kan | star-approx | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.023 | 0.911 | 9.42 | 0.11 | 1.11 | 22 | 1 |  |  |  |  |
| cs5b-tab4-pwl | kan | star-exact | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.0514 | 4.03 | 9.63 | 2.66e-15 | 1.01 | 56 | 3 |  |  |  |  |
| cs5b-tab4-pwl | relu | abcrown | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.133 | 5.35 |  |  |  |  |  |  |  | 2 | 0 |
| cs5b-tab4-pwl | relu | lirpa-alpha | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.17 | 6.98 | 9.49 | 0.0138 |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | relu | lirpa-crown | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.0032 | 0.131 | 9.21 | 0.0618 |  |  |  |  |  |  |  |
| cs5b-tab4-pwl | relu | relu-astar | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.00565 | 0.229 | 9.5 | 0.0134 |  | 6 |  |  |  | 2 |  |
| cs5b-tab4-pwl | relu | relu-crown | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.000201 | 0.00787 | 9.21 | 0.0618 |  |  |  |  |  | 2 |  |
| cs5b-tab4-pwl | relu | relu-ibp | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 5.5e-05 | 0.0022 | -220 | 227 |  |  |  |  |  | 11 |  |
| cs5b-tab4-pwl | relu | relu-milp | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.00691 | 0.296 | 9.63 | 2.17e-13 |  |  |  | 2 | 2 | 2 |  |
| cs5b-tab4-pwl | relu | relu-star | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.0106 | 0.811 | 9.63 | 1.95e-14 |  | 12 | 3 |  |  | 2 |  |
| drybean-cubic | kan | crown | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.0576 | 2.36 | 7.92 | 0.128 | 1.73 |  |  |  |  |  |  |
| drybean-cubic | kan | crown-best | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.0729 | 2.96 | 8.05 | 0.062 |  |  |  |  |  |  |  |
| drybean-cubic | kan | crown-elide | 40 | 39 | 1 | 0 | 0 | 0 | 0 | 0.0729 | 2.96 | 8.05 | 0.062 |  |  |  |  |  |  |  |
| drybean-cubic | kan | crown-ibp | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.0549 | 2.25 | 7.92 | 0.128 | 1.73 |  |  |  |  |  |  |
| drybean-cubic | kan | ibp | 40 | 35 | 1 | 4 | 0 | 0 | 0 | 0.0564 | 2.28 | 6.78 | 1.21 | 2.85 |  |  |  |  |  |  |
| drybean-cubic | kan | ibp-elide | 40 | 37 | 1 | 2 | 0 | 0 | 0 | 0.071 | 2.87 | 7.58 | 0.76 |  |  |  |  |  |  |  |
| drybean-cubic | kan | pwa-milp-K4 | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 38.2 | 1.56e+03 | 7.84 | 0.319 |  |  |  | 5992 | 88 |  |  |
| drybean-cubic | kan | star-approx | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.131 | 5.41 | 8.15 | 0.107 | 1.69 | 50 | 1 |  |  |  |  |
| drybean-cubic | kan | star-hybrid | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.322 | 61.3 | 8.18 | 0.0794 | 1.63 | 140 | 4 |  |  |  |  |
| drybean-cubic | relu | abcrown@s1 | 40 | 12 | 1 | 27 | 0 | 0 | 0 | 0.0345 | 9.16 |  |  |  |  |  |  |  | 18 | 0 |
| drybean-cubic | relu | abcrown@s4 | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.601 | 23.2 |  |  |  |  |  |  |  | 16 | 0 |
| drybean-cubic | relu | lirpa-alpha@s1 | 40 | 6 | 1 | 33 | 0 | 0 | 0 | 0.222 | 9.76 | -7.52 | 13.7 |  |  |  |  |  |  |  |
| drybean-cubic | relu | lirpa-alpha@s2 | 40 | 30 | 1 | 9 | 0 | 0 | 0 | 0.24 | 9.64 | 2.99 | 3.54 |  |  |  |  |  |  |  |
| drybean-cubic | relu | lirpa-alpha@s4 | 40 | 37 | 1 | 2 | 0 | 0 | 0 | 0.296 | 11.6 | 7.33 | 0.968 |  |  |  |  |  |  |  |
| drybean-cubic | relu | lirpa-alpha@s8 | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.456 | 18.8 | 8 | 0.302 |  |  |  |  |  |  |  |
| drybean-cubic | relu | lirpa-crown@s1 | 40 | 4 | 1 | 35 | 0 | 0 | 0 | 0.00399 | 0.167 | -12.2 | 19.8 |  |  |  |  |  |  |  |
| drybean-cubic | relu | lirpa-crown@s2 | 40 | 25 | 1 | 14 | 0 | 0 | 0 | 0.00542 | 0.224 | 1.7 | 4.53 |  |  |  |  |  |  |  |
| drybean-cubic | relu | lirpa-crown@s4 | 40 | 36 | 1 | 3 | 0 | 0 | 0 | 0.0091 | 0.392 | 6.88 | 1.27 |  |  |  |  |  |  |  |
| drybean-cubic | relu | lirpa-crown@s8 | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.0268 | 1.06 | 7.58 | 0.355 |  |  |  |  |  |  |  |
| drybean-cubic | relu | relu-astar@s1 | 40 | 6 | 1 | 33 | 0 | 0 | 0 | 0.0411 | 1.62 | -6.9 | 13.3 |  | 42 |  |  |  | 18 |  |
| drybean-cubic | relu | relu-astar@s2 | 40 | 30 | 1 | 9 | 0 | 0 | 0 | 0.0375 | 1.46 | 3.05 | 3.49 |  | 36 |  |  |  | 15 |  |
| drybean-cubic | relu | relu-astar@s4 | 40 | 37 | 1 | 2 | 0 | 0 | 0 | 0.0446 | 1.84 | 7.33 | 0.966 |  | 38 |  |  |  | 16 |  |
| drybean-cubic | relu | relu-astar@s8 | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.0728 | 3.12 | 8.01 | 0.302 |  | 54 |  |  |  | 24 |  |
| drybean-cubic | relu | relu-crown-glob@s1 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.000677 | 0.0294 | -137 | 143 |  |  |  |  |  | 53 |  |
| drybean-cubic | relu | relu-crown-glob@s2 | 40 | 2 | 1 | 37 | 0 | 0 | 0 | 0.00165 | 0.0874 | -26.7 | 31.3 |  |  |  |  |  | 46 |  |
| drybean-cubic | relu | relu-crown-glob@s4 | 40 | 18 | 1 | 21 | 0 | 0 | 0 | 0.00409 | 0.182 | -0.828 | 7.26 |  |  |  |  |  | 38 |  |
| drybean-cubic | relu | relu-crown-glob@s8 | 40 | 35 | 1 | 4 | 0 | 0 | 0 | 0.0185 | 0.744 | 5.44 | 1.96 |  |  |  |  |  | 36 |  |
| drybean-cubic | relu | relu-crown@s1 | 40 | 4 | 1 | 35 | 0 | 0 | 0 | 0.00106 | 0.0406 | -12.2 | 19.8 |  |  |  |  |  | 18 |  |
| drybean-cubic | relu | relu-crown@s2 | 40 | 25 | 1 | 14 | 0 | 0 | 0 | 0.00264 | 0.121 | 1.7 | 4.53 |  |  |  |  |  | 15 |  |
| drybean-cubic | relu | relu-crown@s4 | 40 | 36 | 1 | 3 | 0 | 0 | 0 | 0.00878 | 0.402 | 6.88 | 1.27 |  |  |  |  |  | 16 |  |
| drybean-cubic | relu | relu-crown@s8 | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 0.0334 | 1.37 | 7.58 | 0.355 |  |  |  |  |  | 24 |  |
| drybean-cubic | relu | relu-ibp-glob@s1 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.000644 | 0.0387 | -895 | 905 |  |  |  |  |  | 58 |  |
| drybean-cubic | relu | relu-ibp-glob@s2 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.000988 | 0.0635 | -550 | 556 |  |  |  |  |  | 60 |  |
| drybean-cubic | relu | relu-ibp-glob@s4 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.00137 | 0.0612 | -355 | 359 |  |  |  |  |  | 70 |  |
| drybean-cubic | relu | relu-ibp-glob@s8 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.00451 | 0.197 | -270 | 279 |  |  |  |  |  | 108 |  |
| drybean-cubic | relu | relu-ibp@s1 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.000844 | 0.0319 | -371 | 380 |  |  |  |  |  | 25 |  |
| drybean-cubic | relu | relu-ibp@s2 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.00219 | 0.102 | -267 | 276 |  |  |  |  |  | 30 |  |
| drybean-cubic | relu | relu-ibp@s4 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.00611 | 0.264 | -229 | 237 |  |  |  |  |  | 50 |  |
| drybean-cubic | relu | relu-ibp@s8 | 40 | 0 | 1 | 39 | 0 | 0 | 0 | 0.0212 | 0.873 | -232 | 240 |  |  |  |  |  | 96 |  |
| drybean-cubic | relu | relu-milp@s1 | 40 | 12 | 1 | 27 | 0 | 0 | 0 | 0.431 | 23.7 | -4.62 | 9.46 |  |  |  | 6 | 18 | 18 |  |
| drybean-cubic | relu | relu-milp@s4 | 40 | 38 | 1 | 1 | 0 | 0 | 0 | 1.69 | 91 | 7.42 | 0.902 |  |  |  | 6 | 16 | 16 |  |
| drybean-cubic | relu | relu-star@s1 | 40 | 6 | 1 | 18 | 15 | 0 | 0 | 50.4 | 1.76e+03 | -4.43 | 9.44 |  | 49866 | 3456 |  |  | 18 |  |
| drybean-cubic | relu | relu-star@s4 | 40 | 26 | 1 | 1 | 12 | 0 | 0 | 21.9 | 1.14e+03 | 7.42 | 0.871 |  | 17442 | 1180 |  |  | 16 |  |
| drybean-pwl | kan | crown | 40 | 31 | 2 | 7 | 0 | 0 | 0 | 0.00971 | 0.422 | 2.83 | 0.889 | 1.96 |  |  |  |  |  |  |
| drybean-pwl | kan | crown-best | 40 | 35 | 2 | 3 | 0 | 0 | 0 | 0.0163 | 0.698 | 2.98 | 0.673 |  |  |  |  |  |  |  |
| drybean-pwl | kan | crown-elide | 40 | 35 | 2 | 3 | 0 | 0 | 0 | 0.0163 | 0.698 | 2.98 | 0.673 |  |  |  |  |  |  |  |
| drybean-pwl | kan | crown-ibp | 40 | 31 | 2 | 7 | 0 | 0 | 0 | 0.00828 | 0.355 | 2.83 | 0.889 | 1.96 |  |  |  |  |  |  |
| drybean-pwl | kan | exact-milp | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.118 | 9.2 | 4.48 | 0.00412 |  |  |  | 27 | 264 |  |  |
| drybean-pwl | kan | ibp | 40 | 27 | 2 | 11 | 0 | 0 | 0 | 0.00868 | 0.365 | 1.82 | 2.45 | 2.59 |  |  |  |  |  |  |
| drybean-pwl | kan | ibp-elide | 40 | 33 | 2 | 5 | 0 | 0 | 0 | 0.0139 | 0.618 | 3.47 | 1.08 |  |  |  |  |  |  |  |
| drybean-pwl | kan | star-approx | 40 | 35 | 2 | 3 | 0 | 0 | 0 | 0.06 | 2.57 | 3.8 | 0.595 | 1.82 | 50 | 1 |  |  |  |  |
| drybean-pwl | kan | star-exact | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.362 | 44 | 4.48 | 0.00412 | 1.53 | 418 | 12 |  |  |  |  |
| drybean-pwl | relu | abcrown | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.18 | 7.46 |  |  |  |  |  |  |  | 4 | 0 |
| drybean-pwl | relu | lirpa-alpha | 40 | 37 | 2 | 1 | 0 | 0 | 0 | 0.213 | 9.26 | 3.94 | 0.182 |  |  |  |  |  |  |  |
| drybean-pwl | relu | lirpa-crown | 40 | 29 | 2 | 9 | 0 | 0 | 0 | 0.00344 | 0.144 | 2.98 | 0.736 |  |  |  |  |  |  |  |
| drybean-pwl | relu | relu-astar | 40 | 37 | 2 | 1 | 0 | 0 | 0 | 0.0145 | 0.616 | 4.08 | 0.177 |  | 14 |  |  |  | 4 |  |
| drybean-pwl | relu | relu-crown | 40 | 29 | 2 | 9 | 0 | 0 | 0 | 0.000394 | 0.0166 | 2.98 | 0.736 |  |  |  |  |  | 4 |  |
| drybean-pwl | relu | relu-ibp | 40 | 0 | 2 | 38 | 0 | 0 | 0 | 9.41e-05 | 0.0041 | -1.95e+03 | 1.96e+03 |  |  |  |  |  | 43 |  |
| drybean-pwl | relu | relu-milp | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.105 | 5.5 | 4.48 | 0.00412 |  |  |  | 6 | 4 | 4 |  |
| drybean-pwl | relu | relu-star | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.0995 | 15.6 | 4.48 | 0.00412 |  | 110 | 12 |  |  | 4 |  |
| e1-annulus-cubic | kan | crown | 40 | 28 | 10 | 2 | 0 | 0 | 0 | 0.0142 | 0.572 | 11.6 | 5.28 | 1.43 |  |  |  |  |  |  |
| e1-annulus-cubic | kan | crown-best | 40 | 28 | 10 | 2 | 0 | 0 | 0 | 0.019 | 0.763 | 11.7 | 5.16 |  |  |  |  |  |  |  |
| e1-annulus-cubic | kan | crown-elide | 40 | 28 | 10 | 2 | 0 | 0 | 0 | 0.019 | 0.763 | 11.7 | 5.16 |  |  |  |  |  |  |  |
| e1-annulus-cubic | kan | crown-ibp | 40 | 28 | 10 | 2 | 0 | 0 | 0 | 0.0132 | 0.516 | 11.6 | 5.28 | 1.43 |  |  |  |  |  |  |
| e1-annulus-cubic | kan | ibp | 40 | 26 | 10 | 4 | 0 | 0 | 0 | 0.0133 | 0.535 | 11.8 | 5.44 | 1.37 |  |  |  |  |  |  |
| e1-annulus-cubic | kan | ibp-elide | 40 | 26 | 10 | 4 | 0 | 0 | 0 | 0.0177 | 0.725 | 11.9 | 5.44 |  |  |  |  |  |  |  |
| e1-annulus-cubic | kan | pwa-milp-K4 | 40 | 30 | 10 | 0 | 0 | 0 | 0 | 0.119 | 6.28 | 15.4 | 0.826 |  |  |  | 8 | 32 |  |  |
| e1-annulus-cubic | kan | star-approx | 40 | 29 | 10 | 1 | 0 | 0 | 0 | 0.0328 | 1.28 | 14.2 | 2.26 | 1.17 | 17 | 1 |  |  |  |  |
| e1-annulus-cubic | kan | star-hybrid | 40 | 30 | 10 | 0 | 0 | 0 | 0 | 0.768 | 53 | 17.4 | 0.347 | 1.05 | 548 | 27 |  |  |  |  |
| e1-annulus-cubic | relu | abcrown@s1 | 40 | 15 | 10 | 15 | 0 | 0 | 0 | 0.0218 | 8.59 |  |  |  |  |  |  |  | 16 | 0 |
| e1-annulus-cubic | relu | abcrown@s4 | 40 | 29 | 10 | 1 | 0 | 0 | 0 | 0.135 | 6.87 |  |  |  |  |  |  |  | 40 | 0 |
| e1-annulus-cubic | relu | lirpa-alpha@s1 | 40 | 11 | 10 | 19 | 0 | 0 | 0 | 0.209 | 8.13 | -21.6 | 40.1 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | lirpa-alpha@s2 | 40 | 22 | 10 | 8 | 0 | 0 | 0 | 0.21 | 8.24 | 5.25 | 13.9 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | lirpa-alpha@s4 | 40 | 26 | 10 | 4 | 0 | 0 | 0 | 0.217 | 8.28 | 10.1 | 5.15 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | lirpa-alpha@s8 | 40 | 27 | 10 | 3 | 0 | 0 | 0 | 0.236 | 9.14 | 12.3 | 3.03 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | lirpa-crown@s1 | 40 | 9 | 10 | 21 | 0 | 0 | 0 | 0.00352 | 0.141 | -30.6 | 47.5 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | lirpa-crown@s2 | 40 | 19 | 10 | 11 | 0 | 0 | 0 | 0.00359 | 0.145 | -0.131 | 16.5 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | lirpa-crown@s4 | 40 | 24 | 10 | 6 | 0 | 0 | 0 | 0.00406 | 0.162 | 6.43 | 10 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | lirpa-crown@s8 | 40 | 25 | 10 | 5 | 0 | 0 | 0 | 0.00576 | 0.249 | 10 | 8.15 |  |  |  |  |  |  |  |
| e1-annulus-cubic | relu | relu-astar@s1 | 40 | 11 | 10 | 19 | 0 | 0 | 0 | 0.03 | 1.18 | -21.4 | 39.9 |  | 33 |  |  |  | 16 |  |
| e1-annulus-cubic | relu | relu-astar@s2 | 40 | 22 | 10 | 8 | 0 | 0 | 0 | 0.0389 | 1.86 | 5.26 | 13.4 |  | 45 |  |  |  | 22 |  |
| e1-annulus-cubic | relu | relu-astar@s4 | 40 | 26 | 10 | 4 | 0 | 0 | 0 | 0.0704 | 3.53 | 10.1 | 4.95 |  | 81 |  |  |  | 40 |  |
| e1-annulus-cubic | relu | relu-astar@s8 | 40 | 27 | 10 | 3 | 0 | 0 | 0 | 0.137 | 7.01 | 12.4 | 2.93 |  | 156 |  |  |  | 78 |  |
| e1-annulus-cubic | relu | relu-crown-glob@s1 | 40 | 1 | 10 | 29 | 0 | 0 | 0 | 0.000219 | 0.00916 | -64.7 | 75 |  |  |  |  |  | 19 |  |
| e1-annulus-cubic | relu | relu-crown-glob@s2 | 40 | 15 | 10 | 15 | 0 | 0 | 0 | 0.000274 | 0.0114 | -16.9 | 33.4 |  |  |  |  |  | 26 |  |
| e1-annulus-cubic | relu | relu-crown-glob@s4 | 40 | 21 | 10 | 9 | 0 | 0 | 0 | 0.000537 | 0.0284 | 2.42 | 13.8 |  |  |  |  |  | 44 |  |
| e1-annulus-cubic | relu | relu-crown-glob@s8 | 40 | 22 | 10 | 8 | 0 | 0 | 0 | 0.00194 | 0.0849 | 8.55 | 9.45 |  |  |  |  |  | 78 |  |
| e1-annulus-cubic | relu | relu-crown@s1 | 40 | 9 | 10 | 21 | 0 | 0 | 0 | 0.000525 | 0.0207 | -30.2 | 47.5 |  |  |  |  |  | 16 |  |
| e1-annulus-cubic | relu | relu-crown@s2 | 40 | 19 | 10 | 11 | 0 | 0 | 0 | 0.000586 | 0.0248 | -0.131 | 16.5 |  |  |  |  |  | 22 |  |
| e1-annulus-cubic | relu | relu-crown@s4 | 40 | 24 | 10 | 6 | 0 | 0 | 0 | 0.00108 | 0.0464 | 6.43 | 10 |  |  |  |  |  | 40 |  |
| e1-annulus-cubic | relu | relu-crown@s8 | 40 | 25 | 10 | 5 | 0 | 0 | 0 | 0.00343 | 0.18 | 10 | 8.15 |  |  |  |  |  | 78 |  |
| e1-annulus-cubic | relu | relu-ibp-glob@s1 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 5.46e-05 | 0.00227 | -538 | 539 |  |  |  |  |  | 28 |  |
| e1-annulus-cubic | relu | relu-ibp-glob@s2 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 7.17e-05 | 0.00299 | -572 | 588 |  |  |  |  |  | 52 |  |
| e1-annulus-cubic | relu | relu-ibp-glob@s4 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 9.78e-05 | 0.0049 | -554 | 570 |  |  |  |  |  | 99 |  |
| e1-annulus-cubic | relu | relu-ibp-glob@s8 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 0.000195 | 0.00901 | -550 | 567 |  |  |  |  |  | 193 |  |
| e1-annulus-cubic | relu | relu-ibp@s1 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 0.000386 | 0.0152 | -495 | 489 |  |  |  |  |  | 26 |  |
| e1-annulus-cubic | relu | relu-ibp@s2 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 0.000418 | 0.0178 | -526 | 543 |  |  |  |  |  | 49 |  |
| e1-annulus-cubic | relu | relu-ibp@s4 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 0.000769 | 0.0334 | -540 | 556 |  |  |  |  |  | 98 |  |
| e1-annulus-cubic | relu | relu-ibp@s8 | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 0.00241 | 0.113 | -546 | 563 |  |  |  |  |  | 192 |  |
| e1-annulus-cubic | relu | relu-milp@s1 | 40 | 16 | 10 | 14 | 0 | 0 | 0 | 0.0127 | 1.03 | -10.7 | 22 |  |  |  | 1 | 16 | 16 |  |
| e1-annulus-cubic | relu | relu-milp@s4 | 40 | 29 | 10 | 1 | 0 | 0 | 0 | 0.0534 | 11 | 16.2 | 1.73 |  |  |  | 1 | 40 | 40 |  |
| e1-annulus-cubic | relu | relu-star@s1 | 40 | 16 | 10 | 14 | 0 | 0 | 0 | 2.99 | 294 | -10.7 | 22 |  | 3428 | 608 |  |  | 16 |  |
| e1-annulus-cubic | relu | relu-star@s4 | 40 | 27 | 4 | 1 | 8 | 0 | 0 | 9.16 | 877 | 19.6 | 1.73 |  | 10523 | 386 |  |  | 40 |  |
| e1-annulus-pwl | kan | crown | 40 | 20 | 10 | 10 | 0 | 0 | 0 | 0.00723 | 0.275 | -0.627 | 7.11 | 1.94 |  |  |  |  |  |  |
| e1-annulus-pwl | kan | crown-best | 40 | 20 | 10 | 10 | 0 | 0 | 0 | 0.00962 | 0.363 | -0.627 | 7.11 |  |  |  |  |  |  |  |
| e1-annulus-pwl | kan | crown-elide | 40 | 20 | 10 | 10 | 0 | 0 | 0 | 0.00962 | 0.363 | -0.627 | 7.11 |  |  |  |  |  |  |  |
| e1-annulus-pwl | kan | crown-ibp | 40 | 20 | 10 | 10 | 0 | 0 | 0 | 0.00668 | 0.251 | -0.627 | 7.11 | 1.94 |  |  |  |  |  |  |
| e1-annulus-pwl | kan | exact-milp | 40 | 30 | 10 | 0 | 0 | 0 | 0 | 0.018 | 1.29 | 8.38 | 2.37e-05 |  |  |  | 6 | 64 |  |  |
| e1-annulus-pwl | kan | ibp | 40 | 17 | 10 | 13 | 0 | 0 | 0 | 0.00671 | 0.266 | -4.29 | 12 | 2.5 |  |  |  |  |  |  |
| e1-annulus-pwl | kan | ibp-elide | 40 | 17 | 10 | 13 | 0 | 0 | 0 | 0.00845 | 0.351 | -4.29 | 12 |  |  |  |  |  |  |  |
| e1-annulus-pwl | kan | star-approx | 40 | 21 | 10 | 9 | 0 | 0 | 0 | 0.0216 | 0.909 | 3.78 | 3.85 | 1.55 | 17 | 1 |  |  |  |  |
| e1-annulus-pwl | kan | star-exact | 40 | 30 | 10 | 0 | 0 | 0 | 0 | 0.238 | 15.3 | 8.38 | 9.77e-15 | 1 | 324 | 17 |  |  |  |  |
| e1-annulus-pwl | relu | abcrown | 40 | 30 | 10 | 0 | 0 | 0 | 0 | 0.128 | 7.55 |  |  |  |  |  |  |  | 8 | 0 |
| e1-annulus-pwl | relu | lirpa-alpha | 40 | 23 | 10 | 7 | 0 | 0 | 0 | 0.181 | 6.92 | 4.59 | 2.78 |  |  |  |  |  |  |  |
| e1-annulus-pwl | relu | lirpa-crown | 40 | 20 | 10 | 10 | 0 | 0 | 0 | 0.00302 | 0.12 | -1.16 | 8.28 |  |  |  |  |  |  |  |
| e1-annulus-pwl | relu | relu-astar | 40 | 24 | 10 | 6 | 0 | 0 | 0 | 0.012 | 0.574 | 4.98 | 2.78 |  | 18 |  |  |  | 8 |  |
| e1-annulus-pwl | relu | relu-crown | 40 | 20 | 10 | 10 | 0 | 0 | 0 | 0.00019 | 0.00727 | -1.16 | 8.28 |  |  |  |  |  | 8 |  |
| e1-annulus-pwl | relu | relu-ibp | 40 | 0 | 10 | 30 | 0 | 0 | 0 | 4.48e-05 | 0.0018 | -663 | 673 |  |  |  |  |  | 30 |  |
| e1-annulus-pwl | relu | relu-milp | 40 | 30 | 10 | 0 | 0 | 0 | 0 | 0.00654 | 0.382 | 8.38 | 1.28e-13 |  |  |  | 1 | 8 | 8 |  |
| e1-annulus-pwl | relu | relu-star | 40 | 30 | 10 | 0 | 0 | 0 | 0 | 0.0786 | 7.68 | 8.38 | 7.28e-14 |  | 98 | 17 |  |  | 8 |  |
| fashion-fckan-cubic | kan | crown | 16 | 9 | 7 | 0 | 0 | 0 | 0 | 5.14 | 79.8 | 0.0629 | 0.156 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | kan | crown-best | 16 | 9 | 7 | 0 | 0 | 0 | 0 | 9.51 | 148 | 0.107 | 0.131 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | kan | crown-elide | 16 | 9 | 7 | 0 | 0 | 0 | 0 | 9.51 | 148 | 0.107 | 0.131 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | kan | ibp | 16 | 7 | 7 | 2 | 0 | 0 | 0 | 5.01 | 77.3 | -1.57 | 1.99 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | kan | ibp-elide | 16 | 9 | 7 | 0 | 0 | 0 | 0 | 9.54 | 147 | 0.24 | 0.00282 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | kan | star-approx | 16 | 9 | 7 | 0 | 0 | 0 | 0 | 7.46 | 112 | 0.183 | 0.0478 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | relu | abcrown@s1 | 16 | 0 | 7 | 9 | 0 | 0 | 0 | 3.63 | 58.7 |  |  |  |  |  |  |  | 22 | 0 |
| fashion-fckan-cubic | relu | abcrown@s4 | 16 | 6 | 7 | 3 | 0 | 0 | 0 | 4.55 | 283 |  |  |  |  |  |  |  | 138 | 0 |
| fashion-fckan-cubic | relu | lirpa-alpha@s1 | 16 | 0 | 7 | 9 | 0 | 0 | 0 | 3.13 | 47.5 | -14.7 | 16.7 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | relu | lirpa-alpha@s4 | 16 | 6 | 7 | 3 | 0 | 0 | 0 | 11.4 | 172 | -0.708 | 1.14 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | relu | lirpa-crown@s1 | 16 | 0 | 7 | 9 | 0 | 0 | 0 | 0.0362 | 0.621 | -14.8 | 16.7 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | relu | lirpa-crown@s4 | 16 | 6 | 7 | 3 | 0 | 0 | 0 | 0.132 | 2.07 | -0.81 | 1.27 |  |  |  |  |  |  |  |
| fashion-fckan-cubic | relu | relu-crown-glob@s1 | 16 | 0 | 7 | 9 | 0 | 0 | 0 | 0.0413 | 0.658 | -46.5 | 49.5 |  |  |  |  |  | 22 |  |
| fashion-fckan-cubic | relu | relu-crown-glob@s4 | 16 | 4 | 7 | 5 | 0 | 0 | 0 | 0.16 | 2.57 | -4.53 | 5.9 |  |  |  |  |  | 138 |  |
| fashion-fckan-cubic | relu | relu-crown@s1 | 16 | 0 | 7 | 9 | 0 | 0 | 0 | 0.0455 | 0.749 | -14.8 | 16.7 |  |  |  |  |  | 22 |  |
| fashion-fckan-cubic | relu | relu-crown@s4 | 16 | 6 | 7 | 3 | 0 | 0 | 0 | 0.165 | 2.6 | -0.81 | 1.27 |  |  |  |  |  | 138 |  |
| fashion-fckan-cubic | relu | relu-ibp-glob@s1 | 16 | 0 | 7 | 9 | 0 | 0 | 0 | 0.0356 | 0.53 | -68.8 | 63.6 |  |  |  |  |  | 22 |  |
| fashion-fckan-cubic | relu | relu-ibp-glob@s4 | 16 | 1 | 7 | 8 | 0 | 0 | 0 | 0.142 | 2.27 | -38.3 | 36.9 |  |  |  |  |  | 138 |  |
| fashion-fckan-cubic | relu | relu-ibp@s1 | 16 | 0 | 7 | 9 | 0 | 0 | 0 | 0.0414 | 0.657 | -38.3 | 35.4 |  |  |  |  |  | 22 |  |
| fashion-fckan-cubic | relu | relu-ibp@s4 | 16 | 2 | 7 | 7 | 0 | 0 | 0 | 0.137 | 2.24 | -34.3 | 33 |  |  |  |  |  | 138 |  |
| magic-cubic | kan | crown | 40 | 35 | 5 | 0 | 0 | 0 | 0 | 0.0525 | 2.11 | 3.7 | 0.211 | 1.22 |  |  |  |  |  |  |
| magic-cubic | kan | crown-best | 40 | 35 | 5 | 0 | 0 | 0 | 0 | 0.06 | 2.42 | 3.71 | 0.208 |  |  |  |  |  |  |  |
| magic-cubic | kan | crown-elide | 40 | 35 | 5 | 0 | 0 | 0 | 0 | 0.06 | 2.42 | 3.71 | 0.208 |  |  |  |  |  |  |  |
| magic-cubic | kan | crown-ibp | 40 | 35 | 5 | 0 | 0 | 0 | 0 | 0.0513 | 2.03 | 3.7 | 0.211 | 1.22 |  |  |  |  |  |  |
| magic-cubic | kan | ibp | 40 | 30 | 5 | 5 | 0 | 0 | 0 | 0.0522 | 2.1 | 2.51 | 1.26 | 2.3 |  |  |  |  |  |  |
| magic-cubic | kan | ibp-elide | 40 | 31 | 5 | 4 | 0 | 0 | 0 | 0.0601 | 2.41 | 2.61 | 1.12 |  |  |  |  |  |  |  |
| magic-cubic | kan | pwa-milp-K4 | 40 | 33 | 5 | 2 | 0 | 0 | 0 | 6.36 | 260 | 3.15 | 0.643 |  |  |  | 1000 | 80 |  |  |
| magic-cubic | kan | star-approx | 40 | 35 | 5 | 0 | 0 | 0 | 0 | 0.116 | 4.67 | 3.73 | 0.186 | 1.2 | 41 | 1 |  |  |  |  |
| magic-cubic | kan | star-hybrid | 40 | 35 | 5 | 0 | 0 | 0 | 0 | 0.566 | 46.3 | 3.82 | 0.151 | 1.13 | 213 | 6 |  |  |  |  |
| magic-cubic | relu | abcrown@s1 | 40 | 6 | 5 | 29 | 0 | 0 | 0 | 0.0202 | 11.5 |  |  |  |  |  |  |  | 27 | 0 |
| magic-cubic | relu | abcrown@s4 | 40 | 29 | 5 | 6 | 0 | 0 | 0 | 0.209 | 6.82 |  |  |  |  |  |  |  | 26 | 0 |
| magic-cubic | relu | lirpa-alpha@s1 | 40 | 5 | 5 | 30 | 0 | 0 | 0 | 0.219 | 8.7 | -12.9 | 17.9 |  |  |  |  |  |  |  |
| magic-cubic | relu | lirpa-alpha@s2 | 40 | 11 | 5 | 24 | 0 | 0 | 0 | 0.225 | 9.09 | -2.01 | 6.14 |  |  |  |  |  |  |  |
| magic-cubic | relu | lirpa-alpha@s4 | 40 | 29 | 5 | 6 | 0 | 0 | 0 | 0.265 | 10.6 | 1.9 | 1.88 |  |  |  |  |  |  |  |
| magic-cubic | relu | lirpa-alpha@s8 | 40 | 33 | 5 | 2 | 0 | 0 | 0 | 0.391 | 16.1 | 3.22 | 0.616 |  |  |  |  |  |  |  |
| magic-cubic | relu | lirpa-crown@s1 | 40 | 4 | 5 | 31 | 0 | 0 | 0 | 0.004 | 0.156 | -16.5 | 21.9 |  |  |  |  |  |  |  |
| magic-cubic | relu | lirpa-crown@s2 | 40 | 10 | 5 | 25 | 0 | 0 | 0 | 0.00502 | 0.197 | -3.13 | 7.07 |  |  |  |  |  |  |  |
| magic-cubic | relu | lirpa-crown@s4 | 40 | 28 | 5 | 7 | 0 | 0 | 0 | 0.00903 | 0.368 | 1.63 | 2 |  |  |  |  |  |  |  |
| magic-cubic | relu | lirpa-crown@s8 | 40 | 33 | 5 | 2 | 0 | 0 | 0 | 0.0275 | 1.16 | 3.09 | 0.648 |  |  |  |  |  |  |  |
| magic-cubic | relu | relu-astar@s1 | 40 | 5 | 5 | 30 | 0 | 0 | 0 | 0.0485 | 1.88 | -12.7 | 17.7 |  | 55 |  |  |  | 27 |  |
| magic-cubic | relu | relu-astar@s2 | 40 | 11 | 5 | 24 | 0 | 0 | 0 | 0.0414 | 1.63 | -1.99 | 6.13 |  | 49 |  |  |  | 24 |  |
| magic-cubic | relu | relu-astar@s4 | 40 | 29 | 5 | 6 | 0 | 0 | 0 | 0.0537 | 2.1 | 1.9 | 1.88 |  | 53 |  |  |  | 26 |  |
| magic-cubic | relu | relu-astar@s8 | 40 | 33 | 5 | 2 | 0 | 0 | 0 | 0.088 | 3.68 | 3.22 | 0.615 |  | 73 |  |  |  | 36 |  |
| magic-cubic | relu | relu-crown-glob@s1 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.000658 | 0.027 | -113 | 115 |  |  |  |  |  | 73 |  |
| magic-cubic | relu | relu-crown-glob@s2 | 40 | 1 | 5 | 34 | 0 | 0 | 0 | 0.00161 | 0.064 | -30.9 | 34.6 |  |  |  |  |  | 71 |  |
| magic-cubic | relu | relu-crown-glob@s4 | 40 | 8 | 5 | 27 | 0 | 0 | 0 | 0.00554 | 0.231 | -5.23 | 9.09 |  |  |  |  |  | 56 |  |
| magic-cubic | relu | relu-crown-glob@s8 | 40 | 27 | 5 | 8 | 0 | 0 | 0 | 0.0203 | 0.88 | 1.29 | 2.45 |  |  |  |  |  | 54 |  |
| magic-cubic | relu | relu-crown@s1 | 40 | 4 | 5 | 31 | 0 | 0 | 0 | 0.00105 | 0.0439 | -16.5 | 21.9 |  |  |  |  |  | 27 |  |
| magic-cubic | relu | relu-crown@s2 | 40 | 10 | 5 | 25 | 0 | 0 | 0 | 0.00219 | 0.0929 | -3.13 | 7.07 |  |  |  |  |  | 24 |  |
| magic-cubic | relu | relu-crown@s4 | 40 | 28 | 5 | 7 | 0 | 0 | 0 | 0.00821 | 0.355 | 1.63 | 2 |  |  |  |  |  | 26 |  |
| magic-cubic | relu | relu-crown@s8 | 40 | 33 | 5 | 2 | 0 | 0 | 0 | 0.0418 | 1.68 | 3.09 | 0.648 |  |  |  |  |  | 36 |  |
| magic-cubic | relu | relu-ibp-glob@s1 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.000209 | 0.00862 | -491 | 493 |  |  |  |  |  | 82 |  |
| magic-cubic | relu | relu-ibp-glob@s2 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.000401 | 0.0171 | -331 | 335 |  |  |  |  |  | 90 |  |
| magic-cubic | relu | relu-ibp-glob@s4 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.0012 | 0.0505 | -213 | 217 |  |  |  |  |  | 108 |  |
| magic-cubic | relu | relu-ibp-glob@s8 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.00401 | 0.171 | -161 | 166 |  |  |  |  |  | 168 |  |
| magic-cubic | relu | relu-ibp@s1 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.000818 | 0.0319 | -212 | 216 |  |  |  |  |  | 37 |  |
| magic-cubic | relu | relu-ibp@s2 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.00176 | 0.0728 | -165 | 169 |  |  |  |  |  | 46 |  |
| magic-cubic | relu | relu-ibp@s4 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.00584 | 0.247 | -146 | 153 |  |  |  |  |  | 80 |  |
| magic-cubic | relu | relu-ibp@s8 | 40 | 0 | 5 | 35 | 0 | 0 | 0 | 0.0243 | 1.05 | -142 | 147 |  |  |  |  |  | 151 |  |
| magic-cubic | relu | relu-milp@s1 | 40 | 6 | 5 | 29 | 0 | 0 | 0 | 0.047 | 2.07 | -9.21 | 14.1 |  |  |  | 1 | 27 | 27 |  |
| magic-cubic | relu | relu-milp@s4 | 40 | 29 | 5 | 6 | 0 | 0 | 0 | 0.193 | 9.29 | 2.46 | 1.49 |  |  |  | 1 | 26 | 26 |  |
| magic-cubic | relu | relu-star@s1 | 40 | 0 | 0 | 0 | 40 | 0 | 0 | 60 | 2.4e+03 |  |  |  | 59696 |  |  |  | 27 |  |
| magic-cubic | relu | relu-star@s4 | 40 | 0 | 0 | 3 | 37 | 0 | 0 | 60 | 2.35e+03 | -0.912 | 1.73 |  | 53968 | 12480 |  |  | 26 |  |
| magic-pwl | kan | crown | 40 | 31 | 6 | 3 | 0 | 0 | 0 | 0.00918 | 0.372 | 2.47 | 0.938 | 1.44 |  |  |  |  |  |  |
| magic-pwl | kan | crown-best | 40 | 31 | 6 | 3 | 0 | 0 | 0 | 0.0128 | 0.49 | 2.56 | 0.794 |  |  |  |  |  |  |  |
| magic-pwl | kan | crown-elide | 40 | 31 | 6 | 3 | 0 | 0 | 0 | 0.0128 | 0.49 | 2.56 | 0.794 |  |  |  |  |  |  |  |
| magic-pwl | kan | crown-ibp | 40 | 31 | 6 | 3 | 0 | 0 | 0 | 0.00867 | 0.328 | 2.47 | 0.938 | 1.44 |  |  |  |  |  |  |
| magic-pwl | kan | exact-milp | 40 | 34 | 6 | 0 | 0 | 0 | 0 | 0.0272 | 1.3 | 3.47 | 7.06e-14 |  |  |  | 5 | 240 |  |  |
| magic-pwl | kan | ibp | 40 | 26 | 6 | 8 | 0 | 0 | 0 | 0.00916 | 0.358 | 0.792 | 2.53 | 2.16 |  |  |  |  |  |  |
| magic-pwl | kan | ibp-elide | 40 | 26 | 6 | 8 | 0 | 0 | 0 | 0.0126 | 0.477 | 0.954 | 2.3 |  |  |  |  |  |  |  |
| magic-pwl | kan | star-approx | 40 | 32 | 6 | 2 | 0 | 0 | 0 | 0.0473 | 2.09 | 2.8 | 0.706 | 1.37 | 41 | 1 |  |  |  |  |
| magic-pwl | kan | star-exact | 40 | 34 | 6 | 0 | 0 | 0 | 0 | 1.28 | 79.4 | 3.47 | 6.53e-14 | 1.02 | 1438 | 46 |  |  |  |  |
| magic-pwl | relu | abcrown | 40 | 34 | 6 | 0 | 0 | 0 | 0 | 0.138 | 5.25 |  |  |  |  |  |  |  | 7 | 0 |
| magic-pwl | relu | lirpa-alpha | 40 | 34 | 6 | 0 | 0 | 0 | 0 | 0.187 | 7.23 | 3.18 | 0.386 |  |  |  |  |  |  |  |
| magic-pwl | relu | lirpa-crown | 40 | 30 | 6 | 4 | 0 | 0 | 0 | 0.00345 | 0.138 | 2.68 | 0.577 |  |  |  |  |  |  |  |
| magic-pwl | relu | relu-astar | 40 | 34 | 6 | 0 | 0 | 0 | 0 | 0.0133 | 0.528 | 3.18 | 0.34 |  | 15 |  |  |  | 7 |  |
| magic-pwl | relu | relu-crown | 40 | 30 | 6 | 4 | 0 | 0 | 0 | 0.00039 | 0.0168 | 2.68 | 0.577 |  |  |  |  |  | 7 |  |
| magic-pwl | relu | relu-ibp | 40 | 0 | 6 | 34 | 0 | 0 | 0 | 8.75e-05 | 0.00384 | -595 | 598 |  |  |  |  |  | 68 |  |
| magic-pwl | relu | relu-milp | 40 | 34 | 6 | 0 | 0 | 0 | 0 | 0.0171 | 0.809 | 3.47 | 8.53e-05 |  |  |  | 1 | 7 | 7 |  |
| magic-pwl | relu | relu-star | 40 | 34 | 6 | 0 | 0 | 0 | 0 | 0.173 | 11.3 | 3.47 | 1.45e-13 |  | 173 | 46 |  |  | 7 |  |
| mnist-d1-cubic | kan | crown | 16 | 11 | 4 | 1 | 0 | 0 | 0 | 5.23 | 81.2 | 1.48 | 0.0803 |  |  |  |  |  |  |  |
| mnist-d1-cubic | kan | crown-best | 16 | 11 | 4 | 1 | 0 | 0 | 0 | 9.6 | 150 | 1.48 | 0.0597 |  |  |  |  |  |  |  |
| mnist-d1-cubic | kan | crown-elide | 16 | 11 | 4 | 1 | 0 | 0 | 0 | 9.6 | 150 | 1.48 | 0.0597 |  |  |  |  |  |  |  |
| mnist-d1-cubic | kan | ibp | 16 | 9 | 4 | 3 | 0 | 0 | 0 | 4.97 | 77.5 | 0.48 | 1.57 |  |  |  |  |  |  |  |
| mnist-d1-cubic | kan | ibp-elide | 16 | 12 | 4 | 0 | 0 | 0 | 0 | 9.73 | 148 | 1.5 | 0.00252 |  |  |  |  |  |  |  |
| mnist-d1-cubic | kan | star-approx | 16 | 11 | 4 | 1 | 0 | 0 | 0 | 7.64 | 114 | 1.49 | 0.0276 |  |  |  |  |  |  |  |
| mnist-d1-cubic | relu | abcrown@s1 | 16 | 1 | 4 | 11 | 0 | 0 | 0 | 3.69 | 66.2 |  |  |  |  |  |  |  | 4 | 0 |
| mnist-d1-cubic | relu | abcrown@s4 | 16 | 10 | 4 | 2 | 0 | 0 | 0 | 25.1 | 307 |  |  |  |  |  |  |  | 40 | 0 |
| mnist-d1-cubic | relu | lirpa-alpha@s1 | 16 | 1 | 4 | 11 | 0 | 0 | 0 | 2.05 | 31.6 | -10.3 | 11.9 |  |  |  |  |  |  |  |
| mnist-d1-cubic | relu | lirpa-alpha@s4 | 16 | 10 | 4 | 2 | 0 | 0 | 0 | 7.62 | 115 | 0.808 | 0.824 |  |  |  |  |  |  |  |
| mnist-d1-cubic | relu | lirpa-crown@s1 | 16 | 1 | 4 | 11 | 0 | 0 | 0 | 0.0304 | 0.491 | -10.3 | 11.9 |  |  |  |  |  |  |  |
| mnist-d1-cubic | relu | lirpa-crown@s4 | 16 | 10 | 4 | 2 | 0 | 0 | 0 | 0.0831 | 1.39 | 0.806 | 0.895 |  |  |  |  |  |  |  |
| mnist-d1-cubic | relu | relu-crown-glob@s1 | 16 | 0 | 4 | 12 | 0 | 0 | 0 | 0.0275 | 0.458 | -35.9 | 38.7 |  |  |  |  |  | 4 |  |
| mnist-d1-cubic | relu | relu-crown-glob@s4 | 16 | 5 | 4 | 7 | 0 | 0 | 0 | 0.111 | 1.87 | -2.8 | 4.61 |  |  |  |  |  | 40 |  |
| mnist-d1-cubic | relu | relu-crown@s1 | 16 | 1 | 4 | 11 | 0 | 0 | 0 | 0.0371 | 0.576 | -10.3 | 11.9 |  |  |  |  |  | 4 |  |
| mnist-d1-cubic | relu | relu-crown@s4 | 16 | 10 | 4 | 2 | 0 | 0 | 0 | 0.114 | 1.79 | 0.806 | 0.895 |  |  |  |  |  | 40 |  |
| mnist-d1-cubic | relu | relu-ibp-glob@s1 | 16 | 0 | 4 | 12 | 0 | 0 | 0 | 0.0248 | 0.401 | -47.3 | 49.4 |  |  |  |  |  | 4 |  |
| mnist-d1-cubic | relu | relu-ibp-glob@s4 | 16 | 1 | 4 | 11 | 0 | 0 | 0 | 0.0931 | 1.55 | -16.4 | 18.2 |  |  |  |  |  | 40 |  |
| mnist-d1-cubic | relu | relu-ibp@s1 | 16 | 0 | 4 | 12 | 0 | 0 | 0 | 0.0322 | 0.489 | -19.8 | 22.1 |  |  |  |  |  | 4 |  |
| mnist-d1-cubic | relu | relu-ibp@s4 | 16 | 2 | 4 | 10 | 0 | 0 | 0 | 0.0942 | 1.53 | -12.5 | 14.4 |  |  |  |  |  | 40 |  |
| mnist-d1-pwl | kan | crown | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.0395 | 0.876 | -3.76 | 0.0327 |  |  |  |  |  |  |  |
| mnist-d1-pwl | kan | crown-best | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.0786 | 1.69 | -3.76 | 0.0208 |  |  |  |  |  |  |  |
| mnist-d1-pwl | kan | crown-elide | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.0786 | 1.69 | -3.76 | 0.0208 |  |  |  |  |  |  |  |
| mnist-d1-pwl | kan | ibp | 16 | 3 | 12 | 1 | 0 | 0 | 0 | 0.0435 | 0.998 | -8.63 | 6.09 |  |  |  |  |  |  |  |
| mnist-d1-pwl | kan | ibp-elide | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.0829 | 1.86 | -3.76 | 0.00658 |  |  |  |  |  |  |  |
| mnist-d1-pwl | kan | star-approx | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.376 | 6.57 | -3.76 | 0.0165 |  |  |  |  |  |  |  |
| mnist-d1-pwl | kan | star-exact | 16 | 1 | 1 | 0 | 14 | 0 | 0 | 60 | 892 | 5.22 | 0.000912 |  | 2557 | 1 |  |  |  |  |
| mnist-d1-pwl | relu | abcrown | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 4.35 | 135 |  |  |  |  |  |  |  | 4 | 0 |
| mnist-d1-pwl | relu | lirpa-alpha | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 5.06 | 72 | -3.76 | 0.00733 |  |  |  |  |  |  |  |
| mnist-d1-pwl | relu | lirpa-crown | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.0519 | 1.41 | -3.76 | 0.0196 |  |  |  |  |  |  |  |
| mnist-d1-pwl | relu | relu-crown | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.0764 | 1.12 | -3.76 | 0.0196 |  |  |  |  |  | 4 |  |
| mnist-d1-pwl | relu | relu-ibp | 16 | 0 | 12 | 4 | 0 | 0 | 0 | 0.058 | 0.988 | -40.3 | 35.6 |  |  |  |  |  | 4 |  |
| mnist-d1-pwl | relu | relu-milp | 16 | 4 | 12 | 0 | 0 | 0 | 0 | 0.881 | 13.8 | -3.76 | 0.00656 |  |  |  | 9 | 4 | 4 |  |
| mnist-d1-pwl | relu | relu-star | 16 | 4 | 7 | 0 | 5 | 0 | 0 | 6.3 | 380 | -3.3 | 0.000388 |  | 218 | 2 |  |  | 4 |  |
| mnist-depth2-cubic | kan | crown | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 11.2 | 174 | 4.5 | 0.117 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | kan | crown-best | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 11.3 | 176 | 4.54 | 0.0777 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | kan | crown-elide | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 11.3 | 176 | 4.54 | 0.0777 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | kan | crown-ibp | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 11.1 | 170 | 4.5 | 0.117 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | kan | ibp | 16 | 11 | 0 | 5 | 0 | 0 | 0 | 11.4 | 173 | 2.3 | 2.51 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | kan | ibp-elide | 16 | 15 | 0 | 1 | 0 | 0 | 0 | 11.5 | 175 | 3.31 | 1.22 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | kan | star-approx | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 21.3 | 326 | 4.52 | 0.104 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | relu | abcrown@s1 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 3.76 | 61.7 |  |  |  |  |  |  |  | 6 | 0 |
| mnist-depth2-cubic | relu | abcrown@s4 | 16 | 11 | 0 | 5 | 0 | 0 | 0 | 27.9 | 340 |  |  |  |  |  |  |  | 24 | 0 |
| mnist-depth2-cubic | relu | lirpa-alpha@s1 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 3.93 | 59.4 | -17.3 | 23.4 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | relu | lirpa-alpha@s4 | 16 | 11 | 0 | 5 | 0 | 0 | 0 | 10.9 | 179 | 1.83 | 2.68 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | relu | lirpa-crown@s1 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 0.087 | 1.51 | -17.3 | 23.6 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | relu | lirpa-crown@s4 | 16 | 10 | 0 | 6 | 0 | 0 | 0 | 0.249 | 4.67 | 1.8 | 2.69 |  |  |  |  |  |  |  |
| mnist-depth2-cubic | relu | relu-crown-glob@s1 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 0.0402 | 0.668 | -39.2 | 45.2 |  |  |  |  |  | 12 |  |
| mnist-depth2-cubic | relu | relu-crown-glob@s4 | 16 | 1 | 0 | 15 | 0 | 0 | 0 | 0.149 | 2.52 | -6.47 | 10.9 |  |  |  |  |  | 26 |  |
| mnist-depth2-cubic | relu | relu-crown@s1 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 0.0895 | 1.43 | -17.3 | 23.6 |  |  |  |  |  | 6 |  |
| mnist-depth2-cubic | relu | relu-crown@s4 | 16 | 10 | 0 | 6 | 0 | 0 | 0 | 0.277 | 5.18 | 1.8 | 2.69 |  |  |  |  |  | 24 |  |
| mnist-depth2-cubic | relu | relu-ibp-glob@s1 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 0.0257 | 0.423 | -63.8 | 69.1 |  |  |  |  |  | 15 |  |
| mnist-depth2-cubic | relu | relu-ibp-glob@s4 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 0.099 | 1.56 | -24.6 | 28.5 |  |  |  |  |  | 34 |  |
| mnist-depth2-cubic | relu | relu-ibp@s1 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 0.0783 | 1.22 | -32.3 | 36.4 |  |  |  |  |  | 7 |  |
| mnist-depth2-cubic | relu | relu-ibp@s4 | 16 | 0 | 0 | 16 | 0 | 0 | 0 | 0.231 | 4.26 | -12.7 | 16.7 |  |  |  |  |  | 29 |  |
| wdbc-cubic | kan | crown | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.083 | 3.38 | 19.9 | 0.0344 | 2.14 |  |  |  |  |  |  |
| wdbc-cubic | kan | crown-best | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0875 | 3.56 | 19.9 | 0.0344 |  |  |  |  |  |  |  |
| wdbc-cubic | kan | crown-elide | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0875 | 3.56 | 19.9 | 0.0344 |  |  |  |  |  |  |  |
| wdbc-cubic | kan | crown-ibp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0806 | 3.28 | 19.9 | 0.0344 | 2.14 |  |  |  |  |  |  |
| wdbc-cubic | kan | ibp | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0833 | 3.34 | 19.4 | 0.326 | 2.88 |  |  |  |  |  |  |
| wdbc-cubic | kan | ibp-elide | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0881 | 3.52 | 19.4 | 0.314 |  |  |  |  |  |  |  |
| wdbc-cubic | kan | pwa-milp-K4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 9.17 | 404 | 19.7 | 0.0123 |  |  |  | 918 | 144 |  |  |
| wdbc-cubic | kan | star-approx | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.189 | 7.59 | 19.9 | 0.0281 | 2.13 | 73 | 1 |  |  |  |  |
| wdbc-cubic | kan | star-hybrid | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.658 | 53.8 | 19.9 | 0.0218 | 2.1 | 262 | 4 |  |  |  |  |
| wdbc-cubic | relu | abcrown@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.152 | 5.85 |  |  |  |  |  |  |  | 10 | 0 |
| wdbc-cubic | relu | abcrown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.354 | 14.2 |  |  |  |  |  |  |  | 12 | 0 |
| wdbc-cubic | relu | lirpa-alpha@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.208 | 8.37 | 15.1 | 6.12 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | lirpa-alpha@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.231 | 9.13 | 18.4 | 1.84 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | lirpa-alpha@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.299 | 11.8 | 19.4 | 0.497 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | lirpa-alpha@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.556 | 22.4 | 19.8 | 0.156 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | lirpa-crown@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.00431 | 0.174 | 15.1 | 6.95 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | lirpa-crown@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00573 | 0.233 | 18.4 | 2.12 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | lirpa-crown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0099 | 0.413 | 19.4 | 0.526 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | lirpa-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0259 | 1.13 | 19.8 | 0.163 |  |  |  |  |  |  |  |
| wdbc-cubic | relu | relu-astar@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.0224 | 0.896 | 15.1 | 6.08 |  | 21 |  |  |  | 10 |  |
| wdbc-cubic | relu | relu-astar@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0222 | 0.969 | 18.4 | 1.84 |  | 19 |  |  |  | 9 |  |
| wdbc-cubic | relu | relu-astar@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0312 | 1.4 | 19.4 | 0.497 |  | 24 |  |  |  | 12 |  |
| wdbc-cubic | relu | relu-astar@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.062 | 2.84 | 19.8 | 0.156 |  | 41 |  |  |  | 20 |  |
| wdbc-cubic | relu | relu-crown-glob@s1 | 40 | 21 | 0 | 19 | 0 | 0 | 0 | 0.000493 | 0.0203 | 3.75 | 19.4 |  |  |  |  |  | 20 |  |
| wdbc-cubic | relu | relu-crown-glob@s2 | 40 | 37 | 0 | 3 | 0 | 0 | 0 | 0.00113 | 0.0476 | 13.3 | 6.98 |  |  |  |  |  | 19 |  |
| wdbc-cubic | relu | relu-crown-glob@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00455 | 0.215 | 18.1 | 2.05 |  |  |  |  |  | 18 |  |
| wdbc-cubic | relu | relu-crown-glob@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.017 | 0.74 | 19.4 | 0.586 |  |  |  |  |  | 24 |  |
| wdbc-cubic | relu | relu-crown@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.00122 | 0.0494 | 15.1 | 6.95 |  |  |  |  |  | 10 |  |
| wdbc-cubic | relu | relu-crown@s2 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00279 | 0.116 | 18.4 | 2.12 |  |  |  |  |  | 9 |  |
| wdbc-cubic | relu | relu-crown@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.00919 | 0.392 | 19.4 | 0.526 |  |  |  |  |  | 12 |  |
| wdbc-cubic | relu | relu-crown@s8 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.0322 | 1.46 | 19.8 | 0.163 |  |  |  |  |  | 20 |  |
| wdbc-cubic | relu | relu-ibp-glob@s1 | 40 | 1 | 0 | 39 | 0 | 0 | 0 | 0.000343 | 0.0181 | -73.4 | 94 |  |  |  |  |  | 22 |  |
| wdbc-cubic | relu | relu-ibp-glob@s2 | 40 | 2 | 0 | 38 | 0 | 0 | 0 | 0.000842 | 0.0391 | -33.5 | 52.6 |  |  |  |  |  | 22 |  |
| wdbc-cubic | relu | relu-ibp-glob@s4 | 40 | 12 | 0 | 28 | 0 | 0 | 0 | 0.00248 | 0.112 | -10.3 | 29.2 |  |  |  |  |  | 24 |  |
| wdbc-cubic | relu | relu-ibp-glob@s8 | 40 | 19 | 0 | 21 | 0 | 0 | 0 | 0.00833 | 0.368 | -1.37 | 21.5 |  |  |  |  |  | 37 |  |
| wdbc-cubic | relu | relu-ibp@s1 | 40 | 4 | 0 | 36 | 0 | 0 | 0 | 0.00103 | 0.0425 | -22.3 | 43.7 |  |  |  |  |  | 12 |  |
| wdbc-cubic | relu | relu-ibp@s2 | 40 | 14 | 0 | 26 | 0 | 0 | 0 | 0.00248 | 0.103 | -6.27 | 27.2 |  |  |  |  |  | 12 |  |
| wdbc-cubic | relu | relu-ibp@s4 | 40 | 19 | 0 | 21 | 0 | 0 | 0 | 0.00712 | 0.307 | -0.625 | 21 |  |  |  |  |  | 18 |  |
| wdbc-cubic | relu | relu-ibp@s8 | 40 | 23 | 0 | 17 | 0 | 0 | 0 | 0.0254 | 1.08 | 1.35 | 19.2 |  |  |  |  |  | 32 |  |
| wdbc-cubic | relu | relu-milp@s1 | 40 | 36 | 0 | 4 | 0 | 0 | 0 | 0.0326 | 1.63 | 15.1 | 5.84 |  |  |  | 1 | 10 | 10 |  |
| wdbc-cubic | relu | relu-milp@s4 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0.294 | 13.8 | 19.5 | 0.463 |  |  |  | 1 | 12 | 12 |  |
| wdbc-cubic | relu | relu-star@s1 | 40 | 35 | 0 | 4 | 1 | 0 | 0 | 1.83 | 178 | 16 | 5.7 |  | 1618 | 432 |  |  | 10 |  |
| wdbc-cubic | relu | relu-star@s4 | 40 | 34 | 0 | 0 | 6 | 0 | 0 | 5 | 677 | 20.8 | 0.454 |  | 3973 | 584 |  |  | 12 |  |
| wdbc-pwl | kan | crown | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00572 | 0.24 | 7.94 | 0.15 | 2.28 |  |  |  |  |  |  |
| wdbc-pwl | kan | crown-best | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00626 | 0.288 | 7.94 | 0.139 |  |  |  |  |  |  |  |
| wdbc-pwl | kan | crown-elide | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00626 | 0.288 | 7.94 | 0.139 |  |  |  |  |  |  |  |
| wdbc-pwl | kan | crown-ibp | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00424 | 0.192 | 7.94 | 0.15 | 2.28 |  |  |  |  |  |  |
| wdbc-pwl | kan | exact-milp | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.0116 | 0.566 | 8.46 | 3.66e-05 |  |  |  | 1 | 432 |  |  |
| wdbc-pwl | kan | ibp | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00432 | 0.194 | 7.32 | 0.969 | 3.74 |  |  |  |  |  |  |
| wdbc-pwl | kan | ibp-elide | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00544 | 0.241 | 7.41 | 0.893 |  |  |  |  |  |  |  |
| wdbc-pwl | kan | star-approx | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.0912 | 3.57 | 7.96 | 0.145 | 2.23 | 73 | 1 |  |  |  |  |
| wdbc-pwl | kan | star-exact | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.245 | 17 | 8.46 | 3.66e-05 | 2.01 | 262 | 6 |  |  |  |  |
| wdbc-pwl | relu | abcrown | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.153 | 6.27 |  |  |  |  |  |  |  | 3 | 0 |
| wdbc-pwl | relu | lirpa-alpha | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.187 | 7.1 | 7.98 | 0.117 |  |  |  |  |  |  |  |
| wdbc-pwl | relu | lirpa-crown | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00353 | 0.138 | 7.96 | 0.133 |  |  |  |  |  |  |  |
| wdbc-pwl | relu | relu-astar | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.00691 | 0.297 | 7.99 | 0.117 |  | 7 |  |  |  | 3 |  |
| wdbc-pwl | relu | relu-crown | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.000421 | 0.018 | 7.96 | 0.133 |  |  |  |  |  | 3 |  |
| wdbc-pwl | relu | relu-ibp | 40 | 0 | 2 | 38 | 0 | 0 | 0 | 0.000199 | 0.00842 | -138 | 145 |  |  |  |  |  | 20 |  |
| wdbc-pwl | relu | relu-milp | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.0211 | 0.99 | 8.46 | 0.000165 |  |  |  | 1 | 3 | 3 |  |
| wdbc-pwl | relu | relu-star | 40 | 38 | 2 | 0 | 0 | 0 | 0 | 0.0167 | 1.98 | 8.46 | 3.66e-05 |  | 19 | 6 |  |  | 3 |  |


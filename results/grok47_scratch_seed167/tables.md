Table 1. Balanced accuracy / closing_order accuracy (%), mean over seeds [95% pair-group bootstrap CI]. Threshold 0.5.

| Condition | in_distribution | depth | length | depth+length |
| --- | --- | --- | --- | --- |
| baseline (n=1) | 100.0 [100.0, 100.0] / 100.0 [100.0, 100.0] | 81.6 [76.2, 86.7] / 90.0 [82.5, 96.2] | 96.9 [94.8, 98.6] / 97.7 [94.5, 100.0] | 81.3 [77.2, 85.4] / 89.8 [84.4, 94.5] |
| wsp_one_shot (n=1) | 100.0 [100.0, 100.0] / 100.0 [100.0, 100.0] | 81.7 [76.4, 86.7] / 90.0 [82.5, 96.2] | 97.0 [94.9, 98.7] / 98.4 [96.1, 100.0] | 81.1 [77.0, 85.2] / 89.8 [84.4, 94.5] |
| wsp_one_shot_scratch (n=1) | 100.0 [100.0, 100.0] / 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] / 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] / 100.0 [100.0, 100.0] | 99.8 [99.5, 100.0] / 99.2 [97.7, 100.0] |

Table 2. Difference from baseline in percentage points, mean over seeds [95% paired bootstrap CI] and Section 7 verdict.

| Condition | Split | Balanced accuracy | closing_order accuracy |
| --- | --- | --- | --- |
| wsp_one_shot | in_distribution | +0.0 [+0.0, +0.0] comparable | +0.0 [+0.0, +0.0] comparable |
| wsp_one_shot | depth | +0.2 [+0.0, +0.5] comparable | +0.0 [+0.0, +0.0] comparable |
| wsp_one_shot | length | +0.1 [+0.0, +0.3] comparable | +0.8 [+0.0, +2.3] no clear difference |
| wsp_one_shot | depth+length | -0.3 [-1.2, +0.3] comparable | +0.0 [+0.0, +0.0] comparable |
| wsp_one_shot_scratch | in_distribution | +0.0 [+0.0, +0.0] comparable | +0.0 [+0.0, +0.0] comparable |
| wsp_one_shot_scratch | depth | +18.4 [+13.3, +23.8] improvement | +10.0 [+3.8, +17.5] improvement |
| wsp_one_shot_scratch | length | +3.1 [+1.4, +5.2] improvement | +2.3 [+0.0, +5.5] no clear difference |
| wsp_one_shot_scratch | depth+length | +18.5 [+14.4, +22.6] improvement | +9.4 [+3.9, +14.8] improvement |

Table 3. Weight-editing cost and edit size (failed attempts included).

| Mode | Attempts | Failed | Mean params changed | Mean fraction changed | Mean max abs change | Mean cost (USD) | Total cost (USD) | Mean in/out tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wsp_one_shot | 1 | 0 | 1 | 0.000462 | 0.5435 | 0.08182 | 0.08182 | 40436 / 158 |
| wsp_one_shot_scratch | 1 | 0 | 2163 | 1 | — | 0.2969 | 0.2969 | 1842 / 48876 |

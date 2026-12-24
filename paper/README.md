# Paper draft

> **Under revision, do not submit.** The claims that synthetic tumors raise Dice come from an unequal comparison: pretrained models trained for 3,000 steps against 1,500 for real-only, and synthetic tumors drew on all 80 labelled training cases. A matched test at 25% real data found no gain from `blend` (-0.8 points, p = 0.28). The title, abstract, results and conclusion will be rewritten when the matched test at 10% (`colab_fair_10.ipynb`) finishes. Methods and Limitations already state the problem.

`main.tex` (Springer LNCS, double-blind, for a MICCAI workshop such as SASHIMI) and `refs.bib`. Build with `latexmk -pdf main.tex`, or upload both files to Overleaf.

Red `[...]` notes mark where results from `colab_paper_strengthen.ipynb` go; hide them with `\newcommand{\pending}[1]{}`. Put `examples_paper.png` (written by the notebooks to Drive) next to `main.tex` to fill Fig. 2.

Numbers come from `results_table_paper.csv`, `summary_paper.csv` and `occlusion_summary.csv` of the Dec 22 run.

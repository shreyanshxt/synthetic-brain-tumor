# Paper draft

`main.tex` (Springer LNCS, double-blind, for a MICCAI workshop such as SASHIMI) and `refs.bib`. Build with `latexmk -pdf main.tex`, or upload the folder to Overleaf.

Where the numbers come from:

- Matched tests (Table 2, Fig. 3): `results/fair_10.json`, `results/fair_ucsf.json` and `results/fair_pilot_25.json`, printed by `python -m synth.pilot --out <file> --report` and `results/plot_fair.py`.
- Frequency comparisons: `results/frequency_25pct.json` and `results/plot_frequency.py`.
- The rest of the exploratory study (Table 1): `summary_paper.csv` on Drive, from the Dec 23 run.

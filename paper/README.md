# Paper draft

`main.tex` (Springer LNCS, double-blind; the venue is not chosen yet), `supplement.tex` (every exploratory condition) and `refs.bib`. Build with `latexmk -pdf main.tex`, or upload the folder to Overleaf.

Where the numbers come from:

- Matched tests (Table 1, Fig. 3): `results/fair_10.json`, `results/fair_ucsf.json` and `results/fair_pilot_25.json`, printed by `python -m synth.pilot --out <file> --report` and `results/plot_fair.py`.
- Frequency comparisons: `results/frequency_25pct.json` and `results/plot_frequency.py`.
- Dependence on study size (Table 2): `python results/test_set_size.py`.
- The rest of the exploratory study (Table 3 and Table S1): `summary_paper.csv` on Drive, from the Dec 23 run.

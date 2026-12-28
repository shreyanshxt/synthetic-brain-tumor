# Paper draft

`main.tex` (IEEE two-column, double-blind, for IJCNN 2027: at most 6 pages with references, due 31 January 2027), `supplement.tex` (table of every exploratory condition, not part of the submission) and `refs.bib`. Red `[PENDING: ...]` marks in the PDF stand for the nnU-Net result on UCSF; remove them all before submitting. Build with `latexmk -pdf main.tex`, or upload the folder to Overleaf.

Where the numbers come from:

- Matched tests (Table 1, Fig. 3): `results/fair_10.json`, `results/fair_ucsf.json`, `results/fair_nnunet_brats.json` and `results/fair_pilot_25.json`, printed by `python -m synth.pilot --out <file> --report` and `results/plot_fair.py`.
- Frequency comparisons: `results/frequency_25pct.json` and `results/plot_frequency.py`.
- Dependence on study size (Table 2): `python results/test_set_size.py`.
- The rest of the exploratory study (Table 3 and Table S1): `summary_paper.csv` on Drive, from the Dec 23 run.

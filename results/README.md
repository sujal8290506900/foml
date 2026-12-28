# Results

All results of the study, produced by `code/run_all.py` (Kaggle, one T4 GPU).

- `results.json`, `results_table.csv`: test accuracy of the 63 runs (supervised, SimCLR + linear probe, SimCLR fine-tuned; 7 label budgets, 3 seeds)
- `analysis.json`: stage-wise probes, PCA, k-means, DBSCAN, HDBSCAN, NMI, ARI and CKA numbers
- `simclr_history.json`: SimCLR loss and k-NN monitor over the 500 epochs
- `figures/`: all figures (PNG and PDF) used in the report and the slides

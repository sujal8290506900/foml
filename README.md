# What does self-supervision learn, stage by stage?
**SimCLR versus supervised ResNet-18 on CIFAR-10, from 1 % to 100 % of the labels** (Foundations of Machine Learning, term project)

We train one ResNet-18 in three ways (supervised from scratch, SimCLR + linear probe, SimCLR fine-tuned) on label budgets of 1, 5, 10, 20, 50, 80 and 100 % (3 seeds each, 63 runs), then look inside the network at each of its four stages with linear probes, PCA, k-means, DBSCAN/HDBSCAN, NMI/ARI and CKA. PCA, k-means, DBSCAN, NMI and ARI are our own implementations, checked against scikit-learn.

Main result (test accuracy, mean of 3 seeds):

| Labels | Supervised | SimCLR + probe | SimCLR fine-tuned |
|---|---|---|---|
| 1 % | 40.5 | 81.5 | 80.6 |
| 10 % | 74.2 | 85.7 | 87.8 |
| 100 % | 94.3 | 88.0 | 93.6 |

## Folders
| Folder | Content |
|---|---|
| `report/` | final report (PDF, IEEE template) and its LaTeX source |
| `slides/` | presentation (PDF) |
| `literature/` | the four papers we rely on, `download_papers.sh`, and a note on why each is used |
| `dataset/` | CIFAR-10: description and download script |
| `code/` | the full code (`run_all.py`, notebook, requirements) |
| `results/` | all results (json, csv) and figures |

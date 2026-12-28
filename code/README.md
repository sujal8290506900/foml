Run the study from this folder. To keep the results in the `results/` folder of this repository use `OUT_DIR=../results python -u run_all.py`. The rest of this folder's README is below.
# Supervised vs Self-Supervised Learning under Label Scarcity (CIFAR-10)

Supervised ResNet-18 vs SimCLR (linear probe and fine-tuned) at 1, 5, 10, 20, 50, 80 and 100 % labels, 3 seeds each,
followed by a layer-wise analysis (per-stage probes, PCA, k-means, DBSCAN with an ε sweep, HDBSCAN, NMI/ARI, CKA).

## Files

| File | What it is |
|---|---|
| `ssl_vs_supervised_cifar10.ipynb` | The notebook: explanations, code and figures |
| `run_all.py` | The same code as one script, for running without Jupyter (server or Kaggle) |
| `run.sbatch` | Slurm job script (runs `run_all.py`) |
| `requirements.txt` | Python packages |

## Tools written from scratch

PCA (SVD of the centred data), k-means (k-means++ seeding, Lloyd's iterations), DBSCAN, NMI, ARI, linear CKA and the
logistic-regression probe are implemented in the notebook with NumPy / PyTorch (section 9.1). `check_tools()` compares
PCA, k-means, DBSCAN, NMI and ARI with scikit-learn on synthetic data when the notebook runs, and stops if they disagree.
Libraries are used for: Hungarian matching in cluster accuracy (SciPy), HDBSCAN (scikit-learn, needs ≥ 1.3) and that check.

## Run on Kaggle

1. Create a notebook, switch **Accelerator** to a GPU and, only if CIFAR-10 should be downloaded, switch **Internet** on.
2. Upload this zip with *Add Data → Upload* (Kaggle unpacks it under `/kaggle/input/`).
3. Run these cells:

```python
import glob, os, shutil
src = os.path.dirname(glob.glob("/kaggle/input/**/run_all.py", recursive=True)[0])
shutil.copytree(src, "/kaggle/working/proj", dirs_exist_ok=True)
%cd /kaggle/working/proj
%env DATA_DIR=/kaggle/working/data
%env OUT_DIR=/kaggle/working/outputs
```
```python
# quick check of the environment and the code (a few minutes, synthetic data, own output folder)
!SMOKE=1 OUT_DIR=/kaggle/working/outputs_smoke python -u run_all.py
```
```python
# full study (long, resumable); run in a "Save & Run All" version so /kaggle/working is kept
!python -u run_all.py
```

* **Re-running only the analysis.** If the training results already exist (for example from the server), upload them as a
  dataset: `results.json`, `analysis.json`, `simclr_history.json` and the `checkpoints/` folder (without
  `simclr_last.pt`). Copy them into `/kaggle/working/outputs/` before the full command. Finished runs are skipped, and
  only the layer-wise analysis and the figures are computed (about half an hour on a GPU).
* **Limits.** A Kaggle session lasts at most 12 hours and the weekly GPU quota is about 30 hours; `/kaggle/working`
  is deleted when the session ends unless the version is saved, so download `outputs/` when it finishes.
* If the run is cut off, start it again: it resumes from `outputs/`.

## Run on a Slurm server

```bash
pip install -r requirements.txt          # once, inside your environment
mkdir -p logs
sbatch run.sbatch                        # edit the environment line (and partition, if needed) first
tail -f logs/ssl-vs-sup_<jobid>.out      # follow progress
squeue -u $USER                          # see your jobs
scancel <jobid>                          # stop it
```

* **Resumable.** SimCLR saves a checkpoint every 5 epochs, every finished run is written to `outputs/results.json`
  and every analysis number to `outputs/analysis.json`. If the job hits its time limit, run `sbatch run.sbatch` again
  and it continues where it stopped.
* **Data.** CIFAR-10 is downloaded into `./data` on the first run. Without internet, download
  https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz and extract it into `./data`.
* **Viewing results.** Open the notebook and run all cells: everything is loaded from `outputs/`, so it only extracts
  features and redraws the figures. Figures are also saved as PNG and PDF in `outputs/figures/`.
* **Test first.** `SMOKE=1 python run_all.py` runs the whole pipeline on tiny synthetic data in a few minutes
  (outputs go to `./outputs_smoke`).

## How long it takes

The reported results come from a run on a Kaggle T4 GPU (float16): SimCLR pre-training took about 3.3 hours
(500 epochs, 23 s per epoch) and the 63 evaluation runs (21 supervised, 21 linear probe, 21 fine-tuned) took about 6 hours,
roughly 9 hours of training in total. Re-running only the analysis (PCA, clustering, CKA, figures) takes a few minutes
once the networks exist.

## Settings (all in the configuration cell)

| Setting | Value | Source |
|---|---|---|
| Backbone | ResNet-18, CIFAR stem (3×3 conv, no max-pool), 11.2 M parameters | SimCLR paper, App. B.9 |
| SimCLR | τ = 0.5, batch 1,024, LARS lr 0.3 × batch/256, wd 1e-6, 10 warm-up epochs + cosine, 500 epochs | paper, Sec. 2.3 and App. B.9 |
| SimCLR augmentation | resized crop 0.08–1 + flip, colour jitter s = 0.5 (p = 0.8), grayscale p = 0.2, no blur | paper, App. A and B.9 |
| Projection head | 512 → 2048 → 128, dropped after pre-training | paper, Sec. 4.2 |
| Supervised / fine-tune augmentation | 4-px pad + random crop, flip | standard CIFAR practice |
| Supervised | SGD Nesterov, lr 0.1, wd 5e-4, batch 256, 100 passes over the labelled set (≥ 2,500 steps), cosine | standard |
| Linear probe | logistic regression (L-BFGS), L2 by 3-fold CV on the labelled subset | standard |
| Fine-tuning | LP-FT: head starts from the probe, whole network at lr 0.02 | Kumar et al., 2022 |
| Label subsets | class-balanced, nested (1 % ⊂ 5 % ⊂ …), seeds 0, 1, 2 | |
| DBSCAN | PCA to 32 dims, ε swept over the 5th–90th percentile of the k-distance curve, `min_samples` 10 and 50 | |

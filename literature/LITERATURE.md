# Main literature of the project (4 papers)

SimCLR versus supervised ResNet-18 on CIFAR-10, stage by stage. These are the four papers we use most. They are the only references in the report and are named on the motivation slide. Put the downloaded PDFs of these four papers in the shared folder named in the Google form.

1. **Chen, Kornblith, Norouzi, Hinton. A simple framework for contrastive learning of visual representations (SimCLR). ICML 2020.** arXiv:2002.05709.
   *Why:* the method we study. We train SimCLR (NT-Xent loss, augmentations, projection head, batch 1024, LARS, temperature 0.5) with the CIFAR-10 recipe from this paper.

2. **Alain, Bengio. Understanding intermediate layers using linear classifier probes. 2016.** arXiv:1610.01644.
   *Why:* our main stage-by-stage tool. A linear probe on each stage tells how much class information is there without changing the features. We also use it to evaluate SimCLR (model B).

3. **Kornblith, Norouzi, Lee, Hinton. Similarity of neural network representations revisited (CKA). ICML 2019.** arXiv:1905.00414.
   *Why:* the similarity measure for RQ3. We implement linear CKA and read it against a seed-to-seed noise floor.

4. **Grigg, Busbridge, Ramapuram, Webb. Do self-supervised and supervised methods learn similar visual representations? 2021.** arXiv:2110.00528.
   *Why:* closest prior work. They also compare contrastive and supervised networks layer by layer and find that the two diverge in the last layers. We add label budgets from 1 to 100 % and label-free tools (PCA, k-means, DBSCAN, NMI, ARI).

Other things we used (ResNet-18, CIFAR-10, k-means, DBSCAN, NMI, ARI, LP-FT, LARS and so on) are standard methods, named in the report without citation. scikit-learn was used only to check our own implementations.

## Checklist for the form
1. Download the four PDFs into one folder, together with the report, the slides export, the code (`proj/`) and the results (`outputs/`).
2. Give "anyone with the link can view" access and paste that link in the form.
3. Open the link in a private browser window to check it. Inadequate access means negative marking.

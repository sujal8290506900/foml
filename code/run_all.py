import matplotlib; matplotlib.use('Agg')

# ---------------------------------------------------------------------------
# # Supervised vs Self-Supervised Learning under Label Scarcity (CIFAR-10)
# 
# **Question.** When only a small fraction of CIFAR-10 images carry labels, is it better to train a network on those
# labels alone (supervised), or to first learn from *all* images without labels (SimCLR) and then use the labels?
# And *where inside the network* do the two kinds of training produce different features?
# 
# **Pipeline**
# 
# | Stage | What happens | Labels used? |
# |---|---|---|
# | 1. SimCLR pre-training | ResNet-18 learns from all 50,000 training images with the NT-Xent contrastive loss (τ = 0.5) | No |
# | 2. Three models per label budget | **A** supervised from scratch · **B** SimCLR + linear probe (frozen) · **C** SimCLR fine-tuned | Only the labelled subset |
# | 3. Evaluation | Accuracy on the 10,000 held-out test images, mean ± std over 3 label subsets | Test labels only for scoring |
# | 4. Layer-wise analysis | Per-stage linear probes, PCA, k-means, DBSCAN (NMI/ARI), CKA | Labels only to score |
# 
# Label budgets: **1, 5, 10, 20, 50, 80, 100 %** of the training set, class-balanced and nested (the 1 % subset is
# inside the 5 % subset, and so on), repeated for 3 seeds.
# 
# **Design decisions** (Chen et al., 2020, *A Simple Framework for Contrastive Learning of Visual Representations*)
# 
# | Setting | Value | Reason |
# |---|---|---|
# | Backbone | ResNet-18, CIFAR stem (3×3 stride-1 conv, no max-pool), ≈11.2 M parameters | 32×32 images; the paper's CIFAR-10 modification |
# | Temperature τ | 0.5 | Paper, App. B.9: optimal on CIFAR-10 for > 300 epochs, across batch sizes |
# | Batch size | 1,024 | Paper, App. B.9: best CIFAR-10 result |
# | Optimiser | LARS, lr = 0.3 × batch / 256, weight decay 1e-6, 10 warm-up epochs + cosine | Paper defaults |
# | Augmentation | random resized crop (0.08–1) + flip, colour jitter strength 0.5 (p = 0.8), grayscale p = 0.2, no blur | Paper, App. A and B.9 |
# | Projection head | 512 → 2048 → 128 MLP, discarded after pre-training | Paper, Sec. 4.2 |
# | Fine-tuning | Linear probe first, then the whole network at a small learning rate (LP-FT) | Kumar et al., 2022 |
# 
# Previous assignment (CNN on Rock–Paper–Scissors): `PASTE_YOUR_PREVIOUS_ASSIGNMENT_LINK_HERE`
# 
# **Running on the server.** Every expensive step saves its result to `outputs/` as soon as it finishes. If the job is
# stopped (time limit, pre-emption), simply run the notebook again: finished work is loaded, SimCLR resumes from its
# last checkpoint. Set `SMOKE=1` in the environment for a 2-minute end-to-end test on synthetic data.

# ---------------------------------------------------------------------------
# ## 1. Setup and configuration

# ---------------------------------------------------------------------------
# 1.1 Imports
# ---------------------------------------------------------------------------
import os, json, math, time, copy, random, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
display = print  # running as a script

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)

# ---------------------------------------------------------------------------
# 1.2 Configuration: every number the study depends on lives here
# ---------------------------------------------------------------------------
SMOKE = os.environ.get("SMOKE", "0") == "1"        # tiny synthetic run to test the code end to end

CFG = dict(
    data_dir=os.environ.get("DATA_DIR", "./data"),
    out_dir=os.environ.get("OUT_DIR", "./outputs"),
    label_percents=[1, 5, 10, 20, 50, 80, 100],
    seeds=[0, 1, 2],

    # ---- SimCLR pre-training (no labels) ----
    ssl_epochs=500,              # paper: tau=0.5 is optimal beyond 300 epochs on CIFAR-10
    ssl_bs=1024,
    ssl_tau=0.5,
    ssl_base_lr=0.3,             # lr = base_lr * batch / 256  (LARS)
    ssl_wd=1e-6,
    ssl_warmup_epochs=10,
    proj_hidden=2048, proj_dim=128,
    crop_scale=(0.08, 1.0), color_strength=0.5, jitter_p=0.8, gray_p=0.2,
    ckpt_every=5,                # epochs between resumable checkpoints
    knn_every=10, knn_k=200, knn_t=0.1, knn_queries=5000,   # label-using monitor, never used for decisions

    # ---- supervised training and fine-tuning ----
    sup_epochs=100,              # passes over the labelled subset ...
    sup_min_steps=2500,          # ... but never fewer than this many steps (tiny budgets)
    sup_bs=256, sup_lr=0.1, sup_wd=5e-4,
    ft_lr=0.02,                  # LP-FT: the whole network at a small learning rate
    probe_l2_grid=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],

    # ---- layer-wise analysis ----
    analysis_percents=[1, 10, 100],
    ckpt_seeds=[0, 1],           # checkpoints kept for these seeds (seed 1 gives the CKA noise floor)
    analysis_probe_n=10000,      # balanced training images used to fit per-stage probes
    dbscan_pca_dim=32, dbscan_min_samples=10, dbscan_min_samples_alt=50,
    dbscan_eps_pcts=[5, 10, 20, 30, 40, 50, 60, 70, 80, 90],   # eps = these percentiles of the k-distance curve
    hdbscan_min_cluster_size=50,
    compile=False,               # torch.compile: faster after a warm-up, optional
)

if SMOKE:
    CFG.update(label_percents=[10, 100], seeds=[0, 1], ssl_epochs=3, ssl_bs=128, ssl_warmup_epochs=1,
               ckpt_every=1, knn_every=1, knn_k=20, knn_queries=200, sup_epochs=2, sup_min_steps=20, sup_bs=64,
               analysis_percents=[10, 100], analysis_probe_n=600, dbscan_min_samples=5, dbscan_min_samples_alt=15,
               hdbscan_min_cluster_size=15,
               out_dir=os.environ.get("OUT_DIR", "./outputs_smoke"))

_override = os.environ.get("CFG_JSON")                  # optional, e.g. CFG_JSON='{"ssl_epochs": 200, "seeds": [0, 1]}'
if _override:
    CFG.update(json.loads(_override)); print("config overrides:", json.loads(_override))

OUT_DIR = CFG["out_dir"]
CKPT_DIR, FIG_DIR = os.path.join(OUT_DIR, "checkpoints"), os.path.join(OUT_DIR, "figures")
for d in (OUT_DIR, CKPT_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUDA = DEVICE.type == "cuda"
def _pick_amp():
    forced = os.environ.get("AMP_DTYPE")                 # optional: AMP_DTYPE=float16 or bfloat16
    if forced:
        return {"bfloat16": torch.bfloat16, "float16": torch.float16}[forced]
    # bfloat16 runs at full speed only from compute capability 8.0 (A100 and newer); older GPUs such as the T4 use float16
    return torch.bfloat16 if CUDA and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
AMP_DTYPE = _pick_amp()
if CUDA:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if CUDA:
        torch.cuda.manual_seed_all(seed)

print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)}, AMP {AMP_DTYPE})" if CUDA else ""))
print(f"torch {torch.__version__} | smoke test: {SMOKE} | outputs -> {os.path.abspath(OUT_DIR)}")

# ---------------------------------------------------------------------------
# 1.3 Plot style: one palette, used the same way in every figure
#     supervised = orange, SimCLR (frozen) = blue, SimCLR fine-tuned = aqua, baselines = grey.
#     Label budgets of one method are ordinal, so they use light -> dark steps of that method's hue.
# ---------------------------------------------------------------------------
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
C_SUP, C_SSL, C_FT, C_BASE = "#eb6834", "#2a78d6", "#1baf7a", "#898781"
RAMP = {"sup": ["#f3a07c", "#eb6834", "#b4471b"],     # 1 % -> 10 % -> 100 %
        "ft":  ["#6fcca9", "#1baf7a", "#11774f"]}
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.titlepad": 24, "axes.labelsize": 10.5, "axes.labelcolor": INK2, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
    "lines.linewidth": 2.0, "lines.markersize": 6.5, "legend.frameon": False, "legend.fontsize": 9.5,
    "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight",
})

def savefig(fig, name):
    """Save every figure as PNG (for slides) and PDF (for the report)."""
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"))
    plt.show()

def subtitle(ax, text):
    ax.text(0, 1.012, text, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")

# ---------------------------------------------------------------------------
# ## 2. Data
# 
# CIFAR-10: 50,000 training and 10,000 test images, 32×32 RGB, 10 balanced classes (5,000 training images each).
# All images are kept on the GPU as `uint8` (≈180 MB), so no data-loader is needed and augmentation runs on the GPU.
# The test set is used **only** for final scores.

# ---------------------------------------------------------------------------
# 2.1 Load CIFAR-10 (or a synthetic stand-in for the smoke test)
# ---------------------------------------------------------------------------
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

def synthetic_cifar(n_train=2000, n_test=1000, seed=0):
    """Ten classes of coloured shapes with noise: only for testing the code path."""
    g = np.random.RandomState(seed)
    def make(n):
        y = np.arange(n) % 10
        yy, xx = np.mgrid[:32, :32]
        x = np.zeros((n, 32, 32, 3), np.float32)
        for i, c in enumerate(y):
            cy, cx, r = g.randint(10, 22, 2).tolist() + [6 + c % 4]
            hue = np.array([(c * 37) % 255, (c * 91) % 255, (c * 151) % 255]) / 255
            mask = ((yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2) if c < 5 else ((abs(yy - cy) < r) & (abs(xx - cx) < r))
            x[i] = g.rand(32, 32, 3) * 0.3 + mask[..., None] * hue * 0.7
        return (np.clip(x, 0, 1) * 255).astype(np.uint8), y.astype(np.int64)
    (xtr, ytr), (xte, yte) = make(n_train), make(n_test)
    return xtr, ytr, xte, yte

def load_cifar10(root):
    import torchvision
    try:
        tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
        te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    except Exception as e:
        raise RuntimeError(f"Could not load CIFAR-10 into {root!r} ({e}). Download "
                           "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz, extract it there "
                           "(so that {root}/cifar-10-batches-py exists) and run again.")
    return tr.data, np.array(tr.targets), te.data, np.array(te.targets)

xtr, ytr, xte, yte = synthetic_cifar() if SMOKE else load_cifar10(CFG["data_dir"])
X_TRAIN = torch.from_numpy(xtr).permute(0, 3, 1, 2).contiguous().to(DEVICE)   # N x 3 x 32 x 32, uint8
X_TEST = torch.from_numpy(xte).permute(0, 3, 1, 2).contiguous().to(DEVICE)
Y_TRAIN_NP, Y_TEST_NP = ytr.astype(np.int64), yte.astype(np.int64)
Y_TRAIN, Y_TEST = torch.from_numpy(Y_TRAIN_NP).to(DEVICE), torch.from_numpy(Y_TEST_NP).to(DEVICE)
N_TRAIN, N_CLASSES = len(Y_TRAIN_NP), 10
print(f"train {tuple(X_TRAIN.shape)}  test {tuple(X_TEST.shape)}  per-class train counts: {np.bincount(Y_TRAIN_NP)}")

def to_float(x_uint8):
    return x_uint8.float().div_(255)

# ---------------------------------------------------------------------------
# 2.2 Class-balanced, nested label subsets
#     For a given seed, each class's images are shuffled once; a budget of p % takes the first p % of every class.
#     Hence 1 % ⊂ 5 % ⊂ ... ⊂ 100 %, and differences between budgets come only from adding labels.
# ---------------------------------------------------------------------------
def labelled_subset(pct, seed):
    rng = np.random.RandomState(1000 + seed)
    picked = []
    for c in range(N_CLASSES):
        ids = np.where(Y_TRAIN_NP == c)[0]
        rng.shuffle(ids)
        picked.append(ids[:max(1, int(round(len(ids) * pct / 100)))])
    return np.sort(np.concatenate(picked))

for p in CFG["label_percents"]:
    idx = labelled_subset(p, 0)
    print(f"{p:>4}% -> {len(idx):>6} labelled images ({len(idx) // N_CLASSES} per class)")
assert set(labelled_subset(CFG["label_percents"][0], 0)) <= set(labelled_subset(CFG["label_percents"][-1], 0))

# ---------------------------------------------------------------------------
# ## 3. Data augmentation on the GPU
# 
# Each image in a batch gets its **own** random parameters (crop box, flip, jitter factors), applied as batched tensor
# operations. This matches the torchvision transforms used in the paper but runs ~100× faster than a CPU loader.
# 
# * **SimCLR view** (paper recipe for CIFAR-10): random resized crop (area 0.08–1, aspect 3/4–4/3) + horizontal flip,
#   colour jitter with strength s = 0.5 (brightness/contrast/saturation 0.8s = 0.4, hue 0.2s = 0.1) applied with
#   p = 0.8 in random order, random grayscale p = 0.2, no Gaussian blur.
# * **Supervised view** (standard CIFAR practice, also used for fine-tuning): 4-pixel padding + random 32×32 crop,
#   horizontal flip.
# * **Evaluation**: no augmentation.

# ---------------------------------------------------------------------------
# 3.1 Batched colour operations (per-sample factors)
# ---------------------------------------------------------------------------
def _uniform(B, lo, hi, dev):
    return torch.empty(B, device=dev).uniform_(lo, hi)

def _gray(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

def _rgb_to_hsv(x):
    r, g, b = x.unbind(1)
    maxc, minc = x.max(1).values, x.min(1).values
    eqc, cr = maxc == minc, maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    crd = torch.where(eqc, ones, cr)
    rc, gc, bc = (maxc - r) / crd, (maxc - g) / crd, (maxc - b) / crd
    h = (maxc == r) * (bc - gc) + ((maxc == g) & (maxc != r)) * (2.0 + rc - bc) \
        + ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
    return torch.stack((torch.fmod(h / 6.0 + 1.0, 1.0), s, maxc), 1)

def _hsv_to_rgb(x):
    h, s, v = x.unbind(1)
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.to(torch.int64) % 6
    p, q, t = (v * (1 - s)).clamp(0, 1), (v * (1 - s * f)).clamp(0, 1), (v * (1 - s * (1 - f))).clamp(0, 1)
    mask = (i.unsqueeze(1) == torch.arange(6, device=x.device).view(1, -1, 1, 1)).to(x.dtype)   # B x 6 x H x W
    a = torch.stack((torch.stack((v, q, p, p, t, v), 1),
                     torch.stack((t, v, v, q, p, p), 1),
                     torch.stack((p, p, t, v, v, q), 1)), 1)                                      # B x 3 x 6 x H x W
    return (a * mask.unsqueeze(1)).sum(2)

def color_jitter(x, strength, p):
    """torchvision ColorJitter(0.8s, 0.8s, 0.8s, 0.2s) applied with probability p, factors drawn per image,
    the four operations in a random order (the order is shared by the batch)."""
    B, dev = x.size(0), x.device
    b = c = s = 0.8 * strength
    h = 0.2 * strength
    y = x
    for op in torch.randperm(4).tolist():
        if op == 0:      # brightness
            y = (y * _uniform(B, 1 - b, 1 + b, dev).view(-1, 1, 1, 1)).clamp(0, 1)
        elif op == 1:    # contrast: blend with the image's mean grey level
            m = _gray(y).mean((1, 2, 3), keepdim=True)
            y = ((y - m) * _uniform(B, 1 - c, 1 + c, dev).view(-1, 1, 1, 1) + m).clamp(0, 1)
        elif op == 2:    # saturation: blend with the grey image
            g = _gray(y)
            y = ((y - g) * _uniform(B, 1 - s, 1 + s, dev).view(-1, 1, 1, 1) + g).clamp(0, 1)
        else:            # hue: rotate the H channel
            hsv = _rgb_to_hsv(y)
            hsv = torch.cat([torch.remainder(hsv[:, :1] + _uniform(B, -h, h, dev).view(-1, 1, 1, 1), 1.0),
                             hsv[:, 1:]], 1)
            y = _hsv_to_rgb(hsv)
    apply = (torch.rand(B, device=dev) < p).view(-1, 1, 1, 1)
    return torch.where(apply, y, x)

def random_grayscale(x, p):
    apply = (torch.rand(x.size(0), device=x.device) < p).view(-1, 1, 1, 1)
    return torch.where(apply, _gray(x).expand_as(x), x)

# ---------------------------------------------------------------------------
# 3.2 Geometric operations and the two augmentation pipelines
# ---------------------------------------------------------------------------
def random_resized_crop_flip(x, scale, ratio=(3 / 4, 4 / 3)):
    """Per-image crop box (area fraction in `scale`, aspect ratio in `ratio`) resized back to 32x32, plus a
    50 % horizontal flip, done with one affine grid_sample."""
    B, dev = x.size(0), x.device
    area = _uniform(B, *scale, dev)
    log_r = _uniform(B, math.log(ratio[0]), math.log(ratio[1]), dev)
    w = torch.sqrt(area * torch.exp(log_r)).clamp(max=1.0)        # crop width / image width
    h = torch.sqrt(area / torch.exp(log_r)).clamp(max=1.0)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = w * flip, h
    theta[:, 0, 2] = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)  # centre keeps the box inside the image
    theta[:, 1, 2] = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

def pad_crop_flip(x, pad=4):
    """Standard CIFAR augmentation: zero-pad by 4, take a random 32x32 crop, flip with p = 0.5 (exact, no resampling)."""
    B, C, H, W = x.shape
    dev = x.device
    xp = F.pad(x, (pad, pad, pad, pad))
    oy, ox = torch.randint(0, 2 * pad + 1, (B,), device=dev), torch.randint(0, 2 * pad + 1, (B,), device=dev)
    ar_h, ar_w = torch.arange(H, device=dev), torch.arange(W, device=dev)
    rows = (oy.view(B, 1) + ar_h).view(B, 1, H, 1).expand(B, C, H, W + 2 * pad)
    x = xp.gather(2, rows)
    cols = (ox.view(B, 1) + ar_w).view(B, 1, 1, W).expand(B, C, H, W)
    x = x.gather(3, cols)
    flip = (torch.rand(B, device=dev) < 0.5).view(-1, 1, 1, 1)
    return torch.where(flip, x.flip(3), x)

def simclr_view(x):
    x = random_resized_crop_flip(x, CFG["crop_scale"])
    x = color_jitter(x, CFG["color_strength"], CFG["jitter_p"])
    return random_grayscale(x, CFG["gray_p"]).clamp(0, 1)

def supervised_view(x):
    return pad_crop_flip(x)

# ---------------------------------------------------------------------------
# 3.3 Look at the augmentations (sanity check)
# ---------------------------------------------------------------------------
def show_views(n=6, seed=3):
    torch.manual_seed(seed)
    idx = torch.tensor([int(np.where(Y_TEST_NP == c)[0][0]) for c in range(n)], device=DEVICE)
    x = to_float(X_TEST[idx])
    cols = [("original", x), ("SimCLR view 1", simclr_view(x)), ("SimCLR view 2", simclr_view(x)),
            ("supervised view", supervised_view(x))]
    fig, axs = plt.subplots(n, len(cols), figsize=(1.55 * len(cols), 1.55 * n))
    for j, (name, imgs) in enumerate(cols):
        for i in range(n):
            ax = axs[i, j]
            ax.imshow(imgs[i].permute(1, 2, 0).float().cpu().numpy(), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=9.5, loc="center", fontweight="normal", color=INK2)
            if j == 0:
                ax.set_ylabel(CLASSES[int(Y_TEST_NP[idx[i].item()])], fontsize=9, color=INK2)
    fig.suptitle("Two SimCLR views of one image must be recognised as the same image", x=0.02, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.tight_layout()
    savefig(fig, "fig02_augmentations")

show_views()

# ---------------------------------------------------------------------------
# ## 4. Model: ResNet-18 for 32×32 images
# 
# The ImageNet ResNet starts with a 7×7 stride-2 convolution and a max-pool, which would shrink a 32×32 image to 8×8
# before the first stage. The CIFAR variant (used by the SimCLR paper on CIFAR-10) replaces this with a 3×3 stride-1
# convolution and no max-pool, so the four stages see 32×32, 16×16, 8×8 and 4×4 maps with 64, 128, 256 and 512
# channels. `stage_features` returns the global-average-pooled output of every stage for the layer-wise analysis.

# ---------------------------------------------------------------------------
# 4.1 ResNet-18 (CIFAR stem), classifier and SimCLR model
# ---------------------------------------------------------------------------
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        nn.init.zeros_(self.bn2.weight)   # each block starts as the identity ("zero-init residual")
        self.shortcut = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))

class ResNet18(nn.Module):
    """Encoder only: image in [0, 1] -> 512-d feature (the classifier head is separate)."""
    widths = (64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        stages, cin = [], 64
        for i, w in enumerate(self.widths):
            stride = 1 if i == 0 else 2
            stages.append(nn.Sequential(BasicBlock(cin, w, stride), BasicBlock(w, w, 1)))
            cin = w
        self.stages = nn.ModuleList(stages)
        self.out_dim = cin
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.stem((x - self.mean) / self.std)
        for st in self.stages:
            x = st(x)
        return x.mean((2, 3))

    def stage_features(self, x):
        x = self.stem((x - self.mean) / self.std)
        feats = []
        for st in self.stages:
            x = st(x)
            feats.append(x.mean((2, 3)))
        return feats

class Classifier(nn.Module):
    def __init__(self, encoder, n_classes=N_CLASSES):
        super().__init__()
        self.encoder, self.head = encoder, nn.Linear(encoder.out_dim, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))

class SimCLR(nn.Module):
    def __init__(self, hidden, out):
        super().__init__()
        self.encoder = ResNet18()
        d = self.encoder.out_dim
        self.projector = nn.Sequential(nn.Linear(d, hidden, bias=False), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                                       nn.Linear(hidden, out))

    def forward(self, x):
        return self.projector(self.encoder(x))

def n_params(m):
    return sum(p.numel() for p in m.parameters())

print(f"ResNet-18 encoder: {n_params(ResNet18()) / 1e6:.2f} M parameters | "
      f"+ 10-class head: {n_params(Classifier(ResNet18())) / 1e6:.2f} M | "
      f"+ SimCLR projection head: {n_params(SimCLR(CFG['proj_hidden'], CFG['proj_dim'])) / 1e6:.2f} M")

# ---------------------------------------------------------------------------
# 4.2 Training utilities: mixed precision, LARS, learning-rate schedule, feature extraction, evaluation
# ---------------------------------------------------------------------------
def autocast():
    return torch.autocast("cuda", dtype=AMP_DTYPE) if CUDA else torch.autocast("cpu", enabled=False)

def make_scaler():
    """A GradScaler is only needed for float16; bfloat16 has the range of float32."""
    return torch.amp.GradScaler("cuda", enabled=CUDA and AMP_DTYPE == torch.float16)

def prepare(model):
    model = model.to(DEVICE)
    return model.to(memory_format=torch.channels_last) if CUDA else model

def maybe_compile(model):
    return torch.compile(model) if CFG["compile"] and CUDA else model

class LARS(torch.optim.Optimizer):
    """Layer-wise Adaptive Rate Scaling (You et al., 2017), as used by SimCLR.
    Weight matrices get weight decay and a trust ratio eta*||w||/||g||; biases and BatchNorm parameters get neither."""
    def __init__(self, params, lr, momentum=0.9, weight_decay=0.0, eta=0.001):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta, lars=True))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                d = p.grad
                if g["lars"]:
                    d = d.add(p, alpha=g["weight_decay"])
                    w_norm, d_norm = torch.norm(p), torch.norm(d)
                    trust = torch.where((w_norm > 0) & (d_norm > 0), g["eta"] * w_norm / d_norm, torch.ones_like(w_norm))
                    d = d.mul(trust)
                buf = self.state[p].get("mu")
                if buf is None:
                    buf = self.state[p]["mu"] = torch.zeros_like(p)
                buf.mul_(g["momentum"]).add_(d)
                p.add_(buf, alpha=-g["lr"])

def split_decay(model):
    """Parameters with >1 dimension (conv / linear weights) vs biases and BatchNorm parameters."""
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return decay, no_decay

def warmup_cosine(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

@torch.no_grad()
def extract(encoder, x_uint8, stages=False, bs=1024):
    """Features of clean (un-augmented) images, eval mode, float32. stages=True -> list of 4 pooled stage outputs."""
    encoder.eval()
    out = None
    for i in range(0, len(x_uint8), bs):
        x = to_float(x_uint8[i:i + bs])
        x = x.contiguous(memory_format=torch.channels_last) if CUDA else x
        with autocast():
            f = encoder.stage_features(x) if stages else [encoder(x)]
        f = [t.float() for t in f]
        out = [[t] for t in f] if out is None else [o + [t] for o, t in zip(out, f)]
    out = [torch.cat(o) for o in out]
    return out if stages else out[0]

@torch.no_grad()
def evaluate(model, x_uint8=None, y=None, bs=1024):
    x_uint8 = X_TEST if x_uint8 is None else x_uint8
    y = Y_TEST if y is None else y
    model.eval()
    correct = 0
    for i in range(0, len(x_uint8), bs):
        x = to_float(x_uint8[i:i + bs])
        x = x.contiguous(memory_format=torch.channels_last) if CUDA else x
        with autocast():
            correct += (model(x).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x_uint8)

def fmt_time(sec):
    return f"{sec / 3600:.1f} h" if sec > 5400 else f"{sec / 60:.1f} min"

# ---------------------------------------------------------------------------
# ## 5. Stage 1 — SimCLR pre-training (no labels)
# 
# For a batch of N images, two random views are made (2N images). Each view's 128-d projection `z` is L2-normalised.
# For a positive pair (i, j) the **NT-Xent** loss (paper, Eq. 1) is
# 
# $$\ell_{i,j} = -\log \frac{\exp(\mathrm{sim}(z_i, z_j)/\tau)}{\sum_{k \ne i} \exp(\mathrm{sim}(z_i, z_k)/\tau)}$$
# 
# averaged over all 2N views: a softmax cross-entropy whose correct "class" is the other view of the same image and
# whose 2N − 2 wrong "classes" are the views of every other image. With τ = 0.5 the push-apart effort is spread over
# many negatives instead of concentrating on the hardest one, which matters on CIFAR-10 where about 1 in 10 negatives
# belongs to the same class as the anchor.
# 
# **Monitor.** Every few epochs a weighted k-NN classifier (k = 200) on the frozen features predicts the labels of
# 5,000 *training* images from the remaining 45,000. It is only a progress indicator: it never changes the training
# and never touches the test set.

# ---------------------------------------------------------------------------
# 5.1 NT-Xent loss and the k-NN monitor
# ---------------------------------------------------------------------------
def nt_xent(z1, z2, tau):
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)        # 2N x d, unit length -> dot product = cosine
    n = z1.size(0)
    logits = z @ z.t() / tau
    logits.fill_diagonal_(float("-inf"))                      # a view is never its own negative
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)   # index of the other view
    return F.cross_entropy(logits, target)

KNN_QUERY = torch.from_numpy(np.random.RandomState(7).permutation(N_TRAIN)[:CFG["knn_queries"]]).to(DEVICE)
KNN_BANK = torch.from_numpy(np.setdiff1d(np.arange(N_TRAIN), KNN_QUERY.cpu().numpy())).to(DEVICE)

@torch.no_grad()
def knn_monitor(encoder):
    """Weighted k-NN (Wu et al., 2018) on training images only."""
    f = F.normalize(extract(encoder, X_TRAIN), dim=1)
    bank, qry = f[KNN_BANK], f[KNN_QUERY]
    yb, yq = Y_TRAIN[KNN_BANK], Y_TRAIN[KNN_QUERY]
    k = min(CFG["knn_k"], len(KNN_BANK))
    correct = 0
    for i in range(0, len(qry), 1000):
        sim = qry[i:i + 1000] @ bank.t()
        w, nn_idx = sim.topk(k, dim=1)
        votes = torch.zeros(len(w), N_CLASSES, device=DEVICE)
        votes.scatter_add_(1, yb[nn_idx], (w / CFG["knn_t"]).exp())
        correct += (votes.argmax(1) == yq[i:i + 1000]).sum().item()
    return correct / len(qry)

# ---------------------------------------------------------------------------
# 5.2 Resumable SimCLR training loop
# ---------------------------------------------------------------------------
SSL_CKPT = os.path.join(CKPT_DIR, "simclr_last.pt")
SSL_FINAL = os.path.join(CKPT_DIR, "simclr_encoder.pt")
SSL_HIST = os.path.join(OUT_DIR, "simclr_history.json")

def pretrain_simclr():
    seed_everything(0)
    model = prepare(SimCLR(CFG["proj_hidden"], CFG["proj_dim"]))
    bs, epochs = CFG["ssl_bs"], CFG["ssl_epochs"]
    steps_per_epoch = N_TRAIN // bs                                 # drop the last incomplete batch
    total, warmup = epochs * steps_per_epoch, CFG["ssl_warmup_epochs"] * steps_per_epoch
    lr = CFG["ssl_base_lr"] * bs / 256
    decay, no_decay = split_decay(model)
    opt = LARS([{"params": decay, "weight_decay": CFG["ssl_wd"], "lars": True},
                {"params": no_decay, "weight_decay": 0.0, "lars": False}], lr=lr)
    scaler = make_scaler()
    hist = dict(epoch=[], loss=[], lr=[], knn_epoch=[], knn=[], sec_per_epoch=[])
    start = 0
    if os.path.exists(SSL_CKPT):                                    # resume
        ck = torch.load(SSL_CKPT, map_location=DEVICE)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        hist, start = ck["hist"], ck["epoch"]
        torch.set_rng_state(ck["rng_cpu"])
        if CUDA and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        print(f"resuming SimCLR from epoch {start}/{epochs}")
    step_model = maybe_compile(model)
    print(f"SimCLR: {epochs} epochs x {steps_per_epoch} steps, batch {bs} (={2 * bs} views), "
          f"LARS lr {lr:.2f}, tau {CFG['ssl_tau']}")

    for ep in range(start, epochs):
        model.train()
        t0, run_loss = time.time(), torch.zeros((), device=DEVICE)
        perm = torch.randperm(N_TRAIN, device=DEVICE)
        for it in range(steps_per_epoch):
            step = ep * steps_per_epoch + it
            for g in opt.param_groups:
                g["lr"] = lr * warmup_cosine(step, total, warmup)
            x = to_float(X_TRAIN[perm[it * bs:(it + 1) * bs]])
            x1, x2 = simclr_view(x), simclr_view(x)
            if CUDA:
                x1, x2 = x1.contiguous(memory_format=torch.channels_last), x2.contiguous(memory_format=torch.channels_last)
            with autocast():
                z = step_model(torch.cat([x1, x2]))                 # one forward pass: BN sees both views
            loss = nt_xent(z[:bs], z[bs:], CFG["ssl_tau"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            run_loss += loss.detach()
        sec = time.time() - t0
        hist["epoch"].append(ep + 1); hist["loss"].append(run_loss.item() / steps_per_epoch)
        hist["lr"].append(opt.param_groups[0]["lr"]); hist["sec_per_epoch"].append(sec)
        msg = f"epoch {ep + 1:>4}/{epochs}  loss {hist['loss'][-1]:.4f}  {sec:.1f}s"
        if (ep + 1) % CFG["knn_every"] == 0 or ep + 1 == epochs:
            acc = knn_monitor(model.encoder)
            hist["knn_epoch"].append(ep + 1); hist["knn"].append(acc)
            msg += f"  kNN monitor {acc:.3f}"
        if ep == start:
            msg += f"  (ETA {fmt_time(sec * (epochs - ep - 1))})"
        print(msg, flush=True)
        if (ep + 1) % CFG["ckpt_every"] == 0 or ep + 1 == epochs:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            hist=hist, epoch=ep + 1, rng_cpu=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state() if CUDA else None), SSL_CKPT + ".tmp")
            os.replace(SSL_CKPT + ".tmp", SSL_CKPT)                 # atomic: a crash never leaves a broken file
    torch.save(model.encoder.state_dict(), SSL_FINAL)
    with open(SSL_HIST, "w") as fh:
        json.dump(hist, fh)
    return model.encoder

def load_simclr_encoder():
    if not os.path.exists(SSL_FINAL):
        t0 = time.time()
        pretrain_simclr()
        print(f"SimCLR pre-training finished in {fmt_time(time.time() - t0)}")
    enc = prepare(ResNet18())
    enc.load_state_dict(torch.load(SSL_FINAL, map_location=DEVICE))
    return enc.eval()

SSL_ENCODER = load_simclr_encoder()
if os.environ.get("STOP_AFTER_SIMCLR", "0") == "1":      # lets SimCLR run in a session of its own
    print("STOP_AFTER_SIMCLR=1: SimCLR is finished, stopping here.")
    raise SystemExit

# ---------------------------------------------------------------------------
# 5.3 Pre-training curves
# ---------------------------------------------------------------------------
def plot_ssl_history():
    with open(SSL_HIST) as fh:
        h = json.load(fh)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axs[0]
    ax.plot(h["epoch"], h["loss"], color=C_SSL)
    ax.set_title("NT-Xent loss"); subtitle(ax, "per epoch, lower = views of the same image are easier to match")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    ax = axs[1]
    acc = np.array(h["knn"]) * 100
    ax.plot(h["knn_epoch"], acc, color=C_SSL, marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.annotate(f"{acc[-1]:.1f}%", (h["knn_epoch"][-1], acc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9.5, color=INK)
    ax.set_title("k-NN monitor accuracy")
    subtitle(ax, f"{len(KNN_BANK):,} training images as memory, {len(KNN_QUERY):,} training images as queries")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)")
    for ax in axs:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    savefig(fig, "fig03_simclr_training")
    print(f"mean time per epoch: {np.mean(h['sec_per_epoch']):.1f}s")

plot_ssl_history()

# ---------------------------------------------------------------------------
# ## 6. Stage 2 — the three models
# 
# | | Model | Starts from | Trains | Loss |
# |---|---|---|---|---|
# | **A** | Supervised | random weights | whole network on the labelled subset | cross-entropy |
# | **B** | SimCLR + linear probe | SimCLR encoder, **frozen** | one linear layer (multinomial logistic regression) | cross-entropy + L2 |
# | **C** | SimCLR fine-tuned | SimCLR encoder + model B's linear layer | whole network, small learning rate | cross-entropy |
# 
# * **A and C** share everything except the starting weights (same augmentation, steps, batch size, optimiser), so
#   their difference is the value of unlabelled pre-training.
# * **B** is fitted on clean-image features with L-BFGS; its L2 strength is chosen by 3-fold cross-validation **on
#   the labelled subset only**.
# * **C** uses LP-FT (Kumar et al., 2022): starting the head from the probe instead of random weights stops the first
#   large, random gradients from damaging the pre-trained features.
# * Training length: 100 passes over the labelled subset, at least 2,500 steps (so the 1 % runs are not cut short).
#   SGD with Nesterov momentum, weight decay 5e-4, warm-up then cosine decay.

# ---------------------------------------------------------------------------
# 6.1 Supervised training loop (used by model A and model C)
# ---------------------------------------------------------------------------
def sup_steps(n_labelled):
    return max(CFG["sup_min_steps"], int(CFG["sup_epochs"] * n_labelled / CFG["sup_bs"]))

def batch_stream(idx, bs):
    """Endless stream of batches: shuffle the labelled set, walk through it, reshuffle."""
    idx = torch.as_tensor(idx, device=DEVICE)
    while True:
        perm = idx[torch.randperm(len(idx), device=DEVICE)]
        if len(perm) < bs:
            perm = perm.repeat(math.ceil(bs / len(perm)))
        for i in range(0, len(perm) - bs + 1, bs):
            yield perm[i:i + bs]

def train_classifier(model, lab_idx, lr, tag):
    model = prepare(model)
    steps, bs = sup_steps(len(lab_idx)), CFG["sup_bs"]
    decay, no_decay = split_decay(model)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": CFG["sup_wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                          lr=lr, momentum=0.9, nesterov=True)
    scaler = make_scaler()
    warmup = max(1, int(0.03 * steps))
    step_model = maybe_compile(model)
    model.train()
    stream = batch_stream(lab_idx, bs)
    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * warmup_cosine(step, steps, warmup)
        b = next(stream)
        x = supervised_view(to_float(X_TRAIN[b]))
        x = x.contiguous(memory_format=torch.channels_last) if CUDA else x
        with autocast():
            loss = F.cross_entropy(step_model(x).float(), Y_TRAIN[b])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        if step == 199:
            print(f"   {tag}: {steps} steps, ETA {fmt_time((time.time() - t0) / 200 * steps)}", flush=True)
    return model

# ---------------------------------------------------------------------------
# 6.2 Linear probe: multinomial logistic regression on the GPU, L2 chosen by cross-validation
# ---------------------------------------------------------------------------
def fit_logreg(X, y, l2, max_iter=300):
    W = torch.zeros(X.size(1), N_CLASSES, device=X.device, requires_grad=True)
    b = torch.zeros(N_CLASSES, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()

def stratified_folds(y_np, k, seed):
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y_np):
        ids = np.where(y_np == c)[0]
        rng.shuffle(ids)
        for i, chunk in enumerate(np.array_split(ids, k)):
            folds[i].extend(chunk.tolist())
    return [np.array(f) for f in folds]

def linear_probe(Ftr, ytr, Fte, yte, seed=0, k=3):
    """Standardise with training statistics, pick L2 by k-fold CV on the training part, refit, score.
    Returns test accuracy, chosen L2, and (W, b) mapped back to un-standardised features."""
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Xtr, Xte = (Ftr - mu) / sd, (Fte - mu) / sd
    y_np = ytr.cpu().numpy()
    folds = stratified_folds(y_np, k, seed) if np.bincount(y_np).min() >= k else None
    best_l2, best = CFG["probe_l2_grid"][len(CFG["probe_l2_grid"]) // 2], -1.0
    if folds is not None:
        for l2 in CFG["probe_l2_grid"]:
            accs = []
            for i in range(k):
                va = torch.as_tensor(folds[i], device=Xtr.device)
                tr = torch.as_tensor(np.concatenate([folds[j] for j in range(k) if j != i]), device=Xtr.device)
                W, b = fit_logreg(Xtr[tr], ytr[tr], l2, max_iter=150)
                accs.append(((Xtr[va] @ W + b).argmax(1) == ytr[va]).float().mean().item())
            if np.mean(accs) > best:
                best, best_l2 = np.mean(accs), l2
    W, b = fit_logreg(Xtr, ytr, best_l2)
    acc = ((Xte @ W + b).argmax(1) == yte).float().mean().item()
    W_raw, b_raw = W / sd.view(-1, 1), b - (mu / sd) @ W
    return acc, best_l2, (W_raw, b_raw)

# ---------------------------------------------------------------------------
# ## 7. Run the study (resumable)
# 
# Loop order: seed → budget → model. After seed 0 finishes you already have one complete accuracy curve.
# Every result is written to `outputs/results.json` the moment it exists; re-running skips everything already done.
# Checkpoints are kept for the budgets and seeds used by the layer-wise analysis.

# ---------------------------------------------------------------------------
# 7.1 Results store
# ---------------------------------------------------------------------------
RESULTS_PATH = os.path.join(OUT_DIR, "results.json")
RESULTS = json.load(open(RESULTS_PATH)) if os.path.exists(RESULTS_PATH) else {}
print(f"{len(RESULTS)} finished runs found in {RESULTS_PATH}")

def rkey(method, pct, seed):
    return f"{method}|{pct}|{seed}"

def save_result(key, **rec):
    RESULTS[key] = rec
    with open(RESULTS_PATH + ".tmp", "w") as fh:
        json.dump(RESULTS, fh, indent=1)
    os.replace(RESULTS_PATH + ".tmp", RESULTS_PATH)

def ckpt_path(method, pct, seed):
    return os.path.join(CKPT_DIR, f"{method}_p{pct}_s{seed}.pt")

def keep_ckpt(pct, seed):
    return pct in CFG["analysis_percents"] and seed in CFG["ckpt_seeds"]

# ---------------------------------------------------------------------------
# 7.2 Main loop
# ---------------------------------------------------------------------------
SSL_FTR = extract(SSL_ENCODER, X_TRAIN)      # frozen SimCLR features of clean images, computed once
SSL_FTE = extract(SSL_ENCODER, X_TEST)
T_START = time.time()

for seed in CFG["seeds"]:
    for pct in CFG["label_percents"]:
        lab = labelled_subset(pct, seed)
        lab_t = torch.as_tensor(lab, device=DEVICE)
        head = f"[seed {seed} | {pct:>3}% = {len(lab):>5} labels]"

        # ---- A: supervised from scratch ----
        k = rkey("supervised", pct, seed)
        if k not in RESULTS:
            seed_everything(seed); t0 = time.time()
            model = train_classifier(Classifier(ResNet18()), lab, CFG["sup_lr"], f"{head} supervised")
            acc = evaluate(model)
            save_result(k, acc=acc, n_labels=len(lab), minutes=(time.time() - t0) / 60)
            if keep_ckpt(pct, seed):
                torch.save(model.state_dict(), ckpt_path("supervised", pct, seed))
            print(f"{head} supervised      acc {acc:.4f}  ({fmt_time(time.time() - t0)})", flush=True)
            del model

        # ---- B: SimCLR + linear probe (frozen encoder) ----
        k = rkey("ssl_linear", pct, seed)
        probe_file = os.path.join(CKPT_DIR, f"probe_p{pct}_s{seed}.pt")
        if k not in RESULTS or not os.path.exists(probe_file):
            t0 = time.time()
            acc, l2, (W, b) = linear_probe(SSL_FTR[lab_t], Y_TRAIN[lab_t], SSL_FTE, Y_TEST, seed=seed)
            torch.save(dict(W=W.cpu(), b=b.cpu()), probe_file)
            save_result(k, acc=acc, n_labels=len(lab), l2=l2, minutes=(time.time() - t0) / 60)
            print(f"{head} SimCLR + probe  acc {acc:.4f}  (L2 {l2:g})", flush=True)

        # ---- C: SimCLR fine-tuned (LP-FT) ----
        k = rkey("ssl_finetune", pct, seed)
        if k not in RESULTS:
            seed_everything(seed); t0 = time.time()
            model = Classifier(copy.deepcopy(SSL_ENCODER))
            pr = torch.load(probe_file)
            with torch.no_grad():
                model.head.weight.copy_(pr["W"].t()); model.head.bias.copy_(pr["b"])
            model = train_classifier(model, lab, CFG["ft_lr"], f"{head} fine-tune")
            acc = evaluate(model)
            save_result(k, acc=acc, n_labels=len(lab), minutes=(time.time() - t0) / 60)
            if keep_ckpt(pct, seed):
                torch.save(model.state_dict(), ckpt_path("ssl_finetune", pct, seed))
            print(f"{head} SimCLR fine-tune acc {acc:.4f}  ({fmt_time(time.time() - t0)})", flush=True)
            del model
        if CUDA:
            torch.cuda.empty_cache()

print(f"\nAll runs done ({fmt_time(time.time() - T_START)} this session); {len(RESULTS)} results in {RESULTS_PATH}")

# ---------------------------------------------------------------------------
# ## 8. Results — accuracy against label budget
# 
# Mean ± standard deviation over the 3 label subsets. The gain panel uses **paired** differences: for each seed the
# supervised and SimCLR models saw exactly the same labelled images, so the difference is computed per seed first.

# ---------------------------------------------------------------------------
# 8.1 Results table
# ---------------------------------------------------------------------------
METHODS = ["supervised", "ssl_linear", "ssl_finetune"]
M_LABEL = {"supervised": "A · Supervised (from scratch)", "ssl_linear": "B · SimCLR + linear probe",
           "ssl_finetune": "C · SimCLR fine-tuned"}
M_SHORT = {"supervised": "Supervised", "ssl_linear": "SimCLR + probe", "ssl_finetune": "SimCLR fine-tuned"}
M_COLOR = {"supervised": C_SUP, "ssl_linear": C_SSL, "ssl_finetune": C_FT}
M_MARK = {"supervised": "o", "ssl_linear": "s", "ssl_finetune": "D"}

rows = [dict(method=m, pct=int(p), seed=int(s), acc=r["acc"] * 100, n_labels=r["n_labels"])
        for key, r in RESULTS.items() for m, p, s in [key.split("|")]]
DF = pd.DataFrame(rows)
PCTS = [p for p in CFG["label_percents"] if p in set(DF.pct)]

summary = (DF.groupby(["pct", "method"]).acc.agg(["mean", "std", "count"]).reset_index())
table = summary.assign(cell=lambda d: d["mean"].map("{:.2f}".format) + " ± " + d["std"].fillna(0).map("{:.2f}".format))
table = table.pivot(index="pct", columns="method", values="cell")[METHODS].rename(columns=M_LABEL)
table.index = [f"{p}% ({int(DF[DF.pct == p].n_labels.iloc[0]):,} labels)" for p in table.index]
table.index.name = "label budget"
display(table)
table.to_csv(os.path.join(OUT_DIR, "results_table.csv"))

def paired_gain(method):
    a = DF[DF.method == method].set_index(["pct", "seed"]).acc
    b = DF[DF.method == "supervised"].set_index(["pct", "seed"]).acc
    d = (a - b).dropna().reset_index()
    return d.groupby("pct").acc.agg(["mean", "std"]).reindex(PCTS)

# ---------------------------------------------------------------------------
# 8.2 Figure 1: accuracy vs label budget, and gain over supervised
#     The x axis is categorical (evenly spaced budgets) so that 1 %, 5 % and 10 % are as readable as 80 % and 100 %.
# ---------------------------------------------------------------------------
def plot_main():
    xs = np.arange(len(PCTS))
    xt = [f"{p}%\n{int(DF[DF.pct == p].n_labels.iloc[0]):,}" for p in PCTS]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.5))

    ax = axs[0]
    ends = []
    for m in METHODS:
        s = summary[summary.method == m].set_index("pct").reindex(PCTS)
        mu, sd = s["mean"].values, s["std"].fillna(0).values
        ax.fill_between(xs, mu - sd, mu + sd, color=M_COLOR[m], alpha=0.14, linewidth=0)
        ax.plot(xs, mu, color=M_COLOR[m], marker=M_MARK[m], markeredgecolor=SURFACE, markeredgewidth=1.3,
                label=M_LABEL[m], zorder=3)
        ends.append([mu[-1], m])
    # direct labels at the right end, nudged apart so they never overlap
    # direct labels at the right end: keep them at least `gap` apart and inside the plot
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)
    ends.sort()
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = float(np.mean(ys) - np.mean([e[0] for e in ends]))      # keep the group centred on the true ends
    ys = [y - shift for y in ys]
    over = max(0.0, ys[-1] - (hi - 0.02 * (hi - lo)))
    ys = [y - over for y in ys]
    for y, (_, m) in zip(ys, ends):
        ax.annotate(M_SHORT[m], (xs[-1], y), xytext=(12, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=INK2, annotation_clip=False)
    ax.set_xticks(xs, xt); ax.set_xlim(-0.3, len(xs) - 1 + 1.0)
    ax.set_xlabel("labelled training images (share and count)"); ax.set_ylabel("test accuracy (%)")
    ax.set_title("Test accuracy against label budget")
    subtitle(ax, "ResNet-18 on CIFAR-10 · line = mean, band = ± 1 std over 3 label subsets")
    ax.spines["right"].set_visible(False)

    ax = axs[1]
    w = 0.36
    for j, m in enumerate(["ssl_linear", "ssl_finetune"]):
        g = paired_gain(m)
        ax.bar(xs + (j - 0.5) * w, g["mean"].values, width=w - 0.04, color=M_COLOR[m], label=M_SHORT[m],
               yerr=g["std"].fillna(0).values, error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2.5), zorder=3)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(xs, [f"{p}%" for p in PCTS])
    ax.set_xlabel("label budget"); ax.set_ylabel("gain over supervised (percentage points)")
    ax.set_title("What unlabelled pre-training adds")
    subtitle(ax, "paired per seed · bar = mean, whisker = ± 1 std · below 0 = supervised is better")

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    savefig(fig, "fig01_accuracy_vs_labels")

plot_main()

# ---------------------------------------------------------------------------
# 8.3 Plain-language summary (the numbers decide; nothing here is pre-written)
# ---------------------------------------------------------------------------
for m in ["ssl_linear", "ssl_finetune"]:
    g = paired_gain(m)
    print(f"\n{M_LABEL[m]} minus supervised (paired, percentage points):")
    for p, r in g.iterrows():
        sd = 0 if np.isnan(r["std"]) else r["std"]
        verdict = ("better" if r["mean"] - sd > 0 else "worse" if r["mean"] + sd < 0 else "within ±1 std (no clear winner)")
        print(f"   {p:>3}%: {r['mean']:+6.2f} ± {sd:.2f}  -> {verdict}")

# ---------------------------------------------------------------------------
# ## 9. Layer-wise analysis — where do the representations differ?
# 
# For every network we take the global-average-pooled output of each of the four ResNet stages on the 10,000 test
# images and ask:
# 
# | Tool | Labels? | Question |
# |---|---|---|
# | Linear probe per stage | yes (to fit) | How linearly separable are the classes at this depth? |
# | PCA | no | How many directions do the features really use? |
# | k-means (k = 10) | only to score | Do the features fall into 10 groups that match the classes? |
# | DBSCAN / HDBSCAN | only to score | Are there density-separated clusters, and how much is noise? |
# | NMI / ARI | — | Scores for agreement between a clustering and the true classes (0 ≈ chance, 1 = perfect) |
# | Linear CKA | no | At which depth do two networks stop representing images alike? |
# 
# Networks compared: a randomly initialised ResNet-18 (what the architecture gives for free), SimCLR, the supervised
# networks at 1 / 10 / 100 % labels and the fine-tuned SimCLR networks at the same budgets (seed 0). Raw pixels serve
# as a "stage 0" reference. For clustering and PCA, features are L2-normalised first (SimCLR is trained with cosine
# similarity; the same normalisation is applied to every network so they are treated alike).
# 
# **The tools are our own.** PCA, k-means, DBSCAN, NMI, ARI, linear CKA and the logistic-regression probe are written from
# scratch in this notebook with NumPy / PyTorch (section 9.1 shows the code and checks it against scikit-learn). Only
# two things come from libraries: the Hungarian matching used for cluster accuracy (SciPy) and HDBSCAN (scikit-learn).

# ---------------------------------------------------------------------------
# 9.1 Load the networks and extract per-stage features
# ---------------------------------------------------------------------------
def load_encoder(method, pct, seed):
    path = ckpt_path(method, pct, seed)
    if not os.path.exists(path):
        print(f"   (missing checkpoint {os.path.basename(path)}: skipped)")
        return None
    m = prepare(Classifier(ResNet18()))
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.encoder.eval()

seed_everything(0)
ENCODERS = {"Random init": prepare(ResNet18()).eval(), "SimCLR": SSL_ENCODER}
for p in CFG["analysis_percents"]:
    ENCODERS[f"Supervised {p}%"] = load_encoder("supervised", p, 0)
for p in CFG["analysis_percents"]:
    ENCODERS[f"Fine-tuned {p}%"] = load_encoder("ssl_finetune", p, 0)
p_max = max(CFG["analysis_percents"])
ENCODERS[f"Supervised {p_max}% (seed 1)"] = load_encoder("supervised", p_max, 1)
ENCODERS = {k: v for k, v in ENCODERS.items() if v is not None}

def model_style(name):
    """Colour follows the method; within a method, light -> dark = few -> many labels."""
    ap = CFG["analysis_percents"]
    if name.startswith("Supervised") and "seed 1" not in name:
        return dict(color=RAMP["sup"][min(ap.index(int(name.split()[1][:-1])), 2)], marker="o")
    if name.startswith("Fine-tuned"):
        return dict(color=RAMP["ft"][min(ap.index(int(name.split()[1][:-1])), 2)], marker="D")
    if name == "SimCLR":
        return dict(color=C_SSL, marker="s")
    return dict(color=C_BASE, marker="^", linestyle=(0, (4, 3)))

SET_MAIN = [n for n in ["Random init"] + [f"Supervised {p}%" for p in CFG["analysis_percents"]] + ["SimCLR"]
            if n in ENCODERS]
SET_FT = [n for n in ["SimCLR"] + [f"Fine-tuned {p}%" for p in CFG["analysis_percents"]] if n in ENCODERS]

# balanced training subset for fitting per-stage probes (test images are only used for scoring)
rng = np.random.RandomState(0)
PROBE_IDX = np.sort(np.concatenate([rng.permutation(np.where(Y_TRAIN_NP == c)[0])[:CFG["analysis_probe_n"] // N_CLASSES]
                                    for c in range(N_CLASSES)]))
PROBE_IDX_T = torch.as_tensor(PROBE_IDX, device=DEVICE)

FEAT_TE, FEAT_TR = {}, {}
for name, enc in ENCODERS.items():
    FEAT_TE[name] = extract(enc, X_TEST, stages=True)
    FEAT_TR[name] = extract(enc, X_TRAIN[PROBE_IDX_T], stages=True)
RAW_TE = to_float(X_TEST).flatten(1)
RAW_TR = to_float(X_TRAIN[PROBE_IDX_T]).flatten(1)
STAGES = [1, 2, 3, 4]
STAGE_TICKS = [f"stage {s}\n{w} ch" for s, w in zip(STAGES, ResNet18.widths)]
STAGE_XLABEL = "ResNet-18 stage (feature maps 32×32 → 16×16 → 8×8 → 4×4)"
STAGE_XLABEL_SHORT = "ResNet-18 stage"
print("feature sets:", {k: [tuple(f.shape) for f in v] for k, v in FEAT_TE.items()})

# cache of every analysis number, so re-running the notebook only redoes plots
AN_PATH = os.path.join(OUT_DIR, "analysis.json")
AN = json.load(open(AN_PATH)) if os.path.exists(AN_PATH) else {}

def cached(key, fn):
    if key not in AN:
        AN[key] = fn()
        with open(AN_PATH, "w") as fh:
            json.dump(AN, fh, indent=1)
    return AN[key]

def l2n(x):
    return F.normalize(x.float(), dim=1)

def line_panel(ax, names, values, raw=None, ylabel="", pct=True, xlabel=None):
    """One line per network across the four stages, with an optional raw-pixel reference."""
    for n in names:
        st = model_style(n)
        ax.plot(STAGES, values[n], label=n, color=st["color"], marker=st["marker"], linestyle=st.get("linestyle", "-"),
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
    if raw is not None:
        ax.axhline(raw, color=INK2, linewidth=1, linestyle=":", zorder=2)
        ax.annotate("raw pixels", (STAGES[-1], raw), xytext=(0, 4), textcoords="offset points", fontsize=8.5,
                    color=INK2, va="bottom", ha="right", zorder=5,
                    bbox=dict(fc=SURFACE, ec="none", pad=1.2, alpha=0.85))
    ax.set_xticks(STAGES, STAGE_TICKS); ax.set_xlim(0.75, 4.25); ax.set_ylabel(ylabel); ax.set_xlabel(xlabel or STAGE_XLABEL)

def legend_below(fig, axs, ncol=4, y=-0.1):
    seen, H, L = set(), [], []
    for ax in np.atleast_1d(axs):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l); H.append(h); L.append(l)
    fig.legend(H, L, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y))

# ---------------------------------------------------------------------------
# ### 9.1 The tools, written from scratch
# 
# | Tool | How it is computed here |
# |---|---|
# | **PCA** | centre the features, take the SVD X_c = U S Vᵀ; the rows of Vᵀ are the principal directions and λ = S² / (n − 1) are the variances along them |
# | **k-means** | k-means++ seeding, then Lloyd's iterations (assign each point to the nearest centre, move each centre to the mean of its points) until no point changes cluster; best of 10 restarts by inertia |
# | **DBSCAN** | all pairwise distances; core points have ≥ `min_samples` points within ε; clusters grow from core points through chains of core points; unreachable points are noise |
# | **NMI, ARI** | from the table of counts (class × cluster): mutual information and entropies, and counts of agreeing pairs |
# | **Linear CKA** | section 9.7 |
# 
# `check_tools()` runs each tool next to scikit-learn on a small synthetic data set and stops with an error if they disagree.

# ---------------------------------------------------------------------------
# 9.1 The analysis tools, written from scratch (NumPy only)
# ---------------------------------------------------------------------------
class PCAFit:
    """PCA by singular value decomposition of the centred data  X_c = U S Vᵀ.
    Rows of Vᵀ are the principal directions (strongest first); the covariance eigenvalues are λ = S² / (n − 1)."""
    def __init__(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(0)
        _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.components = Vt
        self.eigenvalues = S ** 2 / (len(X) - 1)                  # variance along each direction
        self.ratio = self.eigenvalues / self.eigenvalues.sum()     # explained-variance ratio

    def transform(self, X, k):
        """Coordinates of X along the first k principal directions."""
        return (np.asarray(X, dtype=np.float64) - self.mean) @ self.components[:k].T


def kmeans(X, k, n_init=10, max_iter=300, seed=0):
    """Lloyd's algorithm with k-means++ seeding; returns (labels, inertia) of the best of n_init restarts."""
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=np.float64)
    x2 = (X ** 2).sum(1)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        # k-means++: each new centre is drawn with probability proportional to the squared distance to the nearest centre
        C = [X[rng.randint(len(X))]]
        d2 = ((X - C[0]) ** 2).sum(1)
        for _ in range(1, k):
            C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
            d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
        C = np.array(C)
        labels = None
        for _ in range(max_iter):
            D = x2[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]       # squared distance to every centre
            new = D.argmin(1)
            if labels is not None and (new == labels).all():
                break                                                       # no point changed cluster: converged
            labels = new
            for j in range(k):
                m = labels == j
                C[j] = X[m].mean(0) if m.any() else X[D.min(1).argmax()]    # empty cluster: restart at the farthest point
        D = x2[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
        inertia = float(D.min(1).sum())
        if inertia < best_inertia:
            best_labels, best_inertia = D.argmin(1), inertia
    return best_labels, best_inertia


def pairwise_sq_dists(X):
    """All squared Euclidean distances between the rows of X (n × n), via |x|² + |y|² − 2 x·y."""
    X = np.asarray(X)
    if X.dtype != np.float64:
        X = X.astype(np.float32)
    sq = (X * X).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    return np.maximum(D2, 0.0, out=D2)


def kdist(D2, k):
    """Sorted distance of every point to its k-th neighbour (the point itself counts as the first neighbour)."""
    return np.sort(np.sqrt(np.partition(D2, k - 1, axis=1)[:, k - 1]))


def dbscan(D2, eps, min_samples):
    """DBSCAN on a squared-distance matrix. Returns labels 0, 1, … and −1 for noise.
    core point  = at least min_samples points (itself included) within eps;
    cluster     = core points that can reach each other through chains of core points, plus the non-core points
                  within eps of one of them (border points, given to the first cluster that reaches them)."""
    n, e2 = len(D2), float(eps) ** 2
    core = (D2 <= e2).sum(1) >= min_samples
    labels = -np.ones(n, dtype=np.int64)
    cid = 0
    for start in np.flatnonzero(core):
        if labels[start] != -1:
            continue
        labels[start] = cid
        stack = [start]
        while stack:
            p = stack.pop()
            nb = np.flatnonzero(D2[p] <= e2)
            new = nb[labels[nb] == -1]
            labels[new] = cid
            stack.extend(new[core[new]].tolist())                          # only core points keep expanding the cluster
        cid += 1
    return labels


def contingency(y, c):
    """Table M[i, j] = number of images with class i and cluster j."""
    y = np.unique(y, return_inverse=True)[1]
    c = np.unique(c, return_inverse=True)[1]
    M = np.zeros((y.max() + 1, c.max() + 1))
    np.add.at(M, (y, c), 1)
    return M


def nmi(y, c):
    """Normalised mutual information, 2·I(y; c) / (H(y) + H(c))."""
    M = contingency(y, c)
    p = M / M.sum()
    py, pc = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (py @ pc)[nz])).sum()
    H = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    h = H(py.ravel()) + H(pc.ravel())
    return 1.0 if h == 0 else float(2 * mi / h)


def ari(y, c):
    """Adjusted Rand index: pairs on which two groupings agree, corrected for chance."""
    M = contingency(y, c)
    pairs = lambda a: a * (a - 1) / 2
    s_ij, s_i, s_j, total = pairs(M).sum(), pairs(M.sum(1)).sum(), pairs(M.sum(0)).sum(), pairs(M.sum())
    expected, top = s_i * s_j / total, (s_i + s_j) / 2
    return 1.0 if top == expected else float((s_ij - expected) / (top - expected))


def check_tools():
    """Compare every tool above with scikit-learn on small synthetic data (scikit-learn is only used for this check)."""
    from sklearn.decomposition import PCA as SkPCA
    from sklearn.cluster import KMeans as SkKMeans, DBSCAN as SkDBSCAN
    from sklearn.metrics import normalized_mutual_info_score as sk_nmi, adjusted_rand_score as sk_ari
    rng = np.random.RandomState(0)
    y = rng.randint(0, 4, 1500)
    X = rng.normal(scale=4, size=(4, 20))[y] + rng.normal(size=(1500, 20))
    ours, ref = PCAFit(X), SkPCA().fit(X)
    assert np.allclose(ours.ratio, ref.explained_variance_ratio_, atol=1e-10)
    assert np.allclose(np.abs(ours.transform(X, 3)), np.abs(ref.transform(X)[:, :3]), atol=1e-8)   # equal up to axis signs
    a, b = rng.randint(0, 5, 800), rng.randint(0, 7, 800)
    assert abs(nmi(a, b) - sk_nmi(a, b)) < 1e-10 and abs(ari(a, b) - sk_ari(a, b)) < 1e-10
    lab, inertia = kmeans(X, 4, n_init=5, seed=0)
    r = SkKMeans(4, n_init=5, random_state=0).fit(X)
    assert ari(lab, r.labels_) > 0.99 and abs(inertia - r.inertia_) / r.inertia_ < 1e-3
    D2 = pairwise_sq_dists(X)
    eps = float(np.percentile(kdist(D2, 10), 40))
    ours_lab, r = dbscan(D2, eps, 10), SkDBSCAN(eps=eps, min_samples=10).fit(X)
    core = r.core_sample_indices_
    assert ours_lab.max() >= 1 and (ours_lab == -1).any()                                  # a non-trivial test case
    assert ((ours_lab == -1) == (r.labels_ == -1)).all()                                    # identical noise points
    assert ari(ours_lab[core], r.labels_[core]) == 1.0                                      # identical clusters of core points
    print("PCA, k-means, DBSCAN, NMI and ARI agree with scikit-learn "
          f"(DBSCAN test case: {ours_lab.max() + 1} clusters, {(ours_lab == -1).sum()} noise points)")

check_tools()

# ---------------------------------------------------------------------------
# ### 9.2 Linear probe at every stage
# A logistic regression is fitted on the pooled stage features of 10,000 balanced *training* images (L2 by 3-fold
# CV) and scored on the test set. The probe is a measuring instrument here, so it always uses the same labels
# regardless of how many labels the network itself was trained with.

PROBE = {}
for n in ENCODERS:
    PROBE[n] = [cached(f"probe|{n}|{s}", lambda: linear_probe(FEAT_TR[n][s - 1], Y_TRAIN[PROBE_IDX_T],
                                                             FEAT_TE[n][s - 1], Y_TEST)[0] * 100) for s in STAGES]
PROBE_RAW = cached("probe|raw", lambda: linear_probe(RAW_TR, Y_TRAIN[PROBE_IDX_T], RAW_TE, Y_TEST)[0] * 100)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, gridspec_kw=dict(wspace=0.08))
line_panel(axs[0], SET_MAIN, PROBE, PROBE_RAW, "linear-probe test accuracy (%)")
axs[0].set_title("Supervised networks vs SimCLR"); subtitle(axs[0], "light → dark orange = 1 % → 100 % labels")
line_panel(axs[1], SET_FT, PROBE, PROBE_RAW)
axs[1].set_title("SimCLR before and after fine-tuning"); subtitle(axs[1], "light → dark aqua = fine-tuned with 1 % → 100 % labels")
legend_below(fig, axs, ncol=4, y=-0.13)
savefig(fig, "fig04_probe_per_stage")

# ---------------------------------------------------------------------------
# ### 9.3 PCA — how many directions do the features use?
# 
# For centred features with covariance eigenvalues λ₁ ≥ λ₂ ≥ …, the explained-variance ratio of component i is
# λᵢ / Σλ. Two summaries of how spread out the features are:
# 
# * **dim₉₀**: number of components needed to reach 90 % of the variance;
# * **participation ratio** PR = (Σλ)² / Σλ²: equals d if all d directions carry equal variance and 1 if one does.
# 
# We compute the eigenvalues ourselves from the SVD of the centred features (`PCAFit`, section 9.1).
# 
# A supervised network trained to separate 10 classes tends to compress its last-stage features towards ~9 directions
# ("neural collapse"); SimCLR has no classes to compress towards. Whether that happens here is for the plot to show.

def pca_spectrum(F_):
    return PCAFit(l2n(F_).cpu().numpy()).ratio

def pca_stats(ratio):
    return dict(dim90=int(np.searchsorted(np.cumsum(ratio), 0.90) + 1), pr=float(1.0 / np.sum(ratio ** 2)))

SPEC4 = {n: pca_spectrum(FEAT_TE[n][3]) for n in ENCODERS}
PCA = {n: [cached(f"pca_own|{n}|{s}", lambda: pca_stats(pca_spectrum(FEAT_TE[n][s - 1]))) for s in STAGES] for n in ENCODERS}
PCA_RAW = cached("pca_own|raw", lambda: pca_stats(pca_spectrum(RAW_TE)))

fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(wspace=0.22))
ax = axs[0]
for n in SET_MAIN:
    st = model_style(n)
    c = np.cumsum(SPEC4[n]) * 100
    ax.plot(np.arange(1, len(c) + 1), c, color=st["color"], linestyle=st.get("linestyle", "-"), label=n)
ax.axhline(90, color=INK2, linewidth=1, linestyle=":")
ax.annotate("90 %", (1, 90), xytext=(2, 3), textcoords="offset points", fontsize=8.5, color=INK2)
ax.set_xscale("log"); ax.set_xlabel("number of principal components (log scale)")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_ylabel("cumulative explained variance (%)"); ax.grid(True, axis="x", color=GRID, linewidth=0.5)
ax.set_title("Stage 4: variance captured by the top components"); subtitle(ax, "a curve that rises early = few directions dominate")
ax = axs[1]
line_panel(ax, SET_MAIN + [n for n in SET_FT if n != "SimCLR"], {n: [d["pr"] for d in PCA[n]] for n in ENCODERS},
           ylabel="participation ratio (effective dimension)")
ax.set_yscale("log")
plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10, 20, 50, 100, 200]))
ax.yaxis.set_major_formatter(plain); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_title("Effective dimension at every stage"); subtitle(ax, f"PR = (Σλ)² / Σλ² · raw pixels: {PCA_RAW['pr']:.1f}")
legend_below(fig, axs, ncol=4, y=-0.16)
savefig(fig, "fig05_pca_spectrum")

display(pd.DataFrame({n: [f"{d['dim90']} / {d['pr']:.1f}" for d in PCA[n]] for n in ENCODERS},
                     index=[f"stage {s}" for s in STAGES]).T.rename_axis("dim₉₀ / PR"))

# ---------------------------------------------------------------------------
# ### 9.4 PCA in two dimensions (stage 4)
# Grey dots are test images; each class is drawn as its mean (label) and a one-standard-deviation ellipse.
# Well-organised features show class means far apart relative to the ellipse sizes. CIFAR-10 classes overlap in any
# 2-D projection, so this is an illustration, not a measurement; the probe and clustering numbers carry the evidence.

def pca2d_panel(ax, name):
    X = l2n(FEAT_TE[name][3]).cpu().numpy()
    P = PCAFit(X).transform(X, 2)
    ax.scatter(P[:, 0], P[:, 1], s=3, color=MUTED, alpha=0.35, linewidths=0, rasterized=True)
    for c in range(N_CLASSES):
        Q = P[Y_TEST_NP == c]
        mu, cov = Q.mean(0), np.cov(Q.T)
        vals, vecs = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
        ax.add_patch(Ellipse(mu, 2 * np.sqrt(vals[-1]), 2 * np.sqrt(vals[0]), angle=ang, fill=False,
                             edgecolor=INK2, linewidth=0.9, alpha=0.8))
        ax.text(mu[0], mu[1], CLASSES[c], fontsize=8, ha="center", va="center", color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_box_aspect(1)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRID)
    ax.set_title(name, fontsize=11, pad=8)

names2d = [n for n in ["Random init", f"Supervised {CFG['analysis_percents'][0]}%", f"Supervised {p_max}%",
                       "SimCLR", f"Fine-tuned {CFG['analysis_percents'][0]}%"] if n in ENCODERS]
fig, axs = plt.subplots(1, len(names2d), figsize=(3.4 * len(names2d), 4.0))
for ax, n in zip(np.atleast_1d(axs), names2d):
    pca2d_panel(ax, n)
fig.suptitle("First two principal components of stage-4 features (test images)", x=0.01, ha="left",
             fontsize=12, fontweight="semibold")
fig.tight_layout()
savefig(fig, "fig06_pca_2d")

# ---------------------------------------------------------------------------
# ### 9.5 Clustering — k-means and the scores NMI and ARI
# 
# **k-means** (our own `kmeans`: k = 10, k-means++ initialisation, 10 restarts) on L2-normalised features; it never sees labels.
# Cluster numbers are arbitrary ("cluster 3" is not "cat"), so the grouping is compared with the classes using:
# 
# * **NMI** = 2·I(clusters; classes) / (H(clusters) + H(classes)): the share of information about the class that the
#   cluster carries. 0 = independent, 1 = identical up to renaming. Not chance-corrected.
# * **ARI**: over all pairs of images, how often "same cluster" agrees with "same class", corrected so that random
#   grouping scores ≈ 0 (can be negative), 1 = perfect.
# * **cluster accuracy**: accuracy after the best one-to-one matching of clusters to classes (Hungarian algorithm).

from scipy.optimize import linear_sum_assignment      # Hungarian matching, only for cluster accuracy

def cluster_acc(y, c):
    k = max(c.max() + 1, N_CLASSES)
    M = np.zeros((k, N_CLASSES))
    np.add.at(M, (c, y), 1)
    r, col = linear_sum_assignment(-M)
    return M[r, col].sum() / len(y)

def kmeans_scores(F_):
    X = l2n(F_).cpu().numpy()
    c, _ = kmeans(X, N_CLASSES, n_init=10, seed=0)
    return dict(nmi=nmi(Y_TEST_NP, c), ari=ari(Y_TEST_NP, c), acc=float(cluster_acc(Y_TEST_NP, c)))

KM = {n: [cached(f"kmeans_own|{n}|{s}", lambda: kmeans_scores(FEAT_TE[n][s - 1])) for s in STAGES] for n in ENCODERS}
KM_RAW = cached("kmeans_own|raw", lambda: kmeans_scores(RAW_TE))

fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw=dict(wspace=0.32))
line_panel(axs[0], SET_MAIN, {n: [d["nmi"] for d in KM[n]] for n in ENCODERS}, KM_RAW["nmi"], "NMI", xlabel=STAGE_XLABEL_SHORT)
axs[0].set_title("k-means NMI"); subtitle(axs[0], "supervised networks vs SimCLR")
line_panel(axs[1], SET_MAIN, {n: [d["ari"] for d in KM[n]] for n in ENCODERS}, KM_RAW["ari"], "ARI", xlabel=STAGE_XLABEL_SHORT)
axs[1].set_title("k-means ARI"); subtitle(axs[1], "chance-corrected: 0 ≈ random grouping")
line_panel(axs[2], SET_FT, {n: [d["nmi"] for d in KM[n]] for n in ENCODERS}, KM_RAW["nmi"], "NMI", xlabel=STAGE_XLABEL_SHORT)
axs[2].set_title("k-means NMI after fine-tuning"); subtitle(axs[2], "SimCLR vs fine-tuned SimCLR")
for ax in axs:
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
legend_below(fig, axs, ncol=6, y=-0.13)
savefig(fig, "fig07_kmeans")

display(pd.DataFrame({n: [f"{d['nmi']:.3f} / {d['ari']:.3f} / {d['acc'] * 100:.1f}%" for d in KM[n]] for n in ENCODERS},
                     index=[f"stage {s}" for s in STAGES]).T.rename_axis("NMI / ARI / cluster acc."))

# ---------------------------------------------------------------------------
# ### 9.6 DBSCAN and HDBSCAN — density-based clusters
# 
# DBSCAN has two settings: a radius ε and `min_samples`. A point with at least `min_samples` neighbours within ε is a
# core point; touching core points form a cluster, points near a core point join it, everything else is **noise**.
# It needs no k, but in 64–512 dimensions all distances look alike, so features are first reduced to 32 PCA
# dimensions.
# 
# **Why a sweep.** A single ε picked from the "knee" of the k-distance curve landed at the 84th–97th percentile of the
# distances in a first run: almost every point was dense, neighbouring regions touched, and DBSCAN chained everything
# into one cluster. Instead of trusting one ε we **sweep ε over percentiles of the k-distance curve** (5 % … 90 %) for
# two values of `min_samples`, and report (i) what happens along the sweep and (ii) the best NMI found anywhere
# on it. The best-of-sweep value uses the labels to pick ε, so it is an **upper bound** on what DBSCAN could do.
# 
# **HDBSCAN** (hierarchical DBSCAN) needs no ε: it builds clusters for all radii and keeps the stable ones, so it
# can find clusters of different densities. It is the fair "tuned density method" to compare against k-means.
# 
# DBSCAN is our own `dbscan` (section 9.1); HDBSCAN is the scikit-learn implementation. NMI treats noise as one extra
# group, and the noise share is reported next to it. Density-based clustering can recover the classes only where they
# form dense regions with thinner gaps between them; how far that holds is what the sweep shows.

try:
    from sklearn.cluster import HDBSCAN
except ImportError:                                   # scikit-learn < 1.3
    HDBSCAN = None

def _scores(lab):
    core = lab >= 0
    sizes = np.bincount(lab[core]) if core.any() else np.array([0])
    return dict(n_clusters=int(lab.max() + 1), noise=float((~core).mean() * 100),
                largest=float(sizes.max() / len(lab) * 100),
                nmi=nmi(Y_TEST_NP, lab), ari=ari(Y_TEST_NP, lab))

def dbscan_sweep(F_):
    Xn = l2n(F_).cpu().numpy()
    X = PCAFit(Xn).transform(Xn, min(CFG["dbscan_pca_dim"], Xn.shape[1]))     # first 32 principal components
    D2 = pairwise_sq_dists(X)                                                 # computed once, reused for every ε
    out = {}
    for ms in (CFG["dbscan_min_samples"], CFG["dbscan_min_samples_alt"]):
        kd = kdist(D2, ms)
        runs = []
        for q in CFG["dbscan_eps_pcts"]:
            eps = float(np.percentile(kd, q))
            lab = dbscan(D2, eps, ms)
            runs.append(dict(pct=q, eps=eps, **_scores(lab)))
        out[str(ms)] = runs
    if HDBSCAN is not None:
        lab = HDBSCAN(min_cluster_size=CFG["hdbscan_min_cluster_size"], min_samples=CFG["dbscan_min_samples"]).fit_predict(X)
        out["hdbscan"] = _scores(lab)
    return out

DB = {n: [cached(f"dbscan_own|{n}|{s}", lambda: dbscan_sweep(FEAT_TE[n][s - 1])) for s in STAGES] for n in ENCODERS}
DB_RAW = cached("dbscan_own|raw", lambda: dbscan_sweep(RAW_TE))
MS1, MS2 = str(CFG["dbscan_min_samples"]), str(CFG["dbscan_min_samples_alt"])
best = lambda d, ms: max(d[ms], key=lambda r: r["nmi"])

fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw=dict(wspace=0.32))
for ax, key, yl, ttl, sub in [
        (axs[0], "nmi", "NMI (noise = own group)", "DBSCAN NMI along the ε sweep, stage 4", "ε = percentile of the k-distance curve"),
        (axs[1], "largest", "largest cluster (% of images)", "Chaining: size of the largest cluster", "100 % = everything merged into one cluster")]:
    for n in SET_MAIN:
        st, runs = model_style(n), DB[n][3][MS1]
        ax.plot([r["pct"] for r in runs], [r[key] for r in runs], color=st["color"], marker=st["marker"], markersize=5,
                linestyle=st.get("linestyle", "-"), markeredgecolor=SURFACE, markeredgewidth=1, label=n)
    ax.set_xlabel("ε percentile"); ax.set_ylabel(yl); ax.set_title(ttl); subtitle(ax, sub)
axs[0].set_ylim(bottom=0)
line_panel(axs[2], SET_MAIN, {n: [best(d, MS1)["nmi"] for d in DB[n]] for n in ENCODERS}, best(DB_RAW, MS1)["nmi"],
           "best NMI over the sweep", xlabel=STAGE_XLABEL_SHORT)
axs[2].set_ylim(bottom=0)
axs[2].set_title("Best DBSCAN NMI per stage"); subtitle(axs[2], "ε chosen using labels = upper bound · compare k-means, fig. 7")
legend_below(fig, axs, ncol=5, y=-0.13)
savefig(fig, "fig08_dbscan")

rows = {}
for n in ENCODERS:
    d = DB[n][3]
    b1, b2 = best(d, MS1), best(d, MS2)
    row = {f"DBSCAN best (min_samples={MS1})": f"NMI {b1['nmi']:.3f} · ε at {b1['pct']}% · {b1['n_clusters']} cl · {b1['noise']:.0f}% noise",
           f"DBSCAN best (min_samples={MS2})": f"NMI {b2['nmi']:.3f} · ε at {b2['pct']}% · {b2['n_clusters']} cl · {b2['noise']:.0f}% noise"}
    if "hdbscan" in d:
        h = d["hdbscan"]
        row["HDBSCAN"] = f"NMI {h['nmi']:.3f} · {h['n_clusters']} cl · {h['noise']:.0f}% noise"
    row["k-means NMI (fig. 7)"] = f"{KM[n][3]['nmi']:.3f}"
    rows[n] = row
display(pd.DataFrame(rows).T.rename_axis("stage 4"))

# ---------------------------------------------------------------------------
# ### 9.7 CKA — how alike are two networks at each depth?
# 
# Neurons of two networks cannot be matched one to one (different order, arbitrary rotation). Linear CKA instead
# compares which *images* each network finds similar. For centred features X (n × p) and Y (n × q) of the same images:
# 
# $$\mathrm{CKA}(X, Y) = \frac{\lVert Y^\top X \rVert_F^2}{\lVert X^\top X \rVert_F \, \lVert Y^\top Y \rVert_F}$$
# 
# It lies in [0, 1] and ignores rotations and overall scaling. **Noise floor:** two supervised networks that differ
# only in their random seed are not identical either; a supervised-vs-SimCLR difference only means something if it is
# clearly below that seed-to-seed similarity.

def linear_cka(X, Y):
    X = X.double(); Y = Y.double()
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = (Y.t() @ X).pow(2).sum()
    return float(hsic / ((X.t() @ X).norm() * (Y.t() @ Y).norm()))

_r = np.random.RandomState(0)                                       # sanity check: CKA ignores rotation and scale
_X, _Q = torch.tensor(_r.normal(size=(300, 12))), torch.tensor(np.linalg.qr(_r.normal(size=(12, 12)))[0])
assert abs(linear_cka(_X, 3 * _X @ _Q) - 1) < 1e-9

sup_hi, sup_lo = f"Supervised {p_max}%", f"Supervised {CFG['analysis_percents'][0]}%"
PAIRS = [(f"{sup_hi} (seed 0 vs seed 1)", sup_hi, f"{sup_hi} (seed 1)", dict(color=C_BASE, linestyle=(0, (4, 3)), marker="^")),
         (f"{sup_hi} vs SimCLR", sup_hi, "SimCLR", dict(color=C_SSL, marker="s")),
         (f"{sup_lo} vs {sup_hi}", sup_lo, sup_hi, dict(color=C_SUP, marker="o"))]
for p in CFG["analysis_percents"]:
    PAIRS.append((f"SimCLR vs fine-tuned {p}%", "SimCLR", f"Fine-tuned {p}%", model_style(f"Fine-tuned {p}%")))
PAIRS = [q for q in PAIRS if q[1] in ENCODERS and q[2] in ENCODERS]

CKA_DIAG = {lab: [cached(f"cka|{a}|{b}|{s}", lambda: linear_cka(FEAT_TE[a][s - 1], FEAT_TE[b][s - 1])) for s in STAGES]
            for lab, a, b, _ in PAIRS}

fig, axs = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw=dict(width_ratios=[0.8, 1.2], wspace=0.3))
ax = axs[0]
if sup_hi in ENCODERS:
    M = np.array([[cached(f"cka|{sup_hi}|SimCLR|{i}x{j}", lambda: linear_cka(FEAT_TE[sup_hi][i - 1], FEAT_TE["SimCLR"][j - 1]))
                   for j in STAGES] for i in STAGES])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(4), [f"S{s}" for s in STAGES]); ax.set_yticks(range(4), [f"S{s}" for s in STAGES])
    ax.set_xlabel("SimCLR stage"); ax.set_ylabel(f"{sup_hi} stage"); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("CKA: supervised vs SimCLR"); subtitle(ax, "darker = more alike · diagonal = same depth")
ax = axs[1]
for lab, a, b, st in PAIRS:
    ax.plot(STAGES, CKA_DIAG[lab], label=lab, color=st["color"], marker=st["marker"],
            linestyle=st.get("linestyle", "-"), markeredgecolor=SURFACE, markeredgewidth=1.2)
ax.set_xticks(STAGES, STAGE_TICKS); ax.set_xlim(0.75, 4.25); ax.set_xlabel(STAGE_XLABEL); ax.set_ylim(0, 1.03); ax.set_ylabel("linear CKA")
ax.set_title("Similarity at the same depth"); subtitle(ax, "grey dashed = seed-to-seed noise floor")
ax.legend(loc="lower left", fontsize=8.5)
savefig(fig, "fig09_cka")

# ---------------------------------------------------------------------------
# ## 10. Summary
# 
# Read the figures in this order:
# 
# 1. **Figure 1** answers the main question: at which label budgets does SimCLR (probe or fine-tuned) beat supervised
#    training, and by how much, with error bars from three label subsets.
# 2. **Figure 4** shows at which stage the class information appears for each kind of training.
# 3. **Figures 5–8** show how the features are organised without using labels (spread, clusters, density).
# 4. **Figure 9** shows where the two kinds of training produce different representations, against the seed-to-seed
#    noise floor, and which stages fine-tuning changes.
# 
# Limits worth stating in the report: SimCLR was pre-trained once (seed 0), so its variance across pre-training runs is
# not measured; the paper's settings were tuned for ResNet-50, not ResNet-18; CKA and PCA describe geometry, not
# causation. At 100 % labels every seed uses the same images and the same frozen SimCLR encoder, so the linear probe's
# "± 0.00" is not a measured variance. DBSCAN's ε is chosen with the labels (best of the sweep), so its NMI is an upper
# bound. The CKA noise floor comes from a single pair of supervised networks.

print("Figures saved in", os.path.abspath(FIG_DIR))
for f in sorted(os.listdir(FIG_DIR)):
    if f.endswith(".png"):
        print("  ", f)

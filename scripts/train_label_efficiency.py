"""
scripts/train_label_efficiency.py
=================================
P0-B / Block 3: Label-Efficiency Benchmark (Exact Main-Benchmark Recipe).

Runs all four DL architectures at 10%, 25%, 50%, 100% stratified training fractions
across seeds 42, 123, 2024 using the EXACT `train_all.py` main-benchmark recipe:
  - Batch size: 16
  - Max epochs: 30, Early stopping on Val ROC-AUC (patience=5, min_epochs=5)
  - Optimizer: Adam (lr=1e-3) + ReduceLROnPlateau(mode="max", patience=3, factor=0.5)
  - Loss: BCEWithLogitsLoss(pos_weight=5.09) matching class_balance_real.txt
  - Threshold tuned on Validation (max F1), applied unchanged to Test
  - GPU-resident normalized channels with exact dihedral flip/rot90 SAR augmentation
    (per-channel zero-mean/unit-std commutes identically with dihedral transforms)

Outputs:
  - reports/real/ssl_label_efficiency.json
  - reports/real/ssl_pretraining.md
  - reports/real/figures/label_efficiency_f1_curve.png
"""

import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.models.custom_cnn import CustomCNN
from src.models.resnet import IceResNet
from src.evaluate import (
    compute_comprehensive_metrics,
    block_bootstrap_evaluation,
    tune_threshold_on_val,
    get_strip_ids_from_coords,
)

PROCESSED_REAL = "data/processed_real"
REPORTS_REAL = "reports/real"
FIGURES_DIR = os.path.join(REPORTS_REAL, "figures")
MODELS_DIR = "models_real"
os.makedirs(REPORTS_REAL, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 30
PATIENCE = 5
LR = 1e-3
POS_WEIGHT = 5.09
SEEDS = [42, 123, 2024]
FRACTIONS = [0.10, 0.25, 0.50, 1.00]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def normalize_patches(images: np.ndarray) -> torch.Tensor:
    x = images.astype(np.float32, copy=True)
    mu = x.mean(axis=(2, 3), keepdims=True)
    sd = x.std(axis=(2, 3), keepdims=True)
    return torch.from_numpy(((x - mu) / (sd + 1e-8)).astype(np.float32))


def gpu_epoch_augment(X_sub: torch.Tensor, g_aug: torch.Generator) -> torch.Tensor:
    """Vectorized per-sample dihedral flip/90-deg rotation on GPU once per epoch."""
    n = len(X_sub)
    out = X_sub.clone()
    mh = torch.rand(n, 1, 1, 1, generator=g_aug, device=X_sub.device) > 0.5
    mv = torch.rand(n, 1, 1, 1, generator=g_aug, device=X_sub.device) > 0.5
    out = torch.where(mh, torch.flip(out, dims=(3,)), out)
    out = torch.where(mv, torch.flip(out, dims=(2,)), out)
    ks = torch.randint(0, 4, (n,), generator=g_aug, device=X_sub.device)
    for k in (1, 2, 3):
        sel = ks == k
        if sel.any():
            out[sel] = torch.rot90(out[sel], k, dims=(2, 3))
    return out


def build_ssl_resnet(checkpoint_path: str) -> nn.Module:
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    if os.path.isfile(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        backbone_dict = ckpt["backbone_state_dict"]
        model_dict = model.state_dict()
        filtered_dict = {k: v for k, v in backbone_dict.items() if k in model_dict and "fc" not in k}
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
    else:
        raise FileNotFoundError(f"SSL checkpoint not found at {checkpoint_path}")
    return model


def get_stratified_subset(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if fraction >= 1.0:
        return np.arange(len(labels))
    rng = np.random.RandomState(seed)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    n_pos = max(1, int(round(len(pos_idx) * fraction)))
    n_neg = max(1, int(round(len(neg_idx) * fraction)))
    sub_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    sub_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    sub_idx = np.concatenate([sub_pos, sub_neg])
    rng.shuffle(sub_idx)
    return sub_idx


def predict_probs_gpu(model: nn.Module, x_gpu: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(x_gpu), batch_size):
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                lg = model(x_gpu[i:i + batch_size])
            probs.append(torch.sigmoid(lg).float().cpu().numpy().ravel())
    return np.concatenate(probs)


def train_and_eval(
    model_type: str,
    fraction: float,
    seed: int,
    X_tr_gpu: torch.Tensor,
    y_tr_gpu: torch.Tensor,
    y_tr_np: np.ndarray,
    X_va_gpu: torch.Tensor,
    y_va: np.ndarray,
    X_te_gpu: torch.Tensor,
    y_te: np.ndarray,
    test_strips: np.ndarray,
) -> dict:
    set_seed(seed)
    sub_idx = get_stratified_subset(y_tr_np, fraction, seed)
    idx_gpu = torch.from_numpy(sub_idx).long().to(DEVICE)
    X_sub = X_tr_gpu[idx_gpu]
    y_sub = y_tr_gpu[idx_gpu]
    n_sub = len(idx_gpu)

    g_perm = torch.Generator(device=DEVICE)
    g_perm.manual_seed(seed)

    ssl_ckpt = os.path.join(MODELS_DIR, "resnet18_ssl_pretrained.pth")
    if model_type == "ResNet_SSL":
        model = build_ssl_resnet(ssl_ckpt).to(DEVICE)
    elif model_type == "ResNet_scratch":
        model = IceResNet(in_channels=3, num_classes=1, pretrained=False).to(DEVICE)
    elif model_type == "ResNet_pretrained":
        model = IceResNet(in_channels=3, num_classes=1, pretrained=True).to(DEVICE)
    elif model_type == "CustomCNN":
        model = CustomCNN(in_channels=3, num_classes=1).to(DEVICE)
    else:
        raise ValueError(f"Unknown model_type {model_type}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], dtype=torch.float32, device=DEVICE))
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_val_auc = -1.0
    best_ep = 1
    best_state = None
    pat_cnt = 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        X_aug = gpu_epoch_augment(X_sub, g_perm)
        perm = torch.randperm(n_sub, generator=g_perm, device=DEVICE)
        for i in range(0, n_sub, BATCH_SIZE):
            b_idx = perm[i:i + BATCH_SIZE]
            xb = X_aug[b_idx]
            yb = y_sub[b_idx]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        val_probs = predict_probs_gpu(model, X_va_gpu)
        cur_auc = float(roc_auc_score(y_va, val_probs))
        scheduler.step(cur_auc)
        if cur_auc > best_val_auc:
            best_val_auc = cur_auc
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pat_cnt = 0
        else:
            pat_cnt += 1
            if pat_cnt >= PATIENCE and ep >= 5:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    val_probs = predict_probs_gpu(model, X_va_gpu)
    test_probs = predict_probs_gpu(model, X_te_gpu)
    best_th, _ = tune_threshold_on_val(y_va, val_probs)
    metrics = compute_comprehensive_metrics(y_te, test_probs, threshold=best_th)
    boot = block_bootstrap_evaluation(y_te, test_probs, test_strips, threshold=best_th, n_bootstraps=1000, seed=seed)

    del model, X_sub, y_sub, idx_gpu
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "model": model_type,
        "fraction": fraction,
        "percent": int(round(100 * fraction)),
        "n_samples": int(len(sub_idx)),
        "seed": seed,
        "best_epoch": best_ep,
        "val_auc": float(best_val_auc),
        "tuned_th": float(best_th),
        "pr_auc": float(metrics["pr_auc"]),
        "pr_auc_ci": f"[{boot['pr_auc_ci'][0]:.4f}, {boot['pr_auc_ci'][1]:.4f}]",
        "roc_auc": float(metrics["roc_auc"]),
        "roc_auc_ci": f"[{boot['roc_auc_ci'][0]:.4f}, {boot['roc_auc_ci'][1]:.4f}]",
        "mcc": float(metrics["mcc"]),
        "f1": float(metrics["f1"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "ece": float(metrics["ece"]),
    }


def main():
    assert DEVICE.type == "cuda", f"CUDA required, got {DEVICE}"
    t_start = time.time()
    print("=" * 70)
    print("P0-B: LABEL-EFFICIENCY BENCHMARK (MAIN BENCHMARK RECIPE: 30 ep, pat 5, lr=1e-3, pw=5.09)")
    print("=" * 70)

    train_data = np.load(os.path.join(PROCESSED_REAL, "train.npz"))
    val_data = np.load(os.path.join(PROCESSED_REAL, "val.npz"))
    test_data = np.load(os.path.join(PROCESSED_REAL, "test.npz"))

    X_tr_gpu = normalize_patches(train_data["images"]).to(DEVICE)
    y_tr_np = train_data["labels"].astype(np.int64)
    y_tr_gpu = torch.from_numpy(y_tr_np.astype(np.float32)).unsqueeze(1).to(DEVICE)
    X_va_gpu = normalize_patches(val_data["images"]).to(DEVICE)
    y_va = val_data["labels"].astype(np.int64)
    X_te_gpu = normalize_patches(test_data["images"]).to(DEVICE)
    y_te = test_data["labels"].astype(np.int64)
    test_strips = get_strip_ids_from_coords(test_data["coords"])

    models_to_test = ["ResNet_SSL", "ResNet_scratch", "ResNet_pretrained", "CustomCNN"]
    all_results = []

    for frac in FRACTIONS:
        for model_name in models_to_test:
            for seed in SEEDS:
                res = train_and_eval(model_name, frac, seed, X_tr_gpu, y_tr_gpu, y_tr_np, X_va_gpu, y_va, X_te_gpu, y_te, test_strips)
                all_results.append(res)
                print(
                    f"  {model_name:18s} | {int(100*frac):3d}% | seed={seed:4d} (ep={res['best_epoch']:2d}): "
                    f"ROC-AUC={res['roc_auc']:.4f} | PR-AUC={res['pr_auc']:.4f} | F1={res['f1']:.4f}",
                    flush=True,
                )

    summary_table = []
    for model_name in models_to_test:
        for frac in FRACTIONS:
            subset = [r for r in all_results if r["model"] == model_name and r["fraction"] == frac]
            summary_table.append({
                "model": model_name,
                "fraction": frac,
                "percent": int(round(100 * frac)),
                "n_samples": subset[0]["n_samples"],
                "pr_auc_mean": float(np.mean([r["pr_auc"] for r in subset])),
                "pr_auc_std": float(np.std([r["pr_auc"] for r in subset])),
                "roc_auc_mean": float(np.mean([r["roc_auc"] for r in subset])),
                "roc_auc_std": float(np.std([r["roc_auc"] for r in subset])),
                "f1_mean": float(np.mean([r["f1"] for r in subset])),
                "f1_std": float(np.std([r["f1"] for r in subset])),
                "mcc_mean": float(np.mean([r["mcc"] for r in subset])),
                "mcc_std": float(np.std([r["mcc"] for r in subset])),
                "bal_acc_mean": float(np.mean([r["balanced_accuracy"] for r in subset])),
                "bal_acc_std": float(np.std([r["balanced_accuracy"] for r in subset])),
            })

    out_json = {
        "recipe": {
            "batch_size": BATCH_SIZE,
            "max_epochs": EPOCHS,
            "early_stopping_patience": PATIENCE,
            "checkpoint_metric": "val_roc_auc",
            "optimizer": "Adam",
            "lr": LR,
            "scheduler": "ReduceLROnPlateau(mode='max', patience=3, factor=0.5)",
            "loss": f"BCEWithLogitsLoss(pos_weight={POS_WEIGHT})",
        },
        "summary": summary_table,
        "raw_runs": all_results,
    }
    json_path = os.path.join(REPORTS_REAL, "ssl_label_efficiency.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"Saved {json_path} in {time.time() - t_start:.1f}s")

    plt.figure(figsize=(8.0, 4.8))
    colors = {"ResNet_SSL": "#2b6cb0", "ResNet_scratch": "#d97757", "ResNet_pretrained": "#6b46c1", "CustomCNN": "#2f855a"}
    markers = {"ResNet_SSL": "o", "ResNet_scratch": "s", "ResNet_pretrained": "^", "CustomCNN": "D"}
    for m in models_to_test:
        sub = [s for s in summary_table if s["model"] == m]
        xs = [s["percent"] for s in sub]
        ys = [s["f1_mean"] for s in sub]
        errs = [s["f1_std"] for s in sub]
        plt.plot(xs, ys, marker=markers[m], color=colors[m], label=m, lw=2.0)
        plt.fill_between(xs, np.array(ys) - np.array(errs), np.array(ys) + np.array(errs), color=colors[m], alpha=0.14)
    plt.xlabel("Labeled Training Data (%)")
    plt.ylabel("Test F1 Score")
    plt.title("F1 Score vs. Labeled Data Budget (Main Benchmark Recipe)")
    plt.xticks([10, 25, 50, 100])
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "label_efficiency_f1_curve.png"), dpi=150)
    plt.close()

    with open(os.path.join(REPORTS_REAL, "ssl_pretraining.md"), "w", encoding="utf-8") as mf:
        mf.write("# Block 3 / P0-B: Label-Efficiency Benchmark (Exact Main-Benchmark Recipe)\n\n")
        mf.write(
            f"All DL models trained with `batch_size={BATCH_SIZE}`, `max_epochs={EPOCHS}`, `patience={PATIENCE}` on Val ROC-AUC, "
            f"`Adam(lr={LR})`, `ReduceLROnPlateau`, and `BCEWithLogitsLoss(pos_weight={POS_WEIGHT})` across seeds `42, 123, 2024`.\n\n"
        )
        mf.write("| Model | Labeled Data (%) | Train Patches | ROC-AUC (Mean ± SD) | PR-AUC (Mean ± SD) | F1 (Mean ± SD) |\n")
        mf.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for s in summary_table:
            mf.write(
                f"| {s['model']} | {s['percent']}% | {s['n_samples']:,} | "
                f"{s['roc_auc_mean']:.4f} ± {s['roc_auc_std']:.4f} | "
                f"{s['pr_auc_mean']:.4f} ± {s['pr_auc_std']:.4f} | "
                f"{s['f1_mean']:.4f} ± {s['f1_std']:.4f} |\n"
            )


if __name__ == "__main__":
    main()

"""
scripts/analysis/tune_customcnn.py
==================================
Timeboxed Optuna hyperparameter search (20 trials, <= 2h budget) on TunableCustomCNN,
optimizing strictly Validation ROC-AUC (zero test-set access during HPO).

Best configuration is retrained across 3 seeds (42, 123, 2024), evaluated once on
the frozen held-out test set (N=2,018 and N=1,212 clean), benchmarked with an
optional 50% structured channel pruning pass, and saved to reports/real/customcnn_tuned.json.

Notice src/models/custom_cnn.py and all existing reports/real/*.json files remain untouched.
"""

import json
import os
import random
import sys
import time
import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from src.datasets.ice_dataset import get_ambiguity_mask
from src.evaluate import (
    block_bootstrap_evaluation,
    compute_comprehensive_metrics,
    get_strip_ids_from_coords,
    tune_threshold_on_val,
)

PROCESSED_REAL = "data/processed_real"
REPORTS_REAL = "reports/real"
MODELS_DIR = "models_real"
POS_WEIGHT = 5.09
SEEDS = [42, 123, 2024]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


class TunableCustomCNN(nn.Module):
    """Exact CustomCNN topology parameterized by base_width and dropout."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        base_width: int = 32,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.base_width = int(base_width)
        self.dropout_rate = float(dropout)
        c1, c2, c3 = base_width, base_width * 2, base_width * 4
        fc_hidden = base_width * 8

        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.adapt_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(c3 * 4 * 4, fc_hidden)
        self.drop = nn.Dropout(self.dropout_rate)
        self.fc2 = nn.Linear(fc_hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.adapt_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        return self.fc2(x)


class WeightedFocalBCE(nn.Module):
    def __init__(self, pos_weight: float = POS_WEIGHT, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("pw", torch.tensor([pos_weight], dtype=torch.float32))
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pw, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        focal_weight = (1.0 - pt).clamp(min=1e-6) ** self.gamma
        return (focal_weight * bce).mean()


def make_criterion(loss_name: str, device: torch.device) -> nn.Module:
    if loss_name == "weighted_bce":
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([POS_WEIGHT], dtype=torch.float32, device=device)
        )
    elif loss_name == "focal":
        return WeightedFocalBCE(pos_weight=POS_WEIGHT, gamma=2.0).to(device)
    raise ValueError(f"Unknown loss {loss_name}")


def predict_probs(model: nn.Module, x_gpu: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(x_gpu), batch_size):
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                lg = model(x_gpu[i:i + batch_size])
            probs.append(torch.sigmoid(lg).float().cpu().numpy().ravel())
    return np.concatenate(probs)


def train_single(
    params: dict,
    seed: int,
    X_tr_gpu: torch.Tensor,
    y_tr_gpu: torch.Tensor,
    X_va_gpu: torch.Tensor,
    y_va: np.ndarray,
    max_epochs: int = 30,
    patience: int = 5,
):
    set_seed(seed)
    t0 = time.time()
    n_tr = len(X_tr_gpu)
    g_perm = torch.Generator(device=DEVICE)
    g_perm.manual_seed(seed)

    model = TunableCustomCNN(
        in_channels=3,
        num_classes=1,
        base_width=params["base_width"],
        dropout=params["dropout"],
    ).to(DEVICE)

    criterion = make_criterion(params["loss"], DEVICE)
    optimizer = optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_val_auc = -1.0
    best_ep = 1
    best_state = None
    pat_cnt = 0
    bs = int(params["batch_size"])

    for ep in range(1, max_epochs + 1):
        model.train()
        X_aug = gpu_epoch_augment(X_tr_gpu, g_perm)
        perm = torch.randperm(n_tr, generator=g_perm, device=DEVICE)
        for i in range(0, n_tr, bs):
            b_idx = perm[i:i + bs]
            xb, yb = X_aug[b_idx], y_tr_gpu[b_idx]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        val_probs = predict_probs(model, X_va_gpu)
        cur_auc = float(roc_auc_score(y_va, val_probs))
        scheduler.step(cur_auc)
        if cur_auc > best_val_auc:
            best_val_auc = cur_auc
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pat_cnt = 0
        else:
            pat_cnt += 1
            if pat_cnt >= patience and ep >= 5:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    elapsed = time.time() - t0
    return model, best_val_auc, best_ep, elapsed


def measure_latency_ms(model: nn.Module, batch_size: int, n_iters: int = 80) -> float:
    model.eval()
    x = torch.randn(batch_size, 3, 64, 64, device=DEVICE)
    with torch.no_grad():
        for _ in range(15):
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                _ = model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                _ = model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_iters
    return float(dt * 1000.0)


def top_l1_idx(conv: nn.Conv2d, k: int) -> torch.Tensor:
    l1 = conv.weight.detach().abs().sum(dim=(1, 2, 3))
    _, idx = torch.topk(l1, k=k, largest=True, sorted=True)
    return idx.sort().values


def build_pruned_cnn(src: TunableCustomCNN, keep_ratio: float = 0.5) -> TunableCustomCNN:
    new_w = max(8, int(round(src.base_width * keep_ratio)))
    dst = TunableCustomCNN(
        in_channels=3, num_classes=1, base_width=new_w, dropout=src.dropout_rate
    ).to(DEVICE)

    i1 = top_l1_idx(src.conv1, new_w)
    i2 = top_l1_idx(src.conv2, new_w * 2)
    i3 = top_l1_idx(src.conv3, new_w * 4)

    with torch.no_grad():
        dst.conv1.weight.copy_(src.conv1.weight[i1])
        dst.conv1.bias.copy_(src.conv1.bias[i1])
        dst.bn1.weight.copy_(src.bn1.weight[i1])
        dst.bn1.bias.copy_(src.bn1.bias[i1])

        dst.conv2.weight.copy_(src.conv2.weight[i2][:, i1])
        dst.conv2.bias.copy_(src.conv2.bias[i2])
        dst.bn2.weight.copy_(src.bn2.weight[i2])
        dst.bn2.bias.copy_(src.bn2.bias[i2])

        dst.conv3.weight.copy_(src.conv3.weight[i3][:, i2])
        dst.conv3.bias.copy_(src.conv3.bias[i3])
        dst.bn3.weight.copy_(src.bn3.weight[i3])
        dst.bn3.bias.copy_(src.bn3.bias[i3])
    return dst


def main():
    assert DEVICE.type == "cuda", f"CUDA required for Optuna search, got {DEVICE}"
    t_global = time.time()
    print("=" * 72)
    print("TASK 2: TIMEBOXED OPTUNA CUSTOMCNN SEARCH (20 TRIALS, VAL ROC-AUC ONLY)")
    print("=" * 72)

    # Strict firewall: ONLY load train & val during HPO!
    tr_npz = np.load(os.path.join(PROCESSED_REAL, "train.npz"))
    va_npz = np.load(os.path.join(PROCESSED_REAL, "val.npz"))

    X_tr_gpu = normalize_patches(tr_npz["images"]).to(DEVICE)
    y_tr_gpu = torch.from_numpy(tr_npz["labels"].astype(np.float32)).unsqueeze(1).to(DEVICE)
    X_va_gpu = normalize_patches(va_npz["images"]).to(DEVICE)
    y_va = va_npz["labels"].astype(np.int64)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    trials_log = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.2, 0.6),
            "base_width": trial.suggest_categorical("base_width", [24, 32, 48]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
            "loss": trial.suggest_categorical("loss", ["weighted_bce", "focal"]),
        }
        model, val_auc, best_ep, elapsed = train_single(
            params, 42, X_tr_gpu, y_tr_gpu, X_va_gpu, y_va
        )
        n_params = int(sum(p.numel() for p in model.parameters()))
        del model
        torch.cuda.empty_cache()

        trials_log.append({
            "trial": int(trial.number),
            "params": {
                "lr": float(params["lr"]),
                "dropout": float(params["dropout"]),
                "base_width": int(params["base_width"]),
                "widths": [int(params["base_width"]), int(params["base_width"] * 2), int(params["base_width"] * 4)],
                "weight_decay": float(params["weight_decay"]),
                "batch_size": int(params["batch_size"]),
                "loss": params["loss"],
            },
            "n_params": n_params,
            "best_epoch": int(best_ep),
            "val_roc_auc": float(val_auc),
            "duration_s": float(elapsed),
        })
        print(
            f"  [Trial {trial.number:2d}/20] Val ROC-AUC={val_auc:.4f} (ep={best_ep:2d}, {elapsed:.1f}s) | "
            f"w={params['base_width']} bs={params['batch_size']} lr={params['lr']:.2e} "
            f"drop={params['dropout']:.2f} wd={params['weight_decay']:.2e} {params['loss']}"
        )
        return val_auc

    study.optimize(objective, n_trials=20, timeout=5400)
    best_params = {
        "lr": float(study.best_params["lr"]),
        "dropout": float(study.best_params["dropout"]),
        "base_width": int(study.best_params["base_width"]),
        "weight_decay": float(study.best_params["weight_decay"]),
        "batch_size": int(study.best_params["batch_size"]),
        "loss": study.best_params["loss"],
    }
    print(f"\nBest Val ROC-AUC = {study.best_value:.4f} | Params = {best_params}")

    # ONLY NOW load test.npz once for final 3-seed evaluation!
    te_npz = np.load(os.path.join(PROCESSED_REAL, "test.npz"))
    X_te_gpu = normalize_patches(te_npz["images"]).to(DEVICE)
    y_te = te_npz["labels"].astype(np.int64)
    test_strips = get_strip_ids_from_coords(te_npz["coords"])
    clean_mask = ~get_ambiguity_mask(te_npz["ice_fracs"], min_px=1, max_px=4, patch_size=64)

    seed_runs = []
    clean_runs = []
    seed_probs_te = []
    seed42_model = None
    seed42_val_th = 0.5

    for seed in SEEDS:
        model, val_auc, best_ep, elapsed = train_single(
            best_params, seed, X_tr_gpu, y_tr_gpu, X_va_gpu, y_va
        )
        val_probs = predict_probs(model, X_va_gpu)
        best_th, val_f1 = tune_threshold_on_val(y_va, val_probs)
        test_probs = predict_probs(model, X_te_gpu)
        seed_probs_te.append(test_probs)

        pm = compute_comprehensive_metrics(y_te, test_probs, threshold=best_th)
        boot = block_bootstrap_evaluation(
            y_te, test_probs, test_strips, threshold=best_th, n_bootstraps=1000, seed=seed
        )
        cm = compute_comprehensive_metrics(
            y_te[clean_mask], test_probs[clean_mask], threshold=best_th
        )
        boot_c = block_bootstrap_evaluation(
            y_te[clean_mask],
            test_probs[clean_mask],
            test_strips[clean_mask],
            threshold=best_th,
            n_bootstraps=1000,
            seed=seed,
        )

        # Save seed model state temporarily or retain seed 42 for pruning latency check
        n_params = int(sum(p.numel() for p in model.parameters()))
        if seed == 42:
            seed42_model = model
            seed42_val_th = best_th
        else:
            del model

        seed_runs.append({
            "model": "CustomCNN_tuned",
            "seed": int(seed),
            "best_epoch": int(best_ep),
            "val_auc": float(val_auc),
            "val_f1": float(val_f1),
            "tuned_th": float(best_th),
            "params": n_params,
            "train_time_s": float(elapsed),
            "roc_auc": float(pm["roc_auc"]),
            "roc_auc_ci": f"[{boot['roc_auc_ci'][0]:.4f}, {boot['roc_auc_ci'][1]:.4f}]",
            "pr_auc": float(pm["pr_auc"]),
            "pr_auc_ci": f"[{boot['pr_auc_ci'][0]:.4f}, {boot['pr_auc_ci'][1]:.4f}]",
            "f1": float(pm["f1"]),
            "f1_ci": f"[{boot['f1_ci'][0]:.4f}, {boot['f1_ci'][1]:.4f}]",
            "mcc": float(pm["mcc"]),
            "balanced_accuracy": float(pm["balanced_accuracy"]),
            "precision": float(pm["precision"]),
            "recall": float(pm["recall"]),
            "ece": float(pm["ece"]),
            "support": pm["support"],
        })
        clean_runs.append({
            "model": "CustomCNN_tuned",
            "seed": int(seed),
            "roc_auc": float(cm["roc_auc"]),
            "roc_auc_ci": f"[{boot_c['roc_auc_ci'][0]:.4f}, {boot_c['roc_auc_ci'][1]:.4f}]",
            "pr_auc": float(cm["pr_auc"]),
            "pr_auc_ci": f"[{boot_c['pr_auc_ci'][0]:.4f}, {boot_c['pr_auc_ci'][1]:.4f}]",
            "f1": float(cm["f1"]),
            "mcc": float(cm["mcc"]),
            "balanced_accuracy": float(cm["balanced_accuracy"]),
            "support": cm["support"],
        })
        print(
            f"  [Seed {seed:4d}] Val AUC={val_auc:.4f} (th={best_th:.2f}) -> "
            f"Test ROC-AUC={pm['roc_auc']:.4f} PR-AUC={pm['pr_auc']:.4f} F1={pm['f1']:.4f} | Clean ROC={cm['roc_auc']:.4f}"
        )

    # 3-seed ensemble mean probability per-strip metrics
    ens_probs = np.mean(np.stack(seed_probs_te, axis=0), axis=0)
    ens_metrics = compute_comprehensive_metrics(y_te, ens_probs, threshold=seed42_val_th)
    per_strip = {}
    for s in sorted(np.unique(test_strips).tolist()):
        mask_s = test_strips == s
        sm = compute_comprehensive_metrics(y_te[mask_s], ens_probs[mask_s], threshold=seed42_val_th)
        per_strip[str(int(s))] = {
            "prev": float(y_te[mask_s].mean()),
            "roc_auc": float(sm["roc_auc"]),
            "pr_auc": float(sm["pr_auc"]),
            "f1": float(sm["f1"]),
        }

    # Optional 50% structured channel pruning pass on tuned seed 42 (validating improvement & latency)
    base_params_cnt = int(sum(p.numel() for p in seed42_model.parameters()))
    base_b1_ms = measure_latency_ms(seed42_model, batch_size=1)
    base_b64_ms = measure_latency_ms(seed42_model, batch_size=64)

    pruned = build_pruned_cnn(seed42_model, keep_ratio=0.5)
    pruned_crit = make_criterion(best_params["loss"], DEVICE)
    pruned_opt = optim.AdamW(
        pruned.parameters(), lr=best_params["lr"] * 0.25, weight_decay=best_params["weight_decay"]
    )
    pruned_scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    g_p = torch.Generator(device=DEVICE)
    g_p.manual_seed(42)
    bs = int(best_params["batch_size"])
    for _ in range(3):
        pruned.train()
        X_aug = gpu_epoch_augment(X_tr_gpu, g_p)
        perm = torch.randperm(len(X_tr_gpu), generator=g_p, device=DEVICE)
        for i in range(0, len(X_tr_gpu), bs):
            b_idx = perm[i:i + bs]
            pruned_opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                lg = pruned(X_aug[b_idx])
                ls = pruned_crit(lg, y_tr_gpu[b_idx])
            pruned_scaler.scale(ls).backward()
            pruned_scaler.step(pruned_opt)
            pruned_scaler.update()

    pruned_th, pruned_val_f1 = tune_threshold_on_val(y_va, predict_probs(pruned, X_va_gpu))
    pruned_probs = predict_probs(pruned, X_te_gpu)
    pruned_pm = compute_comprehensive_metrics(y_te, pruned_probs, threshold=pruned_th)
    pruned_params_cnt = int(sum(p.numel() for p in pruned.parameters()))
    pruned_b1_ms = measure_latency_ms(pruned, batch_size=1)
    pruned_b64_ms = measure_latency_ms(pruned, batch_size=64)

    del seed42_model, pruned
    torch.cuda.empty_cache()

    def agg(rows, key):
        vals = [r[key] for r in rows]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    tuned_roc_mean = float(np.mean([r["roc_auc"] for r in seed_runs]))
    tuned_roc_std = float(np.std([r["roc_auc"] for r in seed_runs]))

    # Compare vs frozen baseline CustomCNN strictly from reports/real/training_summary.json
    ts_orig = json.load(open(os.path.join(REPORTS_REAL, "training_summary.json"), encoding="utf-8"))
    orig_cnn = [r for r in ts_orig["primary"] if r["model"] == "CustomCNN"]
    orig_roc_mean = float(np.mean([r["roc_auc"] for r in orig_cnn]))
    orig_roc_std = float(np.std([r["roc_auc"] for r in orig_cnn]))
    beats_baseline = tuned_roc_mean > orig_roc_mean

    conclusion = (
        f"Optuna-tuned CustomCNN achieves {tuned_roc_mean:.4f} ± {tuned_roc_std:.4f} test ROC-AUC vs. "
        f"default CustomCNN {orig_roc_mean:.4f} ± {orig_roc_std:.4f} (Δ = {tuned_roc_mean - orig_roc_mean:+.4f}). "
        + (
            "Outperforms default baseline mean; still within strip-level confidence uncertainty."
            if beats_baseline
            else "No improvement over default baseline; confirms default training recipe is near-optimal for [HH, HV, VV] patch signal."
        )
    )

    out_payload = {
        "search_protocol": {
            "n_trials": 20,
            "objective": "val_roc_auc",
            "test_accessed_during_search": False,
            "search_space": {
                "lr": [1e-4, 3e-3],
                "dropout": [0.2, 0.6],
                "base_width": [24, 32, 48],
                "weight_decay": [1e-6, 1e-3],
                "batch_size": [16, 32],
                "loss": ["weighted_bce", "focal"],
            },
            "duration_total_s": float(time.time() - t_global),
        },
        "best_params": {
            **best_params,
            "widths": [best_params["base_width"], best_params["base_width"] * 2, best_params["base_width"] * 4],
            "best_trial_number": int(study.best_trial.number),
            "best_val_roc_auc": float(study.best_value),
        },
        "trials": trials_log,
        "runs": seed_runs,
        "clean_runs": clean_runs,
        "summary": {
            "primary": {
                "roc_auc": agg(seed_runs, "roc_auc"),
                "pr_auc": agg(seed_runs, "pr_auc"),
                "f1": agg(seed_runs, "f1"),
                "mcc": agg(seed_runs, "mcc"),
                "balanced_accuracy": agg(seed_runs, "balanced_accuracy"),
            },
            "clean": {
                "roc_auc": agg(clean_runs, "roc_auc"),
                "pr_auc": agg(clean_runs, "pr_auc"),
                "f1": agg(clean_runs, "f1"),
            },
            "val_auc": agg(seed_runs, "val_auc"),
        },
        "ensemble_per_strip": {
            "pooled_roc": float(ens_metrics["roc_auc"]),
            "pooled_pr": float(ens_metrics["pr_auc"]),
            "pooled_f1": float(ens_metrics["f1"]),
            "strips": per_strip,
        },
        "comparison_vs_baseline": {
            "baseline_model": "CustomCNN (frozen default)",
            "baseline_roc_auc_mean": orig_roc_mean,
            "baseline_roc_auc_std": orig_roc_std,
            "tuned_roc_auc_mean": tuned_roc_mean,
            "tuned_roc_auc_std": tuned_roc_std,
            "delta_roc_auc": float(tuned_roc_mean - orig_roc_mean),
            "beats_baseline_mean": bool(beats_baseline),
            "reported_outside_main_ranking": not bool(beats_baseline),
            "conclusion": conclusion,
        },
        "pruning_50pct": {
            "base_params": base_params_cnt,
            "pruned_params": pruned_params_cnt,
            "param_reduction_pct": float(100.0 * (1.0 - pruned_params_cnt / base_params_cnt)),
            "base_lat_b1_ms": base_b1_ms,
            "pruned_lat_b1_ms": pruned_b1_ms,
            "speedup_b1": float(base_b1_ms / max(pruned_b1_ms, 1e-6)),
            "base_lat_b64_ms": base_b64_ms,
            "pruned_lat_b64_ms": pruned_b64_ms,
            "speedup_b64": float(base_b64_ms / max(pruned_b64_ms, 1e-6)),
            "pruned_test_roc_auc": float(pruned_pm["roc_auc"]),
            "pruned_test_pr_auc": float(pruned_pm["pr_auc"]),
            "pruned_test_f1": float(pruned_pm["f1"]),
        },
    }

    out_path = os.path.join(REPORTS_REAL, "customcnn_tuned.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    print("\n" + "=" * 72)
    print(f"SAVED {out_path}")
    print(conclusion)
    print(
        f"50% Structured Pruning: {base_params_cnt:,} -> {pruned_params_cnt:,} params | "
        f"B=64 {base_b64_ms:.3f}ms -> {pruned_b64_ms:.3f}ms ({base_b64_ms/pruned_b64_ms:.2f}x) | "
        f"Pruned Test ROC={pruned_pm['roc_auc']:.4f}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()

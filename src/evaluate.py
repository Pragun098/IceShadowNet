"""
src/evaluate.py
================
Standardized evaluation metrics, threshold tuning, and block-bootstrap CI calculation
for IceShadowNet lunar polar SAR classification.
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    ConfusionMatrixDisplay, matthews_corrcoef, balanced_accuracy_score,
)



def tune_threshold_on_val(
    val_labels: np.ndarray,
    val_probs: np.ndarray,
    threshold_range: tuple = (0.05, 0.95),
    step: float = 0.01,
) -> tuple[float, float]:
    """
    Tune binary classification threshold strictly on validation set by maximizing F1 score.
    Test labels and test predictions are NEVER accessed or passed to this function.

    Args:
        val_labels: 1D binary array of ground-truth validation labels.
        val_probs: 1D float array of predicted probabilities on validation set.
        threshold_range: (min_threshold, max_threshold) search range.
        step: Grid search step size.

    Returns:
        (best_threshold, best_val_f1): Optimal threshold and corresponding validation F1.
    """
    candidates = np.round(np.arange(threshold_range[0], threshold_range[1] + 1e-5, step), 4)
    best_f1 = -1.0
    best_thresh = 0.5

    for th in candidates:
        preds = (val_probs >= th).astype(int)
        score = f1_score(val_labels, preds, zero_division=0)
        # Prefer higher score; tie-break towards threshold closest to 0.5
        if score > best_f1 or (np.isclose(score, best_f1) and abs(th - 0.5) < abs(best_thresh - 0.5)):
            best_f1 = float(score)
            best_thresh = float(th)

    return best_thresh, best_f1


def compute_ece_and_reliability(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Compute Expected Calibration Error (ECE) and bin reliability statistics.
    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    y_true = np.asarray(y_true).flatten().astype(int)
    y_probs = np.asarray(y_probs).flatten().astype(float)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    mce = 0.0
    bin_accs = []
    bin_confs = []
    bin_counts = []
    
    total_n = max(len(y_true), 1)
    for i, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
        if i == 0:
            in_bin = (y_probs >= bin_lower) & (y_probs <= bin_upper)
        else:
            in_bin = (y_probs > bin_lower) & (y_probs <= bin_upper)
            
        count = int(np.sum(in_bin))
        bin_counts.append(count)
        
        if count > 0:
            acc_val = float(np.mean(y_true[in_bin]))
            conf_val = float(np.mean(y_probs[in_bin]))
            gap = abs(acc_val - conf_val)
            ece += (count / total_n) * gap
            mce = max(mce, gap)
            bin_accs.append(acc_val)
            bin_confs.append(conf_val)
        else:
            bin_accs.append(0.0)
            bin_confs.append((bin_lower + bin_upper) / 2.0)
            
    return {
        "ece": float(ece),
        "mce": float(mce),
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
        "bin_centers": [float((b0 + b1) / 2.0) for b0, b1 in zip(bin_lowers, bin_uppers)],
    }


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    title: str = "Reliability Diagram",
    save_path: str = None,
    n_bins: int = 10,
):
    """
    Plot reliability diagram comparing confidence to empirical accuracy.
    """
    calib = compute_ece_and_reliability(y_true, y_probs, n_bins=n_bins)
    centers = calib["bin_centers"]
    accs = calib["bin_accs"]
    counts = calib["bin_counts"]
    ece = calib["ece"]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 7), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    
    # Perfect calibration line
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    # Reliability bars
    ax1.bar(centers, accs, width=1.0/n_bins, alpha=0.6, color="#1f77b4", edgecolor="black", label=f"Model (ECE: {ece:.3f})")
    ax1.set_ylabel("Empirical Accuracy", fontsize=11)
    ax1.set_ylim([0.0, 1.05])
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)
    
    # Confidence histogram
    ax2.bar(centers, counts, width=1.0/n_bins, alpha=0.7, color="#ff7f0e", edgecolor="black")
    ax2.set_xlabel("Confidence Bin", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_xlim([0.0, 1.0])
    ax2.grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120)
        plt.close()
    return fig


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Compute comprehensive classification metrics including PR-AUC and test prevalence.

    Args:
        y_true: 1D binary array of true labels.
        y_probs: 1D float array of predicted probabilities.
        threshold: Decision threshold for binary prediction.

    Returns:
        Dictionary with accuracy, precision, recall, f1, roc_auc, pr_auc,
        prevalence, threshold, cm, and support.
    """
    y_true = np.asarray(y_true).flatten().astype(int)
    y_probs = np.asarray(y_probs).flatten().astype(float)
    y_pred = (y_probs >= threshold).astype(int)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    mcc  = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    try:
        roc_auc = roc_auc_score(y_true, y_probs)
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = average_precision_score(y_true, y_probs)
    except Exception:
        pr_auc = float(np.mean(y_true))

    calib = compute_ece_and_reliability(y_true, y_probs)

    prevalence = float(np.mean(y_true))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    support_str = f"TP:{tp} FP:{fp} FN:{fn} TN:{tn} (Pos:{tp+fn} Neg:{tn+fp})"

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "mcc": float(mcc),
        "balanced_accuracy": float(bal_acc),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "ece": float(calib["ece"]),
        "mce": float(calib["mce"]),
        "prevalence": float(prevalence),
        "threshold": float(threshold),
        "confusion_matrix": cm,
        "support": support_str,
    }



def block_bootstrap_evaluation(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    strip_ids: np.ndarray,
    threshold: float = 0.5,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    skip_tp_zero: bool = False,
) -> dict:
    """
    Perform block-bootstrap evaluation by resampling entire spatial strips with replacement.
    Accounts for spatial correlation among patches within the same along-track strip.

    Args:
        y_true: 1D array of ground truth binary labels.
        y_probs: 1D array of predicted probabilities.
        strip_ids: 1D array indicating the along-track strip ID for each patch.
        threshold: Classification decision threshold (e.g. tuned on val).
        n_bootstraps: Number of bootstrap iterations (default: 1000).
        confidence_level: Confidence level for intervals (default: 0.95 for 95% CI).
        seed: Random seed for reproducibility.
        skip_tp_zero: If True, skips resamples with TP=0 (conditional on >=1 detection, sensitivity only). Default False.

    Returns:
        Dictionary containing point estimates and 95% CIs for F1, ROC-AUC, and PR-AUC,
        along with block counts and distinct resample metadata.
    """
    from math import comb

    y_true = np.asarray(y_true).flatten().astype(int)
    y_probs = np.asarray(y_probs).flatten().astype(float)
    strip_ids = np.asarray(strip_ids).flatten()

    unique_strips = np.unique(strip_ids)
    strip_map = {s: np.where(strip_ids == s)[0] for s in unique_strips}

    rng = np.random.default_rng(seed)

    f1_list = []
    roc_auc_list = []
    pr_auc_list = []
    mcc_list = []
    bal_acc_list = []
    f1_conditional_list = []
    _cache = {}

    for _ in range(n_bootstraps):
        sampled_strips = rng.choice(unique_strips, size=len(unique_strips), replace=True)
        cache_key = tuple(sorted(sampled_strips.tolist()))
        if cache_key not in _cache:
            sampled_indices = np.concatenate([strip_map[s] for s in cache_key])
            y_boot = y_true[sampled_indices]
            p_boot = y_probs[sampled_indices]
            if len(np.unique(y_boot)) < 2:
                _cache[cache_key] = None
            else:
                pred_boot = (p_boot >= threshold).astype(int)
                f1_val = f1_score(y_boot, pred_boot, zero_division=0)
                mcc_val = matthews_corrcoef(y_boot, pred_boot)
                bal_acc_val = balanced_accuracy_score(y_boot, pred_boot)
                _cache[cache_key] = (
                    f1_val,
                    bool(np.sum(pred_boot == 1) > 0),
                    roc_auc_score(y_boot, p_boot),
                    average_precision_score(y_boot, p_boot),
                    mcc_val,
                    bal_acc_val,
                )

        cached = _cache[cache_key]
        if cached is None:
            continue
        f1_val, has_pos_pred, roc_v, pr_v, mcc_val, bal_acc_val = cached

        # Track conditional F1 (conditional on >=1 detection, sensitivity only)
        if f1_val > 0.0 and has_pos_pred:
            f1_conditional_list.append(f1_val)

        # Skip TP=0 only if explicit flag is set (sensitivity analysis only)
        if skip_tp_zero and (f1_val == 0.0 or not has_pos_pred):
            continue

        f1_list.append(f1_val)
        roc_auc_list.append(roc_v)
        pr_auc_list.append(pr_v)
        mcc_list.append(mcc_val)
        bal_acc_list.append(bal_acc_val)

    alpha = (1.0 - confidence_level) / 2.0
    low_pct = 100.0 * alpha
    high_pct = 100.0 * (1.0 - alpha)

    if len(f1_list) > 0:
        f1_ci = (float(np.percentile(f1_list, low_pct)), float(np.percentile(f1_list, high_pct)))
        roc_auc_ci = (float(np.percentile(roc_auc_list, low_pct)), float(np.percentile(roc_auc_list, high_pct)))
        pr_auc_ci = (float(np.percentile(pr_auc_list, low_pct)), float(np.percentile(pr_auc_list, high_pct)))
        mcc_ci = (float(np.percentile(mcc_list, low_pct)), float(np.percentile(mcc_list, high_pct)))
        bal_acc_ci = (float(np.percentile(bal_acc_list, low_pct)), float(np.percentile(bal_acc_list, high_pct)))
        f1_mean = float(np.mean(f1_list))
        roc_auc_mean = float(np.mean(roc_auc_list))
        pr_auc_mean = float(np.mean(pr_auc_list))
        mcc_mean = float(np.mean(mcc_list))
        bal_acc_mean = float(np.mean(bal_acc_list))
    else:
        # Fallback in extreme edge case
        point = compute_comprehensive_metrics(y_true, y_probs, threshold=threshold)
        f1_ci = (point["f1"], point["f1"])
        roc_auc_ci = (point["roc_auc"], point["roc_auc"])
        pr_auc_ci = (point["pr_auc"], point["pr_auc"])
        mcc_ci = (point["mcc"], point["mcc"])
        bal_acc_ci = (point["balanced_accuracy"], point["balanced_accuracy"])
        f1_mean = point["f1"]
        roc_auc_mean = point["roc_auc"]
        pr_auc_mean = point["pr_auc"]
        mcc_mean = point["mcc"]
        bal_acc_mean = point["balanced_accuracy"]

    n_blocks = len(unique_strips)
    n_distinct = comb(2 * n_blocks - 1, n_blocks) if n_blocks > 0 else 0

    res = {
        "f1_ci": f1_ci,
        "roc_auc_ci": roc_auc_ci,
        "pr_auc_ci": pr_auc_ci,
        "mcc_ci": mcc_ci,
        "bal_acc_ci": bal_acc_ci,
        "f1_mean": f1_mean,
        "roc_auc_mean": roc_auc_mean,
        "pr_auc_mean": pr_auc_mean,
        "mcc_mean": mcc_mean,
        "bal_acc_mean": bal_acc_mean,
        "valid_rounds": len(f1_list),
        "total_rounds": n_bootstraps,
        "n_blocks": n_blocks,
        "n_distinct_resamples": n_distinct,
    }


    if len(f1_conditional_list) > 0:
        res["f1_conditional_ci"] = (
            float(np.percentile(f1_conditional_list, low_pct)),
            float(np.percentile(f1_conditional_list, high_pct)),
        )
        res["f1_conditional_mean"] = float(np.mean(f1_conditional_list))
        res["n_valid_conditional"] = len(f1_conditional_list)
    else:
        res["f1_conditional_ci"] = f1_ci
        res["f1_conditional_mean"] = f1_mean
        res["n_valid_conditional"] = 0

    return res


def get_strip_ids_from_coords(coords: np.ndarray, grid_size: tuple = (1, 20), max_row: float = None) -> np.ndarray:
    """
    Derive spatial along-track strip index from patch coordinates (r, c).
    Reads active_rows, patch_size, stride from config.yaml when max_row is None.
    """
    coords = np.asarray(coords)
    if max_row is None:
        cfg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
        if os.path.isfile(cfg_path):
            import yaml
            with open(cfg_path, "r", encoding="utf-8") as f:
                rcfg = yaml.safe_load(f).get("real_dfsar", {})
            ar = rcfg.get("active_rows", [90624, 319812])
            P = int(rcfg.get("patch_size", 64))
            stride = int(rcfg.get("stride", 32))
            num_rows = int(ar[1]) - int(ar[0])
            max_row = float(((num_rows - P) // stride) * stride)
        else:
            max_row = 229120.0
    block_width = (max_row + 1e-5) / grid_size[1]
    return np.minimum((coords[:, 0] / block_width).astype(int), grid_size[1] - 1)


def evaluate_model(model, dataloader, device, threshold: float = 0.5):
    """
    Evaluates a trained PyTorch model on a DataLoader.
    """
    device = torch.device(device) if isinstance(device, str) else device
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
            for inputs, labels in dataloader:

                inputs = inputs.to(device)
                outputs = model(inputs)
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                all_probs.extend(probs)
                all_labels.extend(labels.numpy().flatten())

    all_labels = np.array(all_labels).astype(int)
    all_probs = np.array(all_probs).astype(float)

    metrics = compute_comprehensive_metrics(all_labels, all_probs, threshold=threshold)
    metrics["probs"] = all_probs
    metrics["labels"] = all_labels
    return metrics



def save_confusion_matrix(cm, save_path):
    """Saves the confusion matrix as an image."""
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Ice", "Potential Ice"])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.savefig(save_path)
    plt.close()

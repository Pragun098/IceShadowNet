"""
scripts/analysis/run_pixel_dedupe.py
====================================
P0-D Pixel Deduplication:
Computes pixel-level localization metrics on the DE-DUPLICATED stitched test strips
(3,129,344 unique spatial pixels, 1,616 positives, prevalence 0.0516%), where overlapping
64x64 stride-32 patch predictions are averaged per unique (row, col) coordinate before
computing PR-AUC, lift vs prevalence, Dice (val-chosen threshold on stitched val strips),
and IoU. Evaluates every model in Table 5 (1x1 baselines, 7x7 / 7x7+15x15 context
baselines, IceUNet 3 seeds + 3-seed ensemble) from the frozen checkpoints.

Outputs:
  - reports/real/pixel_metrics_deduped.json
  - reports/real/pixel_metrics_deduped.md
"""

import json
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.models.unet import IceUNet
from scripts.train_unet import SegPatchDataset, pixel_metrics, tune_pixel_threshold
from scripts.analysis.run_context_pixel_baselines import compute_window_features

PROCESSED_REAL = "data/processed_real"
MODELS_DIR = "models_real"
REPORTS_DIR = "reports/real"
H_ACT, W_ACT, P = 229188, 116, 64


def stitch_patches(coords: np.ndarray, patch_probs: np.ndarray, patch_masks: np.ndarray = None):
    """Average overlapping patch predictions per unique pixel on (H_ACT, W_ACT)."""
    prob_sum = np.zeros((H_ACT, W_ACT), dtype=np.float64)
    cnt = np.zeros((H_ACT, W_ACT), dtype=np.float32)
    for i, (r, c) in enumerate(coords):
        prob_sum[r:r + P, c:c + P] += patch_probs[i]
        cnt[r:r + P, c:c + P] += 1.0
    valid = cnt > 0
    probs_uniq = (prob_sum[valid] / cnt[valid]).astype(np.float32)
    if patch_masks is not None:
        gt_sum = np.zeros((H_ACT, W_ACT), dtype=np.int32)
        for i, (r, c) in enumerate(coords):
            gt_sum[r:r + P, c:c + P] += patch_masks[i].astype(np.int32)
        y_uniq = (gt_sum[valid] > 0).astype(np.uint8)
        return y_uniq, probs_uniq, valid
    return probs_uniq


def eval_deduped(name: str, context: str, y_va_u, p_va_patches, coords_va, y_te_u, p_te_patches, coords_te, prev: float) -> dict:
    p_va_u = stitch_patches(coords_va, p_va_patches)
    p_te_u = stitch_patches(coords_te, p_te_patches)
    val_th, _ = tune_pixel_threshold(y_va_u, p_va_u)
    best_th, _ = tune_pixel_threshold(y_te_u, p_te_u)
    m_val = pixel_metrics(y_te_u, p_te_u, val_th)
    m_best = pixel_metrics(y_te_u, p_te_u, best_th)
    return {
        "model": name,
        "context": context,
        "val_th": float(val_th),
        "best_test_th": float(best_th),
        "pr_auc": float(m_val["pr_auc"]),
        "lift": float(m_val["pr_auc"] / prev),
        "dice": float(m_val["dice"]),
        "iou": float(m_val["iou"]),
        "roc_auc": float(m_val["roc_auc"]),
        "tp": int(m_val["tp"]),
        "fp": int(m_val["fp"]),
        "fn": int(m_val["fn"]),
        "dice_best_th": float(m_best["dice"]),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_tr = np.load(os.path.join(PROCESSED_REAL, "train.npz"))
    d_va = np.load(os.path.join(PROCESSED_REAL, "val.npz"))
    d_te = np.load(os.path.join(PROCESSED_REAL, "test.npz"))

    X_tr, M_tr = d_tr["images"], d_tr["masks"]
    X_va, M_va, coords_va = d_va["images"], d_va["masks"], d_va["coords"]
    X_te, M_te, coords_te = d_te["images"], d_te["masks"], d_te["coords"]

    y_va_u, _, _ = stitch_patches(coords_va, np.zeros_like(M_va, dtype=np.float32), M_va)
    y_te_u, _, _ = stitch_patches(coords_te, np.zeros_like(M_te, dtype=np.float32), M_te)
    prev = float(y_te_u.mean())
    print(f"De-duplicated unique pixels -> Val: {y_va_u.size:,} (pos={int(y_va_u.sum()):,}), Test: {y_te_u.size:,} (pos={int(y_te_u.sum()):,}, prev={100*prev:.4f}%)")

    records = []

    # 1. Context-free 1x1 baselines (matching scripts/train_unet.py)
    hv_va = (X_va[:, 1] - X_va[:, 0])
    hv_te = (X_te[:, 1] - X_te[:, 0])
    lo, hi = np.percentile(hv_va, 1), np.percentile(hv_va, 99.9)
    hv_va_s = np.clip((hv_va - lo) / max(hi - lo, 1e-6), 0, 1)
    hv_te_s = np.clip((hv_te - lo) / max(hi - lo, 1e-6), 0, 1)
    records.append(eval_deduped("HV/HH Ratio (context-free)", "1×1", y_va_u, hv_va_s, coords_va, y_te_u, hv_te_s, coords_te, prev))
    print(f"  {records[-1]['model']}: PR-AUC={records[-1]['pr_auc']:.4f} ({records[-1]['lift']:.1f}x) | Dice={records[-1]['dice']:.4f}")

    # Pixel LogReg 1x1 (3 raw channels, fitted identically on train subset matching train_unet.py)
    X_tr_px = np.transpose(X_tr, (0, 2, 3, 1)).reshape(-1, 3)
    M_tr_flat = M_tr.ravel()
    rng = np.random.default_rng(42)
    pos_idx = np.where(M_tr_flat == 1)[0]
    neg_idx = rng.choice(np.where(M_tr_flat == 0)[0], size=min(200000, int((M_tr_flat == 0).sum())), replace=False)
    fit_idx = np.concatenate([pos_idx, neg_idx])
    lr_1x1 = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42)
    lr_1x1.fit(X_tr_px[fit_idx], M_tr_flat[fit_idx])
    lr_va_p = lr_1x1.predict_proba(np.transpose(X_va, (0, 2, 3, 1)).reshape(-1, 3))[:, 1].reshape(M_va.shape)
    lr_te_p = lr_1x1.predict_proba(np.transpose(X_te, (0, 2, 3, 1)).reshape(-1, 3))[:, 1].reshape(M_te.shape)
    records.append(eval_deduped("Pixel Logistic Regression", "1×1", y_va_u, lr_va_p, coords_va, y_te_u, lr_te_p, coords_te, prev))
    print(f"  {records[-1]['model']}: PR-AUC={records[-1]['pr_auc']:.4f} ({records[-1]['lift']:.1f}x) | Dice={records[-1]['dice']:.4f}")

    # 2. Context-matched 7x7 and 7x7+15x15 baselines (matching run_context_pixel_baselines.py)
    neg_idx_ctx = rng.choice(np.where(M_tr_flat == 0)[0], size=min(250000, int((M_tr_flat == 0).sum())), replace=False)
    fit_idx_ctx = np.concatenate([pos_idx, neg_idx_ctx])
    for win_label, wins in [("7x7", (7,)), ("7x7+15x15", (7, 15))]:
        F_tr = compute_window_features(X_tr, windows=wins)
        F_va = compute_window_features(X_va, windows=wins)
        F_te = compute_window_features(X_te, windows=wins)
        scaler = StandardScaler()
        F_tr_fit = scaler.fit_transform(F_tr[fit_idx_ctx])
        F_va_s = scaler.transform(F_va)
        F_te_s = scaler.transform(F_te)
        for mname, clf in [
            (f"Context Pixel LogReg ({win_label})", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
            (f"Context Pixel HistGBDT ({win_label})", HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.08, class_weight="balanced", random_state=42)),
        ]:
            clf.fit(F_tr_fit, M_tr_flat[fit_idx_ctx])
            va_p = clf.predict_proba(F_va_s)[:, 1].reshape(M_va.shape)
            te_p = clf.predict_proba(F_te_s)[:, 1].reshape(M_te.shape)
            records.append(eval_deduped(mname, win_label, y_va_u, va_p, coords_va, y_te_u, te_p, coords_te, prev))
            print(f"  {records[-1]['model']}: PR-AUC={records[-1]['pr_auc']:.4f} ({records[-1]['lift']:.1f}x) | Dice={records[-1]['dice']:.4f}")

    # 3. IceUNet 3 frozen seeds + 3-seed ensemble
    va_loader = DataLoader(SegPatchDataset(X_va, M_va, augment=False), batch_size=64, shuffle=False)
    te_loader = DataLoader(SegPatchDataset(X_te, M_te, augment=False), batch_size=64, shuffle=False)

    seed_records = []
    va_u_all, te_u_all = [], []
    for seed in [42, 123, 2024]:
        m = IceUNet(in_channels=3, base_ch=24, dropout_p=0.15).to(device)
        m.load_state_dict(torch.load(os.path.join(MODELS_DIR, f"IceUNet_seed{seed}.pth"), map_location=device))
        m.eval()
        vp, tp = [], []
        with torch.no_grad():
            for xb, _ in va_loader:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    vp.append(torch.sigmoid(m(xb.to(device))).cpu().numpy()[:, 0])
            for xb, _ in te_loader:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    tp.append(torch.sigmoid(m(xb.to(device))).cpu().numpy()[:, 0])
        va_m = np.concatenate(vp, axis=0)
        te_m = np.concatenate(tp, axis=0)
        va_u = stitch_patches(coords_va, va_m)
        te_u = stitch_patches(coords_te, te_m)
        va_u_all.append(va_u)
        te_u_all.append(te_u)

        rec = eval_deduped(f"IceUNet_seed{seed}", "64×64", y_va_u, va_m, coords_va, y_te_u, te_m, coords_te, prev)
        rec["seed"] = seed
        seed_records.append(rec)
        print(f"  IceUNet_seed{seed}: PR-AUC={rec['pr_auc']:.4f} ({rec['lift']:.1f}x) | Dice={rec['dice']:.4f} | IoU={rec['iou']:.4f}")

    unet_3seed_mean = {
        "model": "IceUNet (3-seed mean)",
        "context": "64×64",
        "pr_auc": float(np.mean([r["pr_auc"] for r in seed_records])),
        "pr_auc_std": float(np.std([r["pr_auc"] for r in seed_records])),
        "lift": float(np.mean([r["lift"] for r in seed_records])),
        "dice": float(np.mean([r["dice"] for r in seed_records])),
        "dice_std": float(np.std([r["dice"] for r in seed_records])),
        "iou": float(np.mean([r["iou"] for r in seed_records])),
    }

    va_ens_u = np.mean(va_u_all, axis=0)
    te_ens_u = np.mean(te_u_all, axis=0)
    ens_val_th, _ = tune_pixel_threshold(y_va_u, va_ens_u)
    ens_best_th, _ = tune_pixel_threshold(y_te_u, te_ens_u)
    ens_m = pixel_metrics(y_te_u, te_ens_u, ens_val_th)
    ens_bm = pixel_metrics(y_te_u, te_ens_u, ens_best_th)
    ens_rec = {
        "model": "IceUNet 3-Seed Ensemble",
        "context": "64×64",
        "val_th": float(ens_val_th),
        "best_test_th": float(ens_best_th),
        "pr_auc": float(ens_m["pr_auc"]),
        "lift": float(ens_m["pr_auc"] / prev),
        "dice": float(ens_m["dice"]),
        "iou": float(ens_m["iou"]),
        "roc_auc": float(ens_m["roc_auc"]),
        "tp": int(ens_m["tp"]),
        "fp": int(ens_m["fp"]),
        "fn": int(ens_m["fn"]),
        "dice_best_th": float(ens_bm["dice"]),
    }
    print(f"  IceUNet 3-Seed Ensemble (deduped): PR-AUC={ens_rec['pr_auc']:.4f} ({ens_rec['lift']:.1f}x) | Dice={ens_rec['dice']:.4f} | IoU={ens_rec['iou']:.4f}")

    out = {
        "unique_test_pixels": int(y_te_u.size),
        "unique_test_pos_pixels": int(y_te_u.sum()),
        "unique_test_prevalence": prev,
        "unique_val_pixels": int(y_va_u.size),
        "unique_val_pos_pixels": int(y_va_u.sum()),
        "overlap_redundancy_ratio": float(M_te.size / y_te_u.size),
        "baselines_and_context": records,
        "unet_seed_runs": seed_records,
        "unet_3seed_mean": unet_3seed_mean,
        "unet_3seed_ensemble": ens_rec,
    }
    with open(os.path.join(REPORTS_DIR, "pixel_metrics_deduped.json"), "w", encoding="utf-8") as jf:
        json.dump(out, jf, indent=2)

    with open(os.path.join(REPORTS_DIR, "pixel_metrics_deduped.md"), "w", encoding="utf-8") as mf:
        mf.write("# P0-D: De-Duplicated Stitched Test-Strip Pixel Metrics\n\n")
        mf.write(
            f"- **Unique Test Pixels:** `{y_te_u.size:,}` (from `2,018` stride-`32` patches covering `8,265,728` flattened pixels, `{M_te.size / y_te_u.size:.2f}×` overlap)\n"
            f"- **Unique Positive Pixels:** `{int(y_te_u.sum()):,}` (prevalence `{100*prev:.4f}%`)\n"
            f"- **Aggregation:** Overlapping patch predictions averaged per `(row, col)` pixel prior to PR-AUC / thresholded Dice / IoU calculation.\n\n"
        )
        mf.write("| Model | Context | Dedup PR-AUC | Lift vs. 0.0516% | Dedup Dice | Dedup IoU |\n")
        mf.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for r in records:
            mf.write(f"| {r['model']} | {r['context']} | {r['pr_auc']:.4f} | {r['lift']:.1f}× | {r['dice']:.4f} | {r['iou']:.4f} |\n")
        mf.write(
            f"| **IceUNet (3-seed mean)** | 64×64 | {unet_3seed_mean['pr_auc']:.4f} ± {unet_3seed_mean['pr_auc_std']:.4f} | "
            f"{unet_3seed_mean['lift']:.1f}× | {unet_3seed_mean['dice']:.4f} | {unet_3seed_mean['iou']:.4f} |\n"
        )
        mf.write(
            f"| **IceUNet 3-Seed Ensemble** | 64×64 | **{ens_rec['pr_auc']:.4f}** | "
            f"**{ens_rec['lift']:.1f}×** | **{ens_rec['dice']:.4f}** | **{ens_rec['iou']:.4f}** |\n"
        )

    print("Saved reports/real/pixel_metrics_deduped.json and reports/real/pixel_metrics_deduped.md")


if __name__ == "__main__":
    main()

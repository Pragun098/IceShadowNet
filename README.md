# IceShadowNet

**Deep Learning Detection, Pixel-Level Localization, and Statistical Evaluation of Lunar South Polar Radar Anomalies Using Chandrayaan-2 DFSAR L-Band Quad-Pol Data**

> **Disclaimer:** Labels are radar-derived polarimetric proxy labels ($\text{CPR} > 1.0 \land \text{DOP} < 0.13$ on $7 \times 7$ multilooked data) and do **not** confirm physical water ice. All results come from a single scene (`ch2_sar_ncxl_20260308t062017233`) with anisotropic slant-range pixels (`0.505 m` azimuth × `9.593 m` range), testing strip-held-out generalization only.

---

## Quickstart & Deterministic Reproduction

```bash
pip install -r requirements.txt
make reproduce   # runs bash run_all.sh (fixed seeds: 42, 123, 2024)
```

- **Live Report & Dashboard:** https://nish-debug15.github.io/IceShadowNet/ and https://nish-debug15.github.io/IceShadowNet/dashboard/
- **Audit & CI checks:** `python -m pytest tests -v`, `python scripts/check_repo_images.py`, and `python scripts/analysis/number_trace_audit.py`.
- **Gitignored Large Artifacts:** Raw DFSAR TIFFs, `.npz` tensor caches, `.pth` checkpoints, and QGIS-ready `.tif` GeoTIFF exports are excluded from Git and documented in [`reports/real/REPRODUCIBILITY.md`](reports/real/REPRODUCIBILITY.md) (release tag `v1.0-endsem`).

---

## Empirical Findings (Strictly Verified Against `reports/real/*.json`)

1. **Patch Task — Deep Learning Is Not Separable From Logistic Regression:** Across 5-fold blocked-strip CV over all 20 strips (`256`-row azimuth guard buffers), `CustomCNN` (`0.8124 ± 0.0408` ROC-AUC, `0.4760 ± 0.1093` PR-AUC) ties `LogisticRegression` (`0.8118 ± 0.0460` / `0.4921 ± 0.1197`), `ResNet_scratch` (`0.7978 ± 0.0427` / `0.4641 ± 0.1110`), and `IceUNet_mean_prob` (`0.7955 ± 0.0448` / `0.4169 ± 0.1328`). Under paired sub-block bootstrap on the frozen test set (`104` sub-blocks, *within-test-set variability only*), all listed pairs among those four models cross zero—for example, `CustomCNN - LogisticRegression` (`ΔROC-AUC = +0.0228 [-0.0109, +0.0546]`) and `IceUNet_mean_prob - CustomCNN` (`+0.0020 [-0.0092, +0.0108]`) are **not separable**.
2. **ImageNet Pretraining Underperforms:** `ResNet_pretrained` (`0.815` pooled ROC-AUC; `0.7970 ± 0.0123` across 3 seeds) underperforms `ResNet_scratch` (`0.840`) and `CustomCNN` (`0.844`), consistent across seeds, and is not separable under strip CV (within-test-set paired `ΔROC-AUC = +0.0256 [+0.0053, +0.0452]` for `ResNet_scratch - ResNet_pretrained`).
3. **In-Domain SimCLR SSL & Main-Recipe Label Efficiency:** Under the exact main-benchmark recipe (`30 epochs`, `patience=5` on Val ROC-AUC, `lr=1e-3`, `batch_size=16`, `pos_weight=5.09` — resolving an earlier `3-epoch / lr=1e-4` recipe mismatch that had left 100% scratch at `0.769`, pretrained at `0.716`, and CustomCNN at `0.829`), `100%` rows (`0.8215` scratch, `0.7910` pretrained, `0.8344` CustomCNN, `0.8207` LogReg) match Table 2. `ResNet_SSL` (`11,868` unlabeled Train+Val patches) edges out `ResNet_scratch` at `10%`–`25%` (`0.7962` vs `0.7823` at `10%`, `0.8135` vs `0.7906` at `25%`), **yet never beats `CustomCNN` (`0.8145`–`0.8372`–`0.8344`) at any fraction and trails `LogisticRegression` from `10%–50%`** ([`label_efficiency_fairness.md`](reports/real/label_efficiency_fairness.md)).
4. **Pixel Localization vs. Context-Matched Baselines, De-Duplicated Strips, &amp; Inconclusive Phase-Oracle Diagnostic:** `IceUNet` reaches `0.0093 ± 0.0003` PR-AUC (`17.6×` lift over `0.0527%` prevalence; `0.0110` / `20.9×` ensemble vs. `Pixel LogReg 1×1` `0.0012` / `2.3×`), and consistent `0.0117` PR-AUC (`22.7×` lift, `0.0337` Dice) on de-duplicated stitched strips (`3,129,344` unique px). **Context-matched `7×7+15×15` `HistGBDT`** (`0.0077` patch-pixel / `0.0081` deduped PR-AUC) recovers **`82.6%`** (`80.6%` deduped) of single-seed `IceUNet` PR-AUC, while the 3-seed `IceUNet` ensemble achieves a higher point estimate (HistGBDT is a single run, not tested). Under a fixed 30-epoch deterministic 3-seed circular Phase-Oracle diagnostic (not a model contribution; 3-ch seed 42 repeats identically at `0.0094` PR-AUC / `0.0281` Dice), `4-ch` yields `0.0114 ± 0.0004` PR-AUC / `0.0380 ± 0.0029` Dice vs `3-ch` `0.0078 ± 0.0001` / `0.0298 ± 0.0014` (`ΔPR-AUC = +0.0037 ± 0.0003`) — an **inconclusive diagnostic whose gain sits within historical run-to-run variance** (`0.0041` single-seed replay spread).
5. **Selective Prediction Negative Result:** Evaluated on the unified 3-seed `IceUNet` ensemble mean predictor, error-detection AUROC exceeds `Random` (`0.5240`) for `|p - 0.5|` (`0.8310`), `MC Entropy` (`0.8282`), and `Ensemble Variance` (`0.7879`). However, on retained-set performance from `100%` coverage (`0.8456` Patch ROC-AUC) down to `50%` coverage, `Ensemble Variance` (`0.7759`), `MC Entropy` (`0.7616`), and `|p - 0.5|` (`0.7416`) all degrade below `Random` rejection (`0.8491`), and `|p - 0.5|` achieves the best `AURC` (`0.1084` vs `0.1096` MC Entropy, `0.1259` EnsVar, `0.1917` Random). **Uncertainty is not usable for selective rejection on this task.**

---

## Frozen Split & Disclosure

- **Active Rows:** `[90624, 319812]` (`229,188` valid rows = `71.66%` of `319,812 × 116` strip; `13,886` post-buffer patches: `9,828` train [`1,614` pos] / `2,040` val [`335` pos] / `2,018` test [`332` pos]).
- **Split Search Disclosure:** Deterministic non-adjacent strip assignment (`val = [2, 6, 17]`, `test = [0, 8, 15]`, `256`-row azimuth guard buffer) used **label prevalence only** with **zero model feedback**. Manifest frozen in [`data/processed_real/split_manifest.json`](data/processed_real/split_manifest.json) ([`split_rationale.md`](reports/real/split_rationale.md)).

---

## Primary Benchmark Tables

### Per-Test-Strip & 5-Fold Blocked-Strip CV (Patch Level, Prevalence `16.45%`)

| Model | Frozen Pooled ROC / PR / F1 | Strip 0 ROC / PR / F1 | Strip 8 ROC / PR / F1 | Strip 15 ROC / PR / F1 | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CustomCNN** | `0.844 / 0.566 / 0.537` | `0.942 / 0.783 / 0.771` | `0.662 / 0.222 / 0.262` | `0.763 / 0.380 / 0.431` | `0.8124 ± 0.0408` |
| **IceUNet (mean_prob)** | `0.846 / 0.564 / 0.530` | `0.950 / 0.796 / 0.787` | `0.637 / 0.183 / 0.231` | `0.773 / 0.395 / 0.457` | `0.7955 ± 0.0448` |
| **ResNet_scratch** | `0.840 / 0.544 / 0.529` | `0.945 / 0.783 / 0.777` | `0.640 / 0.174 / 0.214` | `0.770 / 0.382 / 0.460` | `0.7978 ± 0.0427` |
| **LogisticRegression** | `0.821 / 0.498 / 0.509` | `0.916 / 0.643 / 0.685` | `0.605 / 0.228 / 0.261` | `0.785 / 0.422 / 0.441` | `0.8118 ± 0.0460` |
| **ResNet_pretrained** | `0.815 / 0.480 / 0.489` | `0.924 / 0.654 / 0.730` | `0.602 / 0.137 / 0.236` | `0.751 / 0.385 / 0.473` | — |
| **DecisionTree** | `0.616 / 0.213 / 0.314` | `0.602 / 0.241 / 0.336` | `0.508 / 0.104 / 0.184` | `0.630 / 0.247 / 0.386` | — |
| *IceUNet (Optuna, single run, excluded from ranking)* | *`0.8497` ROC (single run)* | — | — | — | — |
| *CustomCNN (Optuna, 20 val trials, 3-seed, excluded)* | *`0.8336 ± 0.0048` ROC / `0.5255` PR / `0.5179` F1* | *`0.941`* | *`0.654`* | *`0.754`* | — (Val `0.7905`) |

### Pixel-Level Localization (`8,265,728` Patch Pixels vs. `3,129,344` De-Duplicated Strip Pixels)

| Model | Ctx | Patch PR-AUC | Patch Lift | Patch Dice (Cond.) | Dedup PR-AUC | Dedup Lift | Dedup Dice / IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HV/HH Ratio (context-free) | `1×1` | `0.0011` | `2.2×` | `0.0036` | `0.0011` | `2.2×` | `0.0037 / 0.0019` |
| Pixel LogReg (context-free) | `1×1` | `0.0012` | `2.3×` | `0.0016` | `0.0012` | `2.3×` | `0.0011 / 0.0005` |
| Context Pixel LogReg (7x7) | `7x7` | `0.0058` | `11.0×` | `0.0177` | `0.0060` | `11.6×` | `0.0186 / 0.0094` |
| Context Pixel HistGBDT (7x7) | `7x7` | `0.0072` | `13.7×` | `0.0215` | `0.0076` | `14.6×` | `0.0237 / 0.0120` |
| Context Pixel LogReg (7x7+15x15) | `7x7+15x15` | `0.0067` | `12.7×` | `0.0189` | `0.0068` | `13.2×` | `0.0204 / 0.0103` |
| Context Pixel HistGBDT (7x7+15x15) | `7x7+15x15` | `0.0077` | `14.6×` | `0.0229` | `0.0081` | `15.7×` | `0.0244 / 0.0123` |
| **IceUNet (3-seed mean)** | `64×64` | `0.0093 ± 0.0003` | `17.6×` | `0.0266` (`0.0377–0.0519`) | `0.0100 ± 0.0003` | `19.4×` | `0.0288 / 0.0146` |
| **IceUNet 3-Seed Ensemble** | `64×64` | **`0.0110`** | **`20.9×`** | **`0.0334`** (`0.0539`) | **`0.0117`** | **`22.7×`** | **`0.0337 / 0.0171`** |
| *Intensity 3-ch Control (fixed 30 ep, 3 seeds)* | `64×64` | *`0.0078 ± 0.0001`* | *`14.7× ± 0.2×`* | *`0.0298 ± 0.0014`* | — | — | — |
| *Phase Oracle IceUNet (4-ch CIRCULAR, fixed 30 ep, 3 seeds)* | `64×64` | *`0.0114 ± 0.0004`* | *`21.7× ± 0.8×`* | *`0.0380 ± 0.0029`* | — | — | — |

### Selective Prediction (Unified Ensemble Mean Predictor)

| Rejection Score | AURC (Lower Better) | Error-Detection AUROC | Retained Patch ROC-AUC (`100%` → `50%`) |
| :--- | :---: | :---: | :---: |
| \|p - 0.5\| | `0.1084` | `0.8310` | `0.8456` → `0.7416` |
| MC Entropy | `0.1096` | `0.8282` | `0.8456` → `0.7616` |
| Ensemble Variance | `0.1259` | `0.7879` | `0.8456` → `0.7759` |
| Random | `0.1917` | `0.5240` | `0.8456` → `0.8491` |

### Unified Pruning & CUDA Latency

| Configuration | Non-Zero Params | Patch ROC-AUC (`mean_prob`) | Pixel PR-AUC | Latency `B=1` (ms) | Latency `B=64` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base (0%) | `1,084,681` | `0.8291` | `0.0093` | `2.244` | `10.860` |
| Structured Channel 30% (base_ch=17) | `544,834` | `0.8099` | `0.0065` | `2.220` | `11.441` |
| Structured Channel 50% (base_ch=12) | `271,909` | `0.8474` | `0.0100` | `2.058` | `5.359` |
| Unstructured L1 50% (param reduction) | `543,481` | `0.8372` | `0.0074` | `2.220` | `10.933` |
| Unstructured L1 90% (param reduction) | `110,521` | `0.8273` | `0.0058` | `2.208` | `10.939` |

- Across repeated `B=64` CUDA latency sweeps, `50%` structured channel pruning (`base_ch=12`) yields a measured **`1.24×–2.03×`** speedup range (`12.939 → 9.808 ms` in `structured_pruning.json`; `10.860 → 5.359 ms` in `pruning_unified.json`; `11.179 → 9.035 ms` in duplicate timing), with negligible gain at `B=1` (`2.244 → 2.058 ms`, `1.09×`), no speedup at `30%` structured (`11.441 ms`), and no speedup for unstructured L1 pruning (`10.933 / 10.939 ms`). Repeated `30%`-structured evaluation runs differed by up to `0.02` (`0.0210`) Patch ROC-AUC (`0.8309` vs `0.8099`), placing single-seed AUC variations (`0.8099–0.8474`) within seed and execution noise.

### Georeferencing

- **SRI Overlay Centerline Offset (Headline, `92.79%` Test-Strip Overlap):** `61,857` / `66,664` valid pixels; swath-centerline lateral offset = **`993.8 m` median**, **`2382.0 m` mean**, **`6023.7 m` 90th percentile**.
- **2D SRI Normalized Cross-Correlation (`SLI HH` amplitude on `25 m/px` `SRI HH`, `360,790` overlap px):** Global shift = **`0.0 m`** (`NCC = 0.7443`); along-track thirds: `347.3 m` North (`Δy=300.0 m, Δx=175.0 m`), `0.0 m` Mid, `0.0 m` South; full active-swath lateral centerline offset `194.0 m` median.
- **GCP TPS Interpolation Residual ONLY (`10`-Fold CV across `676` `GCS_MOON` GCPs, `R = 1,737,400 m`):** Median **`307.38 m`**, Mean **`367.98 m`**, Max **`2,377.70 m`** (`~2.4 km` boundary GCP tail; `281.7249 m` max across `5` interior GCPs).

---

## Team & Affiliation

- **Authors:** Nishit Patel, Pragun Lal Shrestha, Pranav Adhikari, Sameera Simha J, Unique Bhakta Shrestha
- **Affiliation:** School of Computer Science and Engineering, RV University, Bengaluru
- **Project Team Roles (`README`):** Data & Labeling, Custom CNN, ResNet, Evaluation & Explainability, Integration & Report.

## Acknowledgement

> This research is based partially on the results obtained from the Chandrayaan-2, second lunar mission of the Indian Space Research Organisation (ISRO), archived at the Indian Space Science Data Centre (ISSDC).

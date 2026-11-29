# IceShadowNet

Leak-free empirical benchmark evaluating deep learning vs. classical linear and context-matched baselines for detecting **candidate ice signatures (`CPR > 1.0 & DOP < 0.13` proxy)** in Chandrayaan-2 DFSAR L-band quad-pol SAR imagery.

> **Scope & Proxy Disclaimer:** Targets are radar-derived polarimetric proxy labels ($\text{CPR} > 1.0 \land \text{DOP} < 0.13$ on $7 \times 7$ multilooked data) and do **not** confirm physical water ice. Evaluation covers a **single scene** (`ch2_sar_ncxl_20260308t062017233`, `13,886` patches across `20` strips with `256`-row buffers; `0.505 m × 9.593 m` pixels), measuring **along-track held-out strip generalization** (`val=[2, 6, 17]`, `test=[0, 8, 15]`).

- **Paper:** [`docs/index.html`](docs/index.html) ([Live Paper](https://nish-debug15.github.io/IceShadowNet/)) · **Dashboard:** [Live Dashboard](https://nish-debug15.github.io/IceShadowNet/dashboard/) · **Report:** [`reports/real/research_report.md`](reports/real/research_report.md) · **Viva Q&A:** [`reports/real/viva_qa.md`](reports/real/viva_qa.md)

## Key Findings

1. **Patch Parity:** On 5-fold blocked-strip CV (`20` strips), `CustomCNN` (`0.8124 ± 0.0408` ROC-AUC) is statistically indistinguishable from 3-feature `LogisticRegression` (`0.8118 ± 0.0460`; paired sub-block bootstrap `ΔROC-AUC = +0.0228 [-0.0109, +0.0546]`). ImageNet pretraining underperforms (`0.7970 ± 0.0123`), and under the exact `30`-epoch recipe, `SimCLR` (`11,868` unlabeled patches) edges out scratch ResNet at low labels yet trails `CustomCNN` across every fraction (`0.8145–0.8344`).
2. **Pixel Localization & Inconclusive Phase Oracle:** `IceUNet` 3-seed ensemble achieves `0.0110` patch PR-AUC / `0.0117` de-duplicated PR-AUC (`22.7×` over `0.0527%` raw / `0.0516%` deduped prevalence), while context-matched `7×7+15×15` `HistGBDT` (single deterministic run, `0.0081` deduped) recovers `80.6%` of single-seed `IceUNet`. Fixed 30-epoch 3-seed circular Phase Oracle (`ΔPR-AUC = +0.0037`) lies within historical replay spread (`0.0041`) and is inconclusive.
3. **Negative Selective Prediction & Georef Limits:** Abstaining via `Ensemble Variance` (`0.7759`) or `MC Entropy` (`0.7616`) at `50%` coverage degrades below `Random` (`0.8491`). Official `25 m/px` SRI overlay (`92.79%` test overlap) exhibits a `993.8 m` median centerline offset (`307.38 m` is internal GCP TPS interpolation residual only).

## Benchmark Summary (Strict JSON Source)

### Per-Test-Strip & 5-Fold Blocked-Strip CV (Patch Level, Prevalence `16.45%`)

| Model | Frozen Pooled ROC / PR / F1 | Strip 0 ROC / PR / F1 | Strip 8 ROC / PR / F1 | Strip 15 ROC / PR / F1 | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CustomCNN** | `0.844 / 0.566 / 0.537` | `0.942 / 0.783 / 0.771` | `0.662 / 0.222 / 0.262` | `0.763 / 0.380 / 0.431` | `0.8124 ± 0.0408` |
| **IceUNet (mean_prob)** | `0.846 / 0.564 / 0.530` | `0.950 / 0.796 / 0.787` | `0.637 / 0.183 / 0.231` | `0.773 / 0.395 / 0.457` | `0.7955 ± 0.0448` |
| **ResNet_scratch** | `0.840 / 0.544 / 0.529` | `0.945 / 0.783 / 0.777` | `0.640 / 0.174 / 0.214` | `0.770 / 0.382 / 0.460` | `0.7978 ± 0.0427` |
| **LogisticRegression** | `0.821 / 0.498 / 0.509` | `0.916 / 0.643 / 0.685` | `0.605 / 0.228 / 0.261` | `0.785 / 0.422 / 0.441` | `0.8118 ± 0.0460` |
| **ResNet_pretrained** | `0.815 / 0.480 / 0.489` | `0.924 / 0.654 / 0.730` | `0.602 / 0.137 / 0.236` | `0.751 / 0.385 / 0.473` | — |
| **DecisionTree** | `0.616 / 0.213 / 0.314` | `0.602 / 0.241 / 0.336` | `0.508 / 0.104 / 0.184` | `0.630 / 0.247 / 0.386` | — |
| *IceUNet (Optuna, single run, excluded from main ranking)* | *`0.8497` ROC (single run)* | — | — | — | — |
| *CustomCNN (Optuna, 20 val trials, 3-seed, excluded from main ranking)* | *`0.8336 ± 0.0048` ROC (`default 0.8379`, near-optimal)* | *`0.941`* | *`0.654`* | *`0.754`* | — (Val `0.7905` vs Test strip-to-strip gap) |

- **Pixel Localization (`IceUNet` vs `HistGBDT`):** `IceUNet` 3-seed ensemble reaches `0.0110` patch (`0.0117` deduped, `0.0337` Dice), while context-matched `7×7+15×15` `HistGBDT` (single deterministic run) hits `0.0077` (`0.0081` deduped).
- **Optuna Companion (`CustomCNN`, excluded from main ranking):** `0.8336 ± 0.0048` did not beat default `0.8379 ± 0.0007` (default recipe near-optimal; Val `0.7905` vs Test `0.8336` gap reflects strip-to-strip difference).

## Pruning & Inference Latency

- **All pruned runs use single `seed 42` + `3-epoch` fine-tuning (NOT zero-shot):** `50%` structured pruning on tuned `CustomCNN` (`87,457` vs `348,289` params, `0.8305` ROC-AUC) gives `1.76×` at **`B=64` only** (`2.42 → 1.38 ms`), while **`B=1` slowed down (`0.86 → 0.96 ms`, `0.90×`)**.
- **`IceUNet` Pruning (RTX 3050 CUDA, `seed 42`, `3-epoch` fine-tune):** `50%` structured (`271,909` params) gives `1.24×–2.03×` at **`B=64` only** (`10.860 → 5.359 ms`; `1.09×` at `B=1`), while `30%` structured (`11.441 ms`; `0.0210` replay diff) and unstructured L1 (`10.933 / 10.939 ms`) yield zero CUDA speedup.

## Repository Layout

- `src/` — Deterministic spatial splitting, quad-pol preprocessing, TPS georeferencing, `CustomCNN` / `ResNet-18` / `IceUNet` / `SimCLR` models.
- `scripts/` — Training pipelines, analysis audits, `render_numbers.py` (single-source doc generator), and `number_trace_audit.py`.
- `reports/real/` — Frozen metric JSONs, `research_report.md`, `viva_qa.md`, `REPRODUCIBILITY.md`, and figures.
- `docs/` — Single-file static interactive research paper ([`docs/index.html`](docs/index.html)).
- `dashboard/` — Static Next.js interactive dashboard deployed to `/IceShadowNet/dashboard/`.
- `tests/` — Pytest invariants verifying zero pixel-extent leakage across strip buffers and pipeline contracts.

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt
make reproduce   # runs bash run_all.sh (fixed seeds: 42, 123, 2024)
```

- **Offline Verification:** `python -m pytest tests -v && python scripts/check_repo_images.py && python scripts/analysis/number_trace_audit.py`
- **Release Assets (`v1.1-final`):** Gitignored raw DFSAR TIFFs, `.npz` splits, `.pth` weights, and polar GeoTIFFs are documented in [`reports/real/REPRODUCIBILITY.md`](reports/real/REPRODUCIBILITY.md).

## Authors, Affiliation & Acknowledgement

- **Authors:** Nishit Patel, Pragun Lal Shrestha, Pranav Adhikari, Sameera Simha J, Unique Bhakta Shrestha
- **Affiliation:** School of Computer Science and Engineering, RV University, Bengaluru
- **ISRO Acknowledgement:** Research based partially on Chandrayaan-2 DFSAR observations archived at ISSDC PRADAN.

## Citation & License

Licensed under the MIT License ([`LICENSE`](LICENSE)).

```bibtex
@misc{iceshadownet2026,
  title       = {IceShadowNet: Lunar South Polar Radar Anomaly Benchmark (Chandrayaan-2 DFSAR)},
  author      = {Patel, Nishit and Shrestha, Pragun Lal and Adhikari, Pranav and Simha J, Sameera and Shrestha, Unique Bhakta},
  year        = {2026},
  institution = {School of Computer Science and Engineering, RV University, Bengaluru},
  note        = {Release tag v1.1-final}
}
```

# Number-Trace Claims Audit (CI-Verified)

Every numeric token across `README.md`, `reports/real/research_report.md`, `reports/real/viva_qa.md`, and `docs/index.html` is extracted and mapped to tracked `reports/real/*.json`, `data/processed_real/split_manifest.json`, or `config.yaml` within rounding tolerance, alongside a recursive leaf-equality check on `dashboard/public/data/segmentation_uncertainty.json`.

## Summary by Audited Artifact

| Audited Artifact | Extracted Numbers | Matched to JSON/Config | Unmapped | Forbidden Overstatements | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `README.md` | `203` | `203` | `0` | `0` | **PASS** |
| `reports/real/research_report.md` | `162` | `162` | `0` | `0` | **PASS** |
| `reports/real/viva_qa.md` | `149` | `149` | `0` | `0` | **PASS** |
| `docs/index.html` | `1497` | `1497` | `0` | `0` | **PASS** |
| `dashboard/public/data/segmentation_uncertainty.json` | recursive leaves | exact match | `0` | `0` | **PASS** |
| `docs/index.html` Abstract Gate | `5` nums / `151` words | limit `<=5` / `<=200` | `0` | `0` | **PASS** |

**Overall Number-Trace Audit:** `PASSED` (`2011/2011` doc numbers traced; `0` dashboard JSON leaf mismatches; `0` forbidden phrases; words=151/200, nums=5/5 (['0.8124', '0.8118', '0.0110', '0.0077', '993.8'])).

## Representative Source-Key Traces

| Document | Line | Printed Token | Traced JSON / Config Key | Exact Source Value |
| :--- | :---: | :---: | :--- | :---: |
| `README.md` | 3 | `1.0` | `config.yaml.data.ohrc_channels` | `1` |
| `README.md` | 3 | `0.13` | `config.yaml.real_dfsar.dop_threshold` | `0.13` |
| `README.md` | 5 | `7` | `config.yaml.real_dfsar.multilook_window` | `7` |
| `README.md` | 5 | `13,886` | `derived: total_patches (train+val+test)` | `13886` |
| `README.md` | 5 | `20` | `config.yaml.real_dfsar.grid_size[1]` | `20` |
| `README.md` | 5 | `256` | `config.yaml.data.patch_size` | `256` |
| `README.md` | 5 | `0.505` | `ssl_label_efficiency.json.raw_runs[25].f1` | `0.505006` |
| `README.md` | 5 | `9.593` | `georef_summary.json.range_spacing_m` | `9.59336` |
| `README.md` | 5 | `2,` | `config.yaml.data.dfsar_channels` | `2` |
| `README.md` | 5 | `6,` | `config.yaml.real_dfsar.val_strips[1]` | `6` |
| `README.md` | 5 | `17` | `config.yaml.real_dfsar.val_strips[2]` | `17` |
| `README.md` | 5 | `0,` | `config.yaml.real_dfsar.test_strips[0]` | `0` |
| `README.md` | 5 | `8,` | `config.yaml.split.grid_size[0]` | `8` |
| `README.md` | 5 | `15` | `config.yaml.real_dfsar.test_strips[2]` | `15` |
| `README.md` | 11 | `5` | `config.yaml.real_dfsar.min_positive_pixels` | `5` |
| `README.md` | 11 | `0.8124` | `derived: five_fold_cv[CustomCNN].roc_mean` | `0.812389` |
| `README.md` | 11 | `0.0408` | `derived: five_fold_cv[CustomCNN].roc_std` | `0.0407922` |
| `README.md` | 11 | `3` | `block6_stats.json.five_fold_cv[8].fold` | `3` |
| `README.md` | 11 | `0.8118` | `derived: five_fold_cv[LogisticRegression].roc_mean` | `0.811761` |
| `README.md` | 11 | `0.0460` | `derived: five_fold_cv[LogisticRegression].roc_std` | `0.0459816` |
| `README.md` | 11 | `+0.0228` | `phase_oracle_diagnostic.json.curves.intensity_3ch.2024[16].test_dice` | `0.0227848` |
| `README.md` | 11 | `-0.0109` | `block6_stats.json.paired_subblock_bootstrap[0].delta_roc_ci[0]` | `-0.0109476` |
| `README.md` | 11 | `+0.0546` | `block6_stats.json.paired_subblock_bootstrap[0].delta_roc_ci[1]` | `0.0546464` |
| `README.md` | 11 | `0.7970` | `derived: training_summary.primary[ResNet_pretrained].roc_mean` | `0.79696` |
| `README.md` | 11 | `0.0123` | `phase_oracle_diagnostic.json.curves.intensity_3ch.2024[12].test_iou` | `0.0122986` |
| `README.md` | 11 | `30` | `config.yaml.training.epochs` | `30` |
| `README.md` | 11 | `11,868` | `derived: train_val_patches` | `11868` |
| `README.md` | 11 | `0.8145` | `label_efficiency_fairness.json.summary[12].roc_auc_mean` | `0.814457` |
| `README.md` | 11 | `0.8344` | `circularity_ablation.json.sensitivity[5].model_roc_auc` | `0.83442` |
| `README.md` | 12 | `0.0110` | `phase_oracle_diagnostic.json.curves.phase_oracle_4ch.2024[18].test_pr_auc` | `0.0110009` |
| `README.md` | 12 | `0.0117` | `pixel_metrics_deduped.json.unet_3seed_ensemble.pr_auc` | `0.0117432` |
| `README.md` | 12 | `22.7` | `phase_oracle_diagnostic.json.phase_oracle_4ch.runs[1].lift` | `22.7058` |
| `README.md` | 12 | `0.0527` | `context_pixel_baselines.json.pixel_prevalence (%)` | `0.0526632` |
| `README.md` | 12 | `0.0516` | `pixel_metrics_deduped.json.unique_test_prevalence (%)` | `0.0516402` |
| `README.md` | 12 | `+15` | `config.yaml.real_dfsar.test_strips[2]` | `15` |
| `README.md` | 12 | `0.0081` | `phase_oracle_diagnostic.json.curves.phase_oracle_4ch.2024[13].val_pr_auc` | `0.00809273` |
| `README.md` | 12 | `80.6` | `customcnn_tuned.json.clean_runs[2].pr_auc (%)` | `80.6497` |
| `README.md` | 12 | `+0.0037` | `pixel_metrics_deduped.json.baselines_and_context[0].dice` | `0.00369797` |
| `README.md` | 12 | `0.0041` | `phase_oracle_diagnostic.json.variance_analysis.historical_nondeterministic_early_stop_spread.task662_run1_vs_run2_4ch_seed42_pr_diff` | `0.0041` |
| `README.md` | 13 | `0.7759` | `block1_benchmark_report.json[7].clean_ablation.bal_acc_val_th` | `0.775924` |

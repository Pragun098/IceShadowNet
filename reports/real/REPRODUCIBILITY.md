# Reproducibility & Large Binary Assets (`v1.1-final`)

Large raw data, tensor caches, trained model checkpoints, and GeoTIFF outputs are excluded from Git via `.gitignore` so the public repository remains lightweight while all reported metrics in `reports/real/*.json` stay reproducible from fixed seeds (`42, 123, 2024`).

## Release Asset Checklist (GitHub Release `v1.1-final`)

| Category | Paths (Gitignored) | Purpose / Verification Role |
| :--- | :--- | :--- |
| **Raw DFSAR L1A PDS4** | `data/raw/sar_nxcl/*.tif`, `*.xml` | Chandrayaan-2 DFSAR L1A quad-pol SLI (`ch2_sar_ncxl_20260308t062017233`) obtained from ISRO ISSDC PRADAN (`https://pradan.issdc.gov.in/ch2/`). |
| **Frozen Split Tensors** | `data/processed_real/{train,val,test}.npz` | Strip-buffered `64×64` `[HH, HV, VV]` tensors + proxy masks aligned with tracked `data/processed_real/split_manifest.json`. |
| **Model Checkpoints** | `models_real/{CustomCNN,ResNet_scratch,ResNet_pretrained,IceUNet}_seed{42,123,2024}.pth`, `models_real/ablation_*.pth`, `models_real/pruned_*.pth`, `models_real/simclr_*.pth` | Saved weights for offline evaluation, Step 4 ICE MAP rendering (`IceUNet_seed*.pth`), and Grad-CAM generation. |
| **Polar GeoTIFF Mosaics** | `reports/real/maps/test_strips_prob_uncertainty_{moon_stereo,slant_range}.tif` | Warped IceUNet ensemble overlays in Moon South Polar Stereographic (`R = 1,737,400 m`). |

## End-to-End Pipeline & Tuning Scripts

- **Primary Pipeline:** `pip install -r requirements.txt` followed by `make reproduce` (`bash run_all.sh`).
- **Exploratory Optuna CustomCNN Companion:** `python -m scripts.analysis.tune_customcnn` reproduces `reports/real/customcnn_tuned.json` (`20` val-only trials, 3-seed evaluation outside main ranking, and single-seed `50%` channel pruning with 3-epoch fine-tuning).
- **Stage Visuals & Dashboard Build:**
  - `dashboard/public/data/pipeline_stages/` contains tracked WebP renders (`stage1_raw_hh.webp`–`stage8_patch_grid.webp` and `icemap_strip{0,8,15}_{radar,gt,prob}.webp`, all `<= 500 KB`) consumed by the landing Step 4 multi-strip selector.
  - Regenerate ICE MAPs and JSON exports: `python -m scripts.analysis.export_dashboard_data --stages-only` (or omit `--stages-only` when raw DFSAR L1A `.tif` files are present).
  - Build static Next.js export: `cd dashboard && npm ci && npm run build`.
  - Regenerate docs & verify strict number tracing: `python -m scripts.analysis.render_numbers && python -m scripts.analysis.number_trace_audit`.

## Attaching Release Assets via GitHub CLI

```bash
gh release create v1.1-final \
  data/processed_real/*.npz \
  models_real/*.pth \
  reports/real/maps/*.tif \
  --title "IceShadowNet (v1.1-final)" \
  --notes "Frozen release assets: processed tensors, multi-seed checkpoints, and Moon Polar Stereographic GeoTIFF exports."
```

# P0-D: De-Duplicated Stitched Test-Strip Pixel Metrics

- **Unique Test Pixels:** `3,129,344` (from `2,018` stride-`32` patches covering `8,265,728` flattened pixels, `2.64×` overlap)
- **Unique Positive Pixels:** `1,616` (prevalence `0.0516%`)
- **Aggregation:** Overlapping patch predictions averaged per `(row, col)` pixel prior to PR-AUC / thresholded Dice / IoU calculation.

| Model | Context | Dedup PR-AUC | Lift vs. 0.0516% | Dedup Dice | Dedup IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HV/HH Ratio (context-free) | 1×1 | 0.0011 | 2.2× | 0.0037 | 0.0019 |
| Pixel Logistic Regression | 1×1 | 0.0012 | 2.3× | 0.0011 | 0.0005 |
| Context Pixel LogReg (7x7) | 7x7 | 0.0060 | 11.6× | 0.0186 | 0.0094 |
| Context Pixel HistGBDT (7x7) | 7x7 | 0.0076 | 14.6× | 0.0237 | 0.0120 |
| Context Pixel LogReg (7x7+15x15) | 7x7+15x15 | 0.0068 | 13.2× | 0.0204 | 0.0103 |
| Context Pixel HistGBDT (7x7+15x15) | 7x7+15x15 | 0.0081 | 15.7× | 0.0244 | 0.0123 |
| **IceUNet (3-seed mean)** | 64×64 | 0.0100 ± 0.0003 | 19.4× | 0.0288 | 0.0146 |
| **IceUNet 3-Seed Ensemble** | 64×64 | **0.0117** | **22.7×** | **0.0337** | **0.0171** |

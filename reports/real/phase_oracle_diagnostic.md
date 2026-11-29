# P0-A: Deterministic 30-Epoch Phase Oracle Diagnostic (Circular — NOT a Model Contribution)

> **Warning (Circular Diagnostic):** Fixed 30-epoch budget without early stopping across seeds `42, 123, 2024` (`cudnn.deterministic = True`).

| Model (3 Seeds, Ep 30, Val-Chosen Th) | Inputs | Pixel PR-AUC | Lift vs. 0.0527% | Dice | IoU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **IceUNet (3-ch Intensity Only)** | `[HH, HV, VV]` | 0.0078 ± 0.0001 | 14.7× ± 0.2× | 0.0298 ± 0.0014 | 0.0151 ± 0.0007 |
| **Phase Oracle IceUNet (4-ch, CIRCULAR)** | `[HH, HV, VV, γ_HHVV]` | 0.0114 ± 0.0004 | 21.7× ± 0.8× | 0.0380 ± 0.0029 | 0.0194 ± 0.0015 |

- **Paired Difference (`4-ch − 3-ch` across seeds):** `ΔPR-AUC = +0.0037 ± 0.0003`, `ΔDice = +0.0082 ± 0.0030`.

## Per-Seed Breakdown (Epoch 30)

| Variant | Seed | Ep | Val Th | Pixel PR-AUC | Lift | Dice | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3-ch Intensity | 42 | 30 | 0.60 | 0.0077 | 14.7× | 0.0290 | 0.0147 |
| 3-ch Intensity | 123 | 30 | 0.55 | 0.0079 | 15.0× | 0.0285 | 0.0145 |
| 3-ch Intensity | 2024 | 30 | 0.55 | 0.0077 | 14.6× | 0.0318 | 0.0161 |
| 4-ch Phase Oracle | 42 | 30 | 0.55 | 0.0110 | 20.9× | 0.0340 | 0.0173 |
| 4-ch Phase Oracle | 123 | 30 | 0.55 | 0.0120 | 22.7× | 0.0407 | 0.0208 |
| 4-ch Phase Oracle | 2024 | 30 | 0.50 | 0.0113 | 21.5× | 0.0393 | 0.0200 |

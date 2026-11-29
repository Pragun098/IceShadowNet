# IceShadowNet Dashboard

Static Next.js 14 dashboard served under `/IceShadowNet/dashboard/` via GitHub Pages (`output: "export"`).

- **Source of Truth:** Reads exported JSON artifacts generated into `dashboard/public/data/` from `reports/real/*.json` and `data/processed_real/split_manifest.json` via `python -m scripts.analysis.export_dashboard_data`.
- **Local Development:**
  ```bash
  npm ci
  npm run dev
  ```
- **Static Export Build:**
  ```bash
  npm run build
  ```

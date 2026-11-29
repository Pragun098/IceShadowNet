"use client";

import React, { useMemo, useState } from "react";
import {
  getSegmentationUncertaintyData,
  getPipelineStagesData,
  fmt,
  fmtPct,
  fmtSigned,
} from "../../lib/data";
import { withBasePath } from "../../lib/basePath";
import { PageIntro } from "../../components/PageIntro";
import { SectionHeader } from "../../components/SectionHeader";
import { StatCard } from "../../components/StatCard";
import { Callout } from "../../components/Callout";
import { FigureCard } from "../../components/FigureCard";
import { DataTable, ColumnDef } from "../../components/DataTable";

interface PixelRow {
  model: string;
  context: string;
  pr_auc: number;
  lift: number;
  dice: number;
  iou: number;
  roc_auc: number;
  tp: number;
  fp: number;
  isEnsemble?: boolean;
}

interface HardenedRow {
  model: string;
  raw_dice: number;
  cc_dice: number;
  raw_cond_dice: number;
  cc_cond_dice: number;
  raw_patch_f1: number;
  cc_patch_f1: number;
  raw_fp: number;
  cc_fp: number;
}

interface PruneRow {
  config: string;
  nonzero_params: number;
  patch_roc_auc: number;
  pixel_pr_auc: number;
  lat_b1_ms: number;
  lat_b64_ms: number;
}

export default function SegmentationPage() {
  const seg = getSegmentationUncertaintyData();
  const pipeline = getPipelineStagesData();

  const pmd = seg.pixel_metrics_deduped;
  const unetEns = pmd.unet_3seed_ensemble;
  const histCtx = pmd.baselines_and_context.find(
    (b) => b.model.includes("HistGBDT") && b.model.includes("7x7+15x15")
  )!;
  const unch = seg.uncertainty_hardened;
  const gs = seg.georef_summary;
  const g10 = seg.georef_10fold;
  const ora = seg.phase_oracle;
  const sel = seg.selective_redone;

  const [oracleMetric, setOracleMetric] = useState<"test_pr_auc" | "test_dice">("test_pr_auc");

  const pixelRows: PixelRow[] = useMemo(() => {
    const out: PixelRow[] = [
      ...pmd.baselines_and_context.map((b) => ({
        model: b.model,
        context: b.context,
        pr_auc: b.pr_auc,
        lift: b.lift,
        dice: b.dice,
        iou: b.iou,
        roc_auc: b.roc_auc,
        tp: b.tp,
        fp: b.fp,
      })),
      ...pmd.unet_seed_runs.map((u) => ({
        model: u.model,
        context: u.context,
        pr_auc: u.pr_auc,
        lift: u.lift,
        dice: u.dice,
        iou: u.iou,
        roc_auc: u.roc_auc,
        tp: u.tp,
        fp: u.fp,
      })),
      {
        model: unetEns.model,
        context: unetEns.context,
        pr_auc: unetEns.pr_auc,
        lift: unetEns.lift,
        dice: unetEns.dice,
        iou: unetEns.iou,
        roc_auc: unetEns.roc_auc,
        tp: unetEns.tp,
        fp: unetEns.fp,
        isEnsemble: true,
      },
    ];
    return out;
  }, [pmd, unetEns]);

  const pixelCols: ColumnDef<PixelRow>[] = [
    {
      key: "model",
      label: "Model / Baseline",
      render: (r) => (
        <span className={r.isEnsemble ? "font-bold text-ice-500" : "font-medium text-ink"}>
          {r.model}
        </span>
      ),
    },
    {
      key: "context",
      label: "Context",
      render: (r) => <span className="font-mono text-xs text-muted">{r.context}</span>,
    },
    {
      key: "pr_auc",
      label: "Pixel PR-AUC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      tooltipTerm: "PR-AUC",
      numericValue: (r) => r.pr_auc,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-ice-500" : "text-ink"}>
          {fmt(r.pr_auc, 4)}
        </span>
      ),
    },
    {
      key: "lift",
      label: "Lift vs Base",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.lift,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-ink"}>
          {fmt(r.lift, 1)}&times;
        </span>
      ),
    },
    {
      key: "dice",
      label: "Dice (Val Th)",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      tooltipTerm: "Dice",
      numericValue: (r) => r.dice,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-good" : "text-ink"}>
          {fmt(r.dice, 4)}
        </span>
      ),
    },
    {
      key: "iou",
      label: "IoU",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      tooltipTerm: "IoU",
      numericValue: (r) => r.iou,
      render: (r) => <span className="text-muted">{fmt(r.iou, 4)}</span>,
    },
    {
      key: "tp_fp",
      label: "TP / FP (px)",
      align: "right",
      numericValue: (r) => r.fp,
      render: (r) => (
        <span className="text-xs text-muted">
          {r.tp.toLocaleString("en-US")} / {r.fp.toLocaleString("en-US")}
        </span>
      ),
    },
  ];

  const hardenedRows: HardenedRow[] = (seg.pixel_metrics_hardened || []).map((row) => ({
    model: row.model,
    raw_dice: row.raw.dice,
    cc_dice: row.cc_ge5.dice,
    raw_cond_dice: row.raw.cond_dice,
    cc_cond_dice: row.cc_ge5.cond_dice,
    raw_patch_f1: row.raw.patch_ge5_f1,
    cc_patch_f1: row.cc_ge5.patch_ge5_f1,
    raw_fp: row.raw.fp,
    cc_fp: row.cc_ge5.fp,
  }));

  const hardenedCols: ColumnDef<HardenedRow>[] = [
    { key: "model", label: "Model", render: (r) => <span className="font-semibold text-ink">{r.model}</span> },
    {
      key: "raw_dice",
      label: "Raw Dice",
      align: "right",
      numericValue: (r) => r.raw_dice,
      render: (r) => <span>{fmt(r.raw_dice, 4)}</span>,
    },
    {
      key: "cc_dice",
      label: "CC >= 5 px Dice",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.cc_dice,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-good" : "text-ink"}>{fmt(r.cc_dice, 4)}</span>
      ),
    },
    {
      key: "cond_dice",
      label: "Cond Dice (pos strips)",
      align: "right",
      numericValue: (r) => r.cc_cond_dice,
      render: (r) => <span className="text-muted">{fmt(r.cc_cond_dice, 4)}</span>,
    },
    {
      key: "patch_f1",
      label: "Patch F1 (>=5 px)",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.cc_patch_f1,
      render: (r) => <span className="text-ink">{fmt(r.cc_patch_f1, 4)}</span>,
    },
    {
      key: "fp_drop",
      label: "FP Pixels (Raw -> CC>=5)",
      align: "right",
      numericValue: (r) => r.raw_fp - r.cc_fp,
      render: (r) => (
        <span className="text-xs text-muted">
          {r.raw_fp.toLocaleString("en-US")} &rarr; {r.cc_fp.toLocaleString("en-US")}
        </span>
      ),
    },
  ];

  // Phase oracle 30-epoch mean curves
  const oracleMeanCurves = useMemo(() => {
    const calcVariant = (key: "intensity_3ch" | "phase_oracle_4ch") => {
      const seeds = Object.values(ora.curves[key]);
      const nEp = seeds[0].length;
      const pts = [];
      for (let i = 0; i < nEp; i++) {
        const vals = seeds.map((s) => s[i][oracleMetric]);
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        pts.push({ epoch: seeds[0][i].epoch, val: mean });
      }
      return pts;
    };
    return {
      threeCh: calcVariant("intensity_3ch"),
      fourCh: calcVariant("phase_oracle_4ch"),
    };
  }, [ora.curves, oracleMetric]);

  const pruneRows: PruneRow[] = seg.pruning_unified || [];
  const pruneCols: ColumnDef<PruneRow>[] = [
    { key: "config", label: "Model / Pruning Level", render: (r) => <span className="font-semibold text-ink">{r.config}</span> },
    {
      key: "params",
      label: "Active Params",
      align: "right",
      sortable: true,
      higherIsBetter: false,
      numericValue: (r) => r.nonzero_params,
      render: (r) => <span>{r.nonzero_params.toLocaleString("en-US")}</span>,
    },
    {
      key: "patch_roc",
      label: "Patch ROC-AUC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.patch_roc_auc,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-ink"}>{fmt(r.patch_roc_auc, 4)}</span>
      ),
    },
    {
      key: "px_pr",
      label: "Pixel PR-AUC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.pixel_pr_auc,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-ice-500" : "text-ink"}>{fmt(r.pixel_pr_auc, 4)}</span>
      ),
    },
    {
      key: "lat1",
      label: "B=1 Latency (ms)",
      align: "right",
      sortable: true,
      higherIsBetter: false,
      numericValue: (r) => r.lat_b1_ms,
      render: (r) => <span className="text-muted">{fmt(r.lat_b1_ms, 2)} ms</span>,
    },
    {
      key: "lat64",
      label: "B=64 Latency (ms)",
      align: "right",
      sortable: true,
      higherIsBetter: false,
      numericValue: (r) => r.lat_b64_ms,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-good" : "text-ink"}>{fmt(r.lat_b64_ms, 2)} ms</span>
      ),
    },
  ];

  const selColors: Record<string, { color: string; dash?: string }> = {
    "|p - 0.5|": { color: "var(--ice)" },
    "MC Entropy": { color: "var(--accent)" },
    "Ensemble Variance": { color: "var(--warning)" },
    Random: { color: "var(--text-muted)", dash: "5 4" },
  };

  return (
    <div className="space-y-12">
      <PageIntro
        eyebrow="SEGMENTATION, UNCERTAINTY & GEOREFERENCING"
        title="Pixel Localization, Selective Risk, Phase Oracle, and Spatial Alignment"
        whatShows={`Pixel-level segmentation on ${(pmd.unique_test_pixels / 1e6).toFixed(
          2
        )}M de-duplicated test pixels (prevalence ${fmtPct(
          pmd.unique_test_prevalence,
          4
        )}), connected-component hardening, 30-epoch phase-oracle diagnostics, selective prediction, structured channel pruning, and SAR-to-LRO georeferencing offsets.`}
        takeaway="3-seed IceUNet ensemble achieves 22.7× baseline lift on de-duplicated PR-AUC (0.0117), outperforming multi-scale context trees (0.0081), while absolute pixel Dice stays low (0.0337) and ensemble variance does not beat confidence on abstention."
        provenance="reports/real/pixel_metrics_deduped.json, uncertainty_hardened.json, selective_redone.json, phase_oracle_diagnostic.json, pruning_unified.json, georef_summary.json"
      />

      {/* TOP SUMMARY CARDS */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Deduped Ensemble PR-AUC"
          tooltipTerm="PR-AUC"
          value={`${fmt(unetEns.pr_auc, 4)} (${fmt(unetEns.lift, 1)}×)`}
          unitOrNote={`Vs ${fmt(histCtx.pr_auc, 4)} best context HistGBDT (${fmt(histCtx.lift, 1)}×). Dice ${fmt(unetEns.dice, 4)}.`}
          provenance="pixel_metrics_deduped.json"
          tone="ice"
        />
        <StatCard
          label="Connected Component CC>=5"
          tooltipTerm="Dice"
          value={`${fmt(hardenedRows[0]?.cc_dice ?? 0, 4)}`}
          unitOrNote={`Seed 42 raw ${fmt(hardenedRows[0]?.raw_dice ?? 0, 4)}; drops small isolated FP specks without losing clusters.`}
          provenance="pixel_metrics_hardened.json"
          tone="good"
        />
        <StatCard
          label="Deep Ensemble BSS"
          tooltipTerm="BSS"
          value={fmt(unch.calibration_brier.deep_ensemble.brier_skill_score, 2)}
          unitOrNote={`Weighted loss inflates probs (${fmt(unch.calibration_brier.deep_ensemble.mean_prob_on_negatives, 3)} on neg vs ${fmt(pmd.unique_test_prevalence, 4)} prev).`}
          provenance="uncertainty_hardened.json"
          tone="negative"
        />
        <StatCard
          label="SRI Swath Overlay Offset"
          tooltipTerm="NCC"
          value={`${fmt(gs.swath_offset_median_m, 1)} m`}
          unitOrNote={`Median LRO vs SAR swath misalignment (${fmt(gs.overlap_pct, 1)}% overlap). 10-fold GCP LOOCV residual = ${fmt(g10.ten_fold_median_m, 1)} m.`}
          provenance="georef_summary.json & georef_10fold.json"
          tone="warning"
        />
      </div>

      {/* SECTION 1: DE-DUPLICATED PIXEL TABLE */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="01 · PIXEL LOCALIZATION (DE-DUPLICATED)"
          title={`Unique test pixels (N=${pmd.unique_test_pixels.toLocaleString("en-US")}, ${pmd.unique_test_pos_pixels.toLocaleString("en-US")} positive = ${fmtPct(
            pmd.unique_test_prevalence,
            4
          )})`}
          subtitle={`Averaging overlapping 64×64 stride-32 predictions eliminates ${fmt(
            pmd.overlap_redundancy_ratio,
            2
          )}× pixel double-counting before evaluation at validation-chosen thresholds.`}
        />
        <DataTable
          rows={pixelRows}
          columns={pixelCols}
          rowKey={(r) => `${r.model}_${r.context}`}
          initialSortKey="pr_auc"
          caption="1×1 context-free ratios, 7×7 and 7×7+15×15 context tree/linear models, individual IceUNet seeds, and 3-seed IceUNet ensemble."
        />

        <DataTable
          rows={hardenedRows}
          columns={hardenedCols}
          rowKey={(r) => r.model}
          caption="Post-processing check: retaining only connected components with >= 5 predicted pixels (matching the ground-truth patch definition)."
        />

        <FigureCard
          figureLabel="Figure 1 · Qualitative Stitched Pixel Overlays"
          title="IceUNet highlights depolarized corridors alongside dense false-alarm clutter"
          caption="Test-strip visualizations comparing ground-truth CPR>1 & DOP<0.13 candidate-ice masks (cyan) against raw IceUNet predictions and isotropic Strip 0 map."
          whatAmILookingAt="Top: stitched Strip 0 isotropic 1:1 probability map. Bottom: multi-patch overlay comparison showing true detections vs. false positives on depolarized regolith."
          provenance="dashboard/public/data/segmentation/unet_overlays.png & pipeline_stages/icemap_strip0_prob.webp"
        >
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
            <img
              src={withBasePath(`/${pipeline.ice_map.prob_image}`)}
              alt="Strip 0 isotropic physical 1:1 IceUNet probability overlay"
              width={540}
              height={540}
              className="w-full h-auto rounded border border-line bg-surface"
            />
            <img
              src={withBasePath("/data/segmentation/unet_overlays.png")}
              alt="U-Net segmentation ground truth vs prediction overlays"
              width={900}
              height={600}
              className="w-full h-auto rounded border border-line bg-surface"
            />
          </div>
        </FigureCard>
      </section>

      {/* SECTION 2: PHASE ORACLE NEGATIVE DIAGNOSTIC */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="02 · CIRCULAR PHASE ORACLE DIAGNOSTIC"
          title="Does feeding circular polarimetric phase CPR solve localization?"
          subtitle="Controlled fixed 30-epoch budget (no early stopping, cuDNN deterministic=True) across 3 seeds testing 3-ch raw intensity vs. 4-ch [HH, HV, VV, CPR]."
        />

        <Callout
          variant="negative-result"
          title={`Inconclusive diagnostic: paired ΔPR-AUC (+${fmt(
            ora.variance_analysis.paired_delta_4ch_minus_3ch.mean_pr_auc,
            4
          )}) falls within historical nondeterministic run spread (${fmt(
            ora.variance_analysis.historical_nondeterministic_early_stop_spread
              .task662_run1_vs_run2_4ch_seed42_pr_diff,
            4
          )})`}
          provenance="reports/real/phase_oracle_diagnostic.json"
        >
          While deterministic 30-epoch runs give mean{" "}
          <span className="font-mono numeral">
            {fmt(ora.phase_oracle_4ch.summary.pr_auc.mean, 4)} &plusmn;{" "}
            {fmt(ora.phase_oracle_4ch.summary.pr_auc.std, 4)}
          </span>{" "}
          (4-ch) vs.{" "}
          <span className="font-mono numeral">
            {fmt(ora.intensity_3ch.summary.pr_auc.mean, 4)} &plusmn;{" "}
            {fmt(ora.intensity_3ch.summary.pr_auc.std, 4)}
          </span>{" "}
          (3-ch), absolute localization stays low (Dice{" "}
          <span className="font-mono numeral">
            {fmt(ora.phase_oracle_4ch.summary.dice.mean, 4)}
          </span>
          ). Note: adding CPR directly as an input is strictly circular (label proxy uses CPR&gt;1) and is diagnostic only.
        </Callout>

        <FigureCard
          figureLabel="Figure 2 · Fixed 30-Epoch Training Trajectory (3-Seed Mean)"
          title={`Adding circular CPR leaves ${oracleMetric === "test_pr_auc" ? "PR-AUC below 0.013" : "Dice below 0.045"}`}
          caption="Test-set trajectory at every epoch (1–30) with early stopping disabled, verifying identical same-seed deterministic replay (0.000000 difference)."
          whatAmILookingAt="Toggle between Test Pixel PR-AUC and Test Dice across the fixed 30-epoch training curve for 3-channel vs. circular 4-channel U-Net."
          provenance="reports/real/phase_oracle_diagnostic.json §curves"
        >
          <div className="mb-3 flex gap-1.5">
            {[
              { id: "test_pr_auc" as const, label: "Test Pixel PR-AUC" },
              { id: "test_dice" as const, label: "Test Pixel Dice" },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setOracleMetric(t.id)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium ${
                  oracleMetric === t.id
                    ? "border-accent bg-accent text-white"
                    : "border-line bg-surface text-ink"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <svg viewBox="0 0 600 220" role="img" aria-label="30-epoch Phase Oracle learning curves" className="w-full h-auto">
            {(oracleMetric === "test_pr_auc"
              ? [0.004, 0.008, 0.012, 0.016]
              : [0.01, 0.02, 0.03, 0.04, 0.05]
            ).map((tick) => {
              const maxV = oracleMetric === "test_pr_auc" ? 0.016 : 0.05;
              const minV = oracleMetric === "test_pr_auc" ? 0.004 : 0.01;
              const y = 180 - ((tick - minV) / (maxV - minV)) * 150;
              return (
                <g key={tick}>
                  <line x1="65" y1={y} x2="575" y2={y} stroke="var(--border)" strokeDasharray="2 3" />
                  <text x="58" y={y + 4} textAnchor="end" fontSize="10" fill="var(--text-muted)" className="font-mono">
                    {tick.toFixed(3)}
                  </text>
                </g>
              );
            })}
            {[1, 5, 10, 15, 20, 25, 30].map((ep) => {
              const x = 65 + ((ep - 1) / 29) * 510;
              return (
                <text key={ep} x={x} y="198" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                  {ep}
                </text>
              );
            })}
            <text x="320" y="214" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
              Training Epoch (fixed 30-epoch budget)
            </text>
            <text x="16" y="105" transform="rotate(-90 16 105)" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
              {oracleMetric === "test_pr_auc" ? "Test Pixel PR-AUC" : "Test Pixel Dice"}
            </text>

            {[
              { pts: oracleMeanCurves.threeCh, color: "var(--ice)", label: "3-ch Intensity" },
              { pts: oracleMeanCurves.fourCh, color: "var(--accent)", label: "4-ch Oracle (+CPR)" },
            ].map((ser) => {
              const maxV = oracleMetric === "test_pr_auc" ? 0.016 : 0.05;
              const minV = oracleMetric === "test_pr_auc" ? 0.004 : 0.01;
              const d = ser.pts
                .map((p, idx) => {
                  const x = 65 + ((p.epoch - 1) / 29) * 510;
                  const y = 180 - ((Math.min(maxV, Math.max(minV, p.val)) - minV) / (maxV - minV)) * 150;
                  return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
                })
                .join(" ");
              return <path key={ser.label} d={d} fill="none" stroke={ser.color} strokeWidth="2.2" />;
            })}
          </svg>
        </FigureCard>
      </section>

      {/* SECTION 3: SELECTIVE PREDICTION */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="03 · SELECTIVE PREDICTION & CALIBRATION"
          title="Does ensemble uncertainty enable safe abstention?"
          subtitle="Evaluating risk-coverage AURC on the identical 3-seed IceUNet predictor across four uncertainty rankings."
        />

        <FigureCard
          figureLabel="Figure 3 · Risk-Coverage Curves (Same 3-Seed IceUNet Predictor)"
          title="Ensemble Variance (AURC 0.1259) fails to beat simple |p − 0.5| (0.1084)"
          caption="Lower AURC indicates better abstention ranking. Ensemble variance trails both deterministic distance-from-0.5 confidence and MC entropy."
          whatAmILookingAt="Horizontal axis shows retained patch fraction (10% to 100%). Vertical axis shows residual patch classification error risk among retained samples."
          provenance="reports/real/selective_redone.json"
        >
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-8">
              <svg viewBox="0 0 580 230" role="img" aria-label="Selective prediction AURC curves" className="w-full h-auto">
                {[0.0, 0.05, 0.10, 0.15, 0.20, 0.25].map((tick) => {
                  const y = 185 - (tick / 0.25) * 155;
                  return (
                    <g key={tick}>
                      <line x1="65" y1={y} x2="555" y2={y} stroke="var(--border)" strokeDasharray="2 3" />
                      <text x="58" y={y + 4} textAnchor="end" fontSize="10" fill="var(--text-muted)" className="font-mono">
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                {[0.2, 0.4, 0.6, 0.8, 1.0].map((cov) => {
                  const x = 65 + ((cov - 0.1) / 0.9) * 490;
                  return (
                    <text key={cov} x={x} y="203" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                      {(cov * 100).toFixed(0)}%
                    </text>
                  );
                })}
                <text x="310" y="220" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                  Retained Test Coverage (%)
                </text>
                <text x="16" y="108" transform="rotate(-90 16 108)" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                  Patch Error Risk (lower is better)
                </text>

                {Object.entries(sel.results).map(([name, obj]) => {
                  const pts = [...obj.curve].sort((a, b) => a.coverage - b.coverage);
                  const style = selColors[name] ?? { color: "var(--text)" };
                  const d = pts
                    .map((p, idx) => {
                      const x = 65 + ((p.coverage - 0.1) / 0.9) * 490;
                      const y = 185 - (Math.min(0.25, p.patch_risk) / 0.25) * 155;
                      return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(" ");
                  return (
                    <path
                      key={name}
                      d={d}
                      fill="none"
                      stroke={style.color}
                      strokeWidth="2.2"
                      strokeDasharray={style.dash}
                    />
                  );
                })}
              </svg>
            </div>

            <div className="lg:col-span-4 space-y-2 text-xs">
              {Object.entries(sel.results)
                .sort((a, b) => a[1].aurc - b[1].aurc)
                .map(([name, obj]) => (
                  <div
                    key={name}
                    className="flex items-center justify-between rounded border border-line bg-surface/60 px-3 py-2"
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: selColors[name]?.color ?? "var(--text)" }}
                      />
                      <span className="font-medium text-ink">{name}</span>
                    </div>
                    <span className="font-mono text-ink numeral">
                      AURC <strong>{fmt(obj.aurc, 4)}</strong>
                    </span>
                  </div>
                ))}
            </div>
          </div>
        </FigureCard>
      </section>

      {/* SECTION 4: PRUNING & EFFICIENCY */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="04 · STRUCTURED CHANNEL PRUNING & OPTUNA BUDGET"
          title="Latency vs. accuracy across IceUNet pruning and HPO (single seed 42, 3-epoch fine-tuned)"
          subtitle={`50% structured channel pruning removes ${fmtPct(
            1 - (pruneRows.find((r) => r.config.includes("50%"))?.nonzero_params ?? pruneRows[0].nonzero_params) / pruneRows[0].nonzero_params,
            1
          )} of parameters cleanly, yielding ${fmt(
            seg.pruning_repeat_summary.speedup_min,
            2
          )}×–${fmt(seg.pruning_repeat_summary.speedup_max, 2)}× B=64 batch speedup only (${fmt(
            pruneRows[0].lat_b1_ms / (pruneRows.find((r) => r.config.includes("50%"))?.lat_b1_ms ?? pruneRows[0].lat_b1_ms),
            2
          )}× at B=1); unstructured L1 gives zero CUDA speedup. All pruned rows use seed 42 with 3-epoch fine-tuning (not zero-shot).`}
        />
        <DataTable
          rows={pruneRows}
          columns={pruneCols}
          rowKey={(r) => r.config}
          caption={`All pruned variants evaluated on single seed 42 after 3-epoch fine-tuning (not zero-shot). Note: ${seg.efficiency.optuna.n_trials}-trial Optuna U-Net run (reported separately in efficiency_report.json) achieved ${fmt(seg.efficiency.optuna.test_metrics.pr_auc, 4)} test pixel PR-AUC and is a single run excluded from primary ranking.`}
        />
      </section>

      {/* SECTION 5: GEOREFERENCING */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="05 · GEOREFERENCING VERIFICATION"
          title="External SRI swath offset vs. internal GCP interpolation error"
          subtitle={`Headline physical registration uncertainty is ${fmt(
            gs.swath_offset_median_m,
            1
          )} m median swath offset (${fmt(gs.swath_offset_mean_m, 1)} m mean, ${fmt(
            gs.swath_offset_p90_m,
            1
          )} m p90) across ${fmt(gs.overlap_pct, 1)}% overlap with LRO SRI.`}
        />

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="rounded-md border border-line bg-surface-elevated p-4 space-y-2">
            <h3 className="font-display text-base font-semibold text-ink">
              10-Fold Spatial GCP LOOCV Residual
            </h3>
            <p className="text-muted leading-relaxed">
              Across {g10.n_gcps} metadata ground control points, internal TPS cross-validation yields{" "}
              <strong className="font-mono text-ink numeral">{fmt(g10.ten_fold_median_m, 1)} m</strong> median,{" "}
              <strong className="font-mono text-ink numeral">{fmt(g10.ten_fold_mean_m, 1)} m</strong> mean, and{" "}
              <strong className="font-mono text-warning numeral">{fmt(g10.ten_fold_max_m, 1)} m</strong> max error near strip endpoints.
            </p>
          </div>
          <div className="rounded-md border border-line bg-surface-elevated p-4 space-y-2">
            <h3 className="font-display text-base font-semibold text-ink">
              Sub-Swath NCC Check ({gs.sri_resolution_m} m/px SRI)
            </h3>
            <p className="text-muted leading-relaxed">
              Global cross-correlation finds dy={gs.sri_ncc.ncc_global.dy_px}, dx={gs.sri_ncc.ncc_global.dx_px} (NCC={fmt(gs.sri_ncc.ncc_global.ncc_peak, 3)}),
              while full-swath third-stripe checks reach {fmt(gs.sri_ncc.full_swath_offset_median_m, 1)} m median ({fmt(gs.sri_ncc.full_swath_offset_p90_m, 1)} m p90).
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}

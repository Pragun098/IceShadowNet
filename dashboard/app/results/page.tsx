"use client";

import React, { useMemo, useState } from "react";
import {
  getArchivedMidsemData,
  getDatasetSummaryData,
  getResultsData,
  getSegmentationUncertaintyData,
  fmt,
  fmtPct,
  fmtSigned,
} from "../../lib/data";
import { PageIntro } from "../../components/PageIntro";
import { SectionHeader } from "../../components/SectionHeader";
import { Callout } from "../../components/Callout";
import { FigureCard } from "../../components/FigureCard";
import { StatCard } from "../../components/StatCard";
import { DataTable, ColumnDef } from "../../components/DataTable";
import { Tooltip } from "../../components/Tooltip";

function stats(vals: number[]) {
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const variance =
    vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / vals.length;
  return { mean, std: Math.sqrt(variance) };
}

type SplitView = "cv5" | "full" | "clean";

interface SeedRow {
  model: string;
  seed: string;
  roc_auc: number;
  pr_auc: number;
  f1: number;
  mcc: number;
  balanced_accuracy: number;
  params: string;
  isBaseline?: boolean;
}

interface StripModelRow {
  model: string;
  val_th: number;
  pooled_roc: number;
  s0: number;
  s8: number;
  s15: number;
  spread: number;
}

export default function ResultsPage() {
  const results = getResultsData();
  const dataset = getDatasetSummaryData();
  const seg = getSegmentationUncertaintyData();
  const archived = getArchivedMidsemData();

  const [splitView, setSplitView] = useState<SplitView>("cv5");

  const cvRows = seg.block6_stats.five_fold_cv;
  const bootRows = seg.block6_stats.paired_subblock_bootstrap;
  const fairness = seg.label_efficiency_fairness;
  const lrBase = results.baselines.primary.find((b) =>
    b.model.includes("Logistic Regression")
  )!;
  const dtBase = results.baselines.primary.find((b) =>
    b.model.includes("Decision Tree")
  )!;
  const lrClean = results.baselines.clean.find((b) =>
    b.model.includes("Logistic Regression")
  )!;

  // Compute Chart 1 bars purely from JSON
  const chartBars = useMemo(() => {
    if (splitView === "cv5") {
      const models = [
        "CustomCNN",
        "LogisticRegression",
        "ResNet_scratch",
        "IceUNet_mean_prob",
      ];
      return models.map((m) => {
        const sub = cvRows.filter((r) => r.model === m);
        const s = stats(sub.map((x) => x.roc_auc));
        return {
          name: m === "IceUNet_mean_prob" ? "IceUNet (mean p)" : m,
          roc: s.mean,
          err: s.std,
          pr: stats(sub.map((x) => x.pr_auc)).mean,
        };
      });
    }

    const useClean = splitView === "clean";
    const summary = results.summary_by_config;
    const cnnS = useClean ? summary.CustomCNN.clean : summary.CustomCNN.primary;
    const resS = useClean
      ? summary.ResNet_scratch.clean
      : summary.ResNet_scratch.primary;
    const preS = useClean
      ? summary.ResNet_pretrained.clean
      : summary.ResNet_pretrained.primary;
    const lr = useClean ? lrClean : lrBase;

    return [
      {
        name: "CustomCNN",
        roc: cnnS.roc_auc.mean,
        err: cnnS.roc_auc.std,
        pr: cnnS.pr_auc.mean,
      },
      {
        name: "ResNet_scratch",
        roc: resS.roc_auc.mean,
        err: resS.roc_auc.std,
        pr: resS.pr_auc.mean,
      },
      {
        name: "Logistic Regression",
        roc: lr.roc_auc,
        err: 0,
        pr: lr.pr_auc,
      },
      {
        name: "ResNet_pretrained",
        roc: preS.roc_auc.mean,
        err: preS.roc_auc.std,
        pr: preS.pr_auc.mean,
      },
    ];
  }, [splitView, cvRows, results, lrBase, lrClean]);

  // Seed & baseline rows for sortable DataTable
  const seedAndBaselineRows: SeedRow[] = useMemo(() => {
    const out: SeedRow[] = results.runs.map((r) => ({
      model: r.model,
      seed: String(r.seed),
      roc_auc: r.test_primary.roc_auc,
      pr_auc: r.test_primary.pr_auc,
      f1: r.test_primary.f1,
      mcc: r.test_primary.mcc,
      balanced_accuracy: r.test_primary.balanced_accuracy,
      params: r.params ? r.params.toLocaleString("en-US") : "—",
    }));
    out.push({
      model: "Logistic Regression (balanced)",
      seed: "det.",
      roc_auc: lrBase.roc_auc,
      pr_auc: lrBase.pr_auc,
      f1: lrBase.f1,
      mcc: lrBase.mcc,
      balanced_accuracy: lrBase.balanced_accuracy,
      params: `${dataset.model_params.LogisticRegression_features} feat`,
      isBaseline: true,
    });
    out.push({
      model: "Decision Tree (depth=3)",
      seed: "det.",
      roc_auc: dtBase.roc_auc,
      pr_auc: dtBase.pr_auc,
      f1: dtBase.f1,
      mcc: dtBase.mcc,
      balanced_accuracy: dtBase.balanced_accuracy,
      params: `${dataset.model_params.DecisionTree_features} feat`,
      isBaseline: true,
    });
    return out;
  }, [results.runs, lrBase, dtBase, dataset.model_params]);

  const seedColumns: ColumnDef<SeedRow>[] = [
    {
      key: "model",
      label: "Model",
      render: (r) => (
        <span className={r.isBaseline ? "text-muted font-medium" : "font-semibold text-ink"}>
          {r.model}
        </span>
      ),
    },
    {
      key: "seed",
      label: "Seed",
      render: (r) => <span className="font-mono text-xs text-muted">{r.seed}</span>,
    },
    {
      key: "params",
      label: "Params",
      align: "right",
      render: (r) => <span className="text-xs text-muted">{r.params}</span>,
    },
    {
      key: "roc_auc",
      label: "ROC-AUC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      tooltipTerm: "ROC-AUC",
      numericValue: (r) => r.roc_auc,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-ink"}>
          {fmt(r.roc_auc, 4)}
        </span>
      ),
    },
    {
      key: "pr_auc",
      label: "PR-AUC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      tooltipTerm: "PR-AUC",
      numericValue: (r) => r.pr_auc,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-ink"}>
          {fmt(r.pr_auc, 4)}
        </span>
      ),
    },
    {
      key: "f1",
      label: "F1",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.f1,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-good" : "text-ink"}>
          {fmt(r.f1, 4)}
        </span>
      ),
    },
    {
      key: "mcc",
      label: "MCC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.mcc,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-good" : "text-muted"}>
          {fmt(r.mcc, 4)}
        </span>
      ),
    },
    {
      key: "bal_acc",
      label: "Bal Acc",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.balanced_accuracy,
      render: (r) => <span className="text-muted">{fmt(r.balanced_accuracy, 4)}</span>,
    },
  ];

  // Per-strip held-out comparison table (Strips 0, 8, 15)
  const stripRows: StripModelRow[] = useMemo(() => {
    return (seg.block6_stats.per_strip_frozen || []).map((entry) => {
      const s0 = entry.strips["0"].roc_auc;
      const s8 = entry.strips["8"].roc_auc;
      const s15 = entry.strips["15"].roc_auc;
      return {
        model: entry.model,
        val_th: entry.val_th,
        pooled_roc: entry.pooled_roc,
        s0,
        s8,
        s15,
        spread: Math.max(s0, s8, s15) - Math.min(s0, s8, s15),
      };
    });
  }, [seg.block6_stats.per_strip_frozen]);

  const stripColumns: ColumnDef<StripModelRow>[] = [
    {
      key: "model",
      label: "Frozen Ensemble / Baseline",
      render: (r) => <span className="font-semibold text-ink">{r.model}</span>,
    },
    {
      key: "val_th",
      label: "Val Th",
      align: "right",
      numericValue: (r) => r.val_th,
      render: (r) => <span className="text-muted">{fmt(r.val_th, 2)}</span>,
    },
    {
      key: "pooled",
      label: "Pooled ROC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.pooled_roc,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-ink"}>
          {fmt(r.pooled_roc, 4)}
        </span>
      ),
    },
    {
      key: "s0",
      label: "Strip 0 ROC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.s0,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-ice-500" : "text-ink"}>
          {fmt(r.s0, 4)}
        </span>
      ),
    },
    {
      key: "s8",
      label: "Strip 8 ROC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.s8,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-muted"}>
          {fmt(r.s8, 4)}
        </span>
      ),
    },
    {
      key: "s15",
      label: "Strip 15 ROC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.s15,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-muted"}>
          {fmt(r.s15, 4)}
        </span>
      ),
    },
    {
      key: "spread",
      label: "Max-Min",
      align: "right",
      sortable: true,
      higherIsBetter: false,
      numericValue: (r) => r.spread,
      render: (r) => <span className="text-warning">{fmt(r.spread, 4)}</span>,
    },
  ];

  // Fairness-fixed label efficiency series
  const labelEffSeries = useMemo(() => {
    const models = [
      { id: "CustomCNN", label: "CustomCNN (3-conv)", color: "var(--accent)" },
      { id: "ResNet_SSL", label: "ResNet-18 SimCLR SSL", color: "var(--ice)" },
      { id: "ResNet_scratch", label: "ResNet-18 Scratch", color: "var(--good)" },
      { id: "ResNet_pretrained", label: "ResNet-18 ImageNet", color: "var(--warning)" },
      { id: "LogisticRegression", label: "Logistic Regression", color: "var(--text-muted)" },
    ];
    return models.map((m) => ({
      ...m,
      pts: fairness.summary
        .filter((s) => s.model === m.id)
        .sort((a, b) => a.percent - b.percent),
    }));
  }, [fairness.summary]);

  const cnnVsLr = bootRows.find((b) => b.pair === "CustomCNN - LogisticRegression")!;

  return (
    <div className="space-y-10">
      <PageIntro
        eyebrow="BENCHMARK RESULTS"
        title="Patch Discrimination, Bootstrap Uncertainty, and Label Efficiency"
        whatShows={`Multi-seed classification performance on N=${dataset.counts.test.patches.toLocaleString("en-US")} frozen along-track test patches across Strips ${dataset.config.test_strips.join(", ")}, 5-fold strip CV, paired sub-block bootstrap ΔROC CIs (N=${cnnVsLr.n_subblocks} blocks), and fairness-fixed 10%–100% label curves.`}
        takeaway="CustomCNN and a 3-feature Logistic Regression statistically overlap across 5-fold CV and paired sub-blocks (CI crosses zero); ImageNet transfer consistently lags scratch and SSL features."
        provenance="reports/real/training_summary.json, baseline_results.json, block6_stats.json, label_efficiency_fairness.json"
      />

      <Callout
        variant="finding"
        title={`No statistically significant gain over Logistic Regression (Δ = ${fmtSigned(
          cnnVsLr.delta_roc_auc,
          4
        )} [${fmtSigned(cnnVsLr.delta_roc_ci[0], 4)}, ${fmtSigned(
          cnnVsLr.delta_roc_ci[1],
          4
        )}])`}
        provenance="reports/real/block6_stats.json §paired_subblock_bootstrap"
      >
        On raw [HH, HV, VV] log10 intensities, most discriminative signal resides
        in cross-polarized vs. co-polarized power differences rather than complex
        spatial shapes. Scaling from 3 linear weights to{" "}
        <span className="font-mono numeral">
          {dataset.model_params.ResNet_scratch.toLocaleString("en-US")}
        </span>{" "}
        ResNet-18 weights yields no consistent improvement.
      </Callout>

      {/* CHART 1 & CHART 2 GRID */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7">
          <FigureCard
            figureLabel="Figure 1 · Patch Discrimination Across Splits"
            title="CustomCNN and Logistic Regression overlap across 5-fold CV and held-out splits"
            caption="Vertical error bars show ±1 SD across 5 CV folds or 3 random seeds (42, 123, 2024). Dashed reference line marks random ranking (ROC-AUC = 0.50)."
            whatAmILookingAt="Switch between 5-fold CV (honest multi-strip mean), Full Held-Out Test (all 2,018 patches including the 1–4 px ambiguity band), and Clean Test (ambiguous boundary patches excluded)."
            provenance="reports/real/block6_stats.json & training_summary.json"
          >
            <div className="mb-4 flex flex-wrap gap-1.5">
              {[
                { id: "cv5" as const, label: "5-Fold Strip CV" },
                { id: "full" as const, label: `Full Test (N=${dataset.counts.test.patches.toLocaleString("en-US")})` },
                { id: "clean" as const, label: `Clean Test (N=${dataset.counts.test.clean_total.toLocaleString("en-US")})` },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setSplitView(tab.id)}
                  className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                    splitView === tab.id
                      ? "border-accent bg-accent text-white"
                      : "border-line bg-surface text-ink hover:bg-surface-alt"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* Clean SVG Grouped Bar Chart with axis & unit labels */}
            <svg
              viewBox="0 0 560 260"
              role="img"
              aria-label="ROC-AUC bar comparison across architectures"
              className="w-full h-auto"
            >
              {/* Grid lines */}
              {[0.5, 0.6, 0.7, 0.8, 0.9, 1.0].map((tick) => {
                const y = 210 - ((tick - 0.5) / 0.5) * 180;
                return (
                  <g key={tick}>
                    <line
                      x1="62"
                      y1={y}
                      x2="540"
                      y2={y}
                      stroke="var(--border)"
                      strokeDasharray={tick === 0.5 ? "4 3" : "2 3"}
                    />
                    <text
                      x="54"
                      y={y + 4}
                      textAnchor="end"
                      fontSize="10"
                      fill="var(--text-muted)"
                      className="font-mono"
                    >
                      {tick.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {/* Y-Axis unit label */}
              <text
                x="16"
                y="120"
                transform="rotate(-90 16 120)"
                textAnchor="middle"
                fontSize="10"
                fill="var(--text-muted)"
                className="font-mono"
              >
                ROC-AUC (unitless, 0.5=random)
              </text>

              {chartBars.map((bar, idx) => {
                const bw = 54;
                const gap = 58;
                const x = 90 + idx * (bw + gap);
                const h = Math.max(2, ((bar.roc - 0.5) / 0.5) * 180);
                const y = 210 - h;
                const errTop = 210 - ((Math.min(1.0, bar.roc + bar.err) - 0.5) / 0.5) * 180;
                const errBot = 210 - ((Math.max(0.5, bar.roc - bar.err) - 0.5) / 0.5) * 180;
                const fill =
                  idx === 0
                    ? "var(--accent)"
                    : bar.name.includes("Logistic")
                    ? "var(--ice)"
                    : "var(--border-strong)";

                return (
                  <g key={bar.name}>
                    <rect
                      x={x}
                      y={y}
                      width={bw}
                      height={h}
                      rx="3"
                      fill={fill}
                      opacity="0.92"
                    />
                    {bar.err > 0 && (
                      <g stroke="var(--text)" strokeWidth="1.5">
                        <line x1={x + bw / 2} y1={errTop} x2={x + bw / 2} y2={errBot} />
                        <line x1={x + bw / 2 - 6} y1={errTop} x2={x + bw / 2 + 6} y2={errTop} />
                        <line x1={x + bw / 2 - 6} y1={errBot} x2={x + bw / 2 + 6} y2={errBot} />
                      </g>
                    )}
                    <text
                      x={x + bw / 2}
                      y={errTop - 6}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="600"
                      fill="var(--text)"
                      className="font-mono"
                    >
                      {bar.roc.toFixed(4)}
                    </text>
                    <text
                      x={x + bw / 2}
                      y="228"
                      textAnchor="middle"
                      fontSize="10"
                      fill="var(--text)"
                    >
                      {bar.name}
                    </text>
                    <text
                      x={x + bw / 2}
                      y="243"
                      textAnchor="middle"
                      fontSize="9"
                      fill="var(--text-muted)"
                      className="font-mono"
                    >
                      PR {bar.pr.toFixed(3)}
                    </text>
                  </g>
                );
              })}
            </svg>
          </FigureCard>
        </div>

        <div className="lg:col-span-5">
          <FigureCard
            figureLabel={`Figure 2 · Paired Sub-Block Bootstrap (N=${cnnVsLr.n_subblocks} blocks)`}
            title="Only ResNet_pretrained trails CustomCNN outside 95% confidence bounds"
            caption="Block-bootstrap differences (ΔROC-AUC = Model A − Model B) evaluated on non-overlapping spatial sub-blocks along test strips. Vertical dashed line marks Δ = 0 (statistical tie)."
            whatAmILookingAt="Confidence intervals spanning zero indicate no statistically separable difference; only CustomCNN − ResNet_pretrained excludes zero cleanly."
            provenance="reports/real/block6_stats.json §paired_subblock_bootstrap"
          >
            <svg
              viewBox="0 0 420 230"
              role="img"
              aria-label="Paired bootstrap confidence interval forest plot"
              className="w-full h-auto"
            >
              {/* Scale [-0.04, +0.08] */}
              {[-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08].map((v) => {
                const x = 155 + ((v + 0.04) / 0.12) * 240;
                return (
                  <g key={v}>
                    <line
                      x1={x}
                      y1="20"
                      x2={x}
                      y2="190"
                      stroke={v === 0 ? "var(--accent)" : "var(--border)"}
                      strokeWidth={v === 0 ? "1.5" : "1"}
                      strokeDasharray={v === 0 ? "4 3" : "2 3"}
                    />
                    <text
                      x={x}
                      y="206"
                      textAnchor="middle"
                      fontSize="9"
                      fill="var(--text-muted)"
                      className="font-mono"
                    >
                      {v === 0 ? "0.00" : v.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              <text
                x="275"
                y="222"
                textAnchor="middle"
                fontSize="10"
                fill="var(--text-muted)"
                className="font-mono"
              >
                Paired ΔROC-AUC (95% bootstrap CI)
              </text>

              {bootRows.map((row, idx) => {
                const y = 42 + idx * 45;
                const lo = 155 + ((row.delta_roc_ci[0] + 0.04) / 0.12) * 240;
                const hi = 155 + ((row.delta_roc_ci[1] + 0.04) / 0.12) * 240;
                const mid = 155 + ((row.delta_roc_auc + 0.04) / 0.12) * 240;
                const color = row.roc_separable ? "var(--accent)" : "var(--ice)";

                return (
                  <g key={row.pair}>
                    <text x="6" y={y - 2} fontSize="10" fontWeight="600" fill="var(--text)">
                      {row.pair}
                    </text>
                    <text
                      x="6"
                      y={y + 12}
                      fontSize="9"
                      fill="var(--text-muted)"
                      className="font-mono"
                    >
                      {fmtSigned(row.delta_roc_auc, 4)} [{fmtSigned(row.delta_roc_ci[0], 3)},{" "}
                      {fmtSigned(row.delta_roc_ci[1], 3)}]
                    </text>
                    <line x1={lo} y1={y + 3} x2={hi} y2={y + 3} stroke={color} strokeWidth="2.5" />
                    <line x1={lo} y1={y - 2} x2={lo} y2={y + 8} stroke={color} strokeWidth="2" />
                    <line x1={hi} y1={y - 2} x2={hi} y2={y + 8} stroke={color} strokeWidth="2" />
                    <circle cx={mid} cy={y + 3} r="4.5" fill={color} />
                  </g>
                );
              })}
            </svg>
          </FigureCard>
        </div>
      </section>

      {/* CHART 3: LABEL EFFICIENCY */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="DATA SCARCITY"
          title="Fairness-fixed label efficiency (10% to 100% training labels)"
          subtitle={`Identical ${fairness.recipe.max_epochs}-epoch recipe (lr=${fairness.recipe.lr}, batch=${fairness.recipe.batch_size}, loss=${fairness.recipe.loss}) across all models and 3 random seeds.`}
        />

        <FigureCard
          figureLabel="Figure 3 · Test ROC-AUC vs. Labeled Training Fraction"
          title="SimCLR self-supervision captures most low-label value while ImageNet lags"
          caption={`Mean test ROC-AUC across 3 random seeds evaluated at 10% (${fairness.summary[0].n_samples} patches), 25%, 50%, and 100% of training labels.`}
          whatAmILookingAt="Each polyline shows one architecture trained from scratch, pretrained on unlabeled lunar SAR (SimCLR SSL), or initialized from ImageNet. Notice CustomCNN leads across fractions under balanced weighted BCE."
          provenance="reports/real/label_efficiency_fairness.json"
        >
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-8">
              <svg
                viewBox="0 0 600 260"
                role="img"
                aria-label="Label efficiency ROC-AUC curves from 10% to 100%"
                className="w-full h-auto"
              >
                {[0.70, 0.75, 0.80, 0.85].map((tick) => {
                  const y = 210 - ((tick - 0.68) / 0.19) * 180;
                  return (
                    <g key={tick}>
                      <line x1="65" y1={y} x2="565" y2={y} stroke="var(--border)" strokeDasharray="2 3" />
                      <text x="58" y={y + 4} textAnchor="end" fontSize="10" fill="var(--text-muted)" className="font-mono">
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                {[10, 25, 50, 100].map((pct) => {
                  const x = 90 + ((pct - 10) / 90) * 450;
                  return (
                    <g key={pct}>
                      <line x1={x} y1="25" x2={x} y2="210" stroke="var(--border)" strokeDasharray="2 3" />
                      <text x={x} y="228" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                        {pct}%
                      </text>
                    </g>
                  );
                })}

                <text x="320" y="248" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                  Fraction of training labels (%)
                </text>
                <text
                  x="16"
                  y="120"
                  transform="rotate(-90 16 120)"
                  textAnchor="middle"
                  fontSize="10"
                  fill="var(--text-muted)"
                  className="font-mono"
                >
                  Held-out Test ROC-AUC
                </text>

                {labelEffSeries.map((series) => {
                  const coords = series.pts.map((pt) => {
                    const x = 90 + ((pt.percent - 10) / 90) * 450;
                    const y = 210 - ((pt.roc_auc_mean - 0.68) / 0.19) * 180;
                    return { x, y, pt };
                  });
                  const pathD = coords
                    .map((c, idx) => `${idx === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`)
                    .join(" ");
                  return (
                    <g key={series.id}>
                      <path
                        d={pathD}
                        fill="none"
                        stroke={series.color}
                        strokeWidth="2.4"
                        strokeDasharray={series.id === "LogisticRegression" ? "5 4" : undefined}
                      />
                      {coords.map((c) => (
                        <circle
                          key={c.pt.percent}
                          cx={c.x}
                          cy={c.y}
                          r="4"
                          fill={series.color}
                          stroke="var(--bg)"
                          strokeWidth="1.5"
                        />
                      ))}
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="lg:col-span-4 space-y-2.5 text-xs">
              {labelEffSeries.map((s) => {
                const p10 = s.pts.find((x) => x.percent === 10);
                const p100 = s.pts.find((x) => x.percent === 100);
                return (
                  <div
                    key={s.id}
                    className="flex items-center justify-between gap-2 rounded border border-line bg-surface/60 px-3 py-2"
                  >
                    <div className="flex items-center gap-2">
                      <span
                        aria-hidden="true"
                        className="h-2.5 w-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: s.color }}
                      />
                      <span className="font-medium text-ink">{s.label}</span>
                    </div>
                    <span className="font-mono text-muted numeral">
                      {p10 ? fmt(p10.roc_auc_mean, 3) : "—"} &rarr;{" "}
                      <strong className="text-ink">
                        {p100 ? fmt(p100.roc_auc_mean, 3) : "—"}
                      </strong>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </FigureCard>
      </section>

      {/* SORTABLE TABLES */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="ALL FROZEN RUNS"
          title="Per-seed test metrics on N=2,018 held-out patches"
          subtitle="Click any column header to sort; highest values per metric column are highlighted automatically."
        />
        <DataTable
          rows={seedAndBaselineRows}
          columns={seedColumns}
          rowKey={(r) => `${r.model}_${r.seed}`}
          initialSortKey="roc_auc"
          caption={`Primary test benchmark on held-out strips ${dataset.config.test_strips.join(", ")} (prevalence ${fmtPct(
            dataset.counts.test.prevalence,
            1
          )}).`}
        />
      </section>

      <section className="space-y-4">
        <SectionHeader
          eyebrow="DOMAIN HETEROGENEITY"
          title="Held-out per-strip generalization breakdown"
          subtitle={`Test Strips ${dataset.config.test_strips.join(", ")} vary substantially in backscatter morphology and target prevalence.`}
        />
        <DataTable
          rows={stripRows}
          columns={stripColumns}
          rowKey={(r) => r.model}
          initialSortKey="pooled"
          caption="Evaluation at validation-selected probability thresholds (zero test threshold peeking)."
        />
      </section>

      {/* OPTUNA CUSTOMCNN COMPANION ROW (EXCLUDED FROM MAIN RANKING) */}
      {(() => {
        const ct = seg.customcnn_tuned;
        const cmp = ct.comparison_vs_baseline;
        const pr = ct.pruning_50pct;
        return (
          <section className="space-y-4">
            <SectionHeader
              eyebrow="EXPLORATORY HPO COMPANION (OUTSIDE MAIN RANKING)"
              title="Timeboxed Optuna CustomCNN tuning (20 validation-only trials)"
              subtitle={cmp.conclusion}
            />

            <Callout
              variant={cmp.beats_baseline_mean ? "finding" : "negative-result"}
              title={`CustomCNN Optuna 3-seed mean: ${fmt(cmp.tuned_roc_auc_mean, 4)} ± ${fmt(cmp.tuned_roc_auc_std, 4)} vs. default ${fmt(cmp.baseline_roc_auc_mean, 4)} ± ${fmt(cmp.baseline_roc_auc_std, 4)}`}
              provenance="reports/real/customcnn_tuned.json"
            >
              Winning validation trial (#{ct.best_params.best_trial_number}, Val ROC-AUC{" "}
              <span className="font-mono numeral">{fmt(ct.best_params.best_val_roc_auc, 4)}</span>):{" "}
              <span className="font-mono">
                widths=[{ct.best_params.widths.join(",")}], {ct.best_params.loss}, bs={ct.best_params.batch_size}, lr={ct.best_params.lr.toExponential(2)}, dropout={fmt(ct.best_params.dropout, 2)}
              </span>
              . Kept outside main ranking because 3-seed test ROC-AUC ({fmtSigned(cmp.delta_roc_auc, 4)}) confirms default recipe near-optimal on raw SAR intensities; the Val ({fmt(ct.best_params.best_val_roc_auc, 4)}) vs Test (~{fmt(cmp.tuned_roc_auc_mean, 2)}) gap reflects strip-to-strip difference ([2, 6, 17] vs [0, 8, 15]).
            </Callout>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <StatCard
                label="Tuned 3-Seed Test ROC-AUC"
                value={`${fmt(ct.summary.primary.roc_auc.mean, 4)} ± ${fmt(ct.summary.primary.roc_auc.std, 4)}`}
                unitOrNote={`Did not beat default (${fmt(cmp.baseline_roc_auc_mean, 4)} ± ${fmt(cmp.baseline_roc_auc_std, 4)}). PR-AUC ${fmt(ct.summary.primary.pr_auc.mean, 4)} · Clean ${fmt(ct.summary.clean.roc_auc.mean, 4)}.`}
                provenance="customcnn_tuned.json"
                tone="negative"
              />
              <StatCard
                label="Parameter Footprint (Seed 42, 3-Ep Fine-Tune)"
                value={`${pr.base_params.toLocaleString("en-US")} → ${pr.pruned_params.toLocaleString("en-US")}`}
                unitOrNote={`50% structured channel pruning + 3-epoch fine-tuning (not zero-shot) on single seed 42 removes ${fmt(pr.param_reduction_pct, 1)}% of tuned parameters.`}
                provenance="customcnn_tuned.json §pruning_50pct"
              />
              <StatCard
                label="Pruned Speedup (B=64 Only · Seed 42)"
                value={`${fmt(pr.speedup_b64, 2)}× (B=64 only)`}
                unitOrNote={`B=64 CUDA ${fmt(pr.base_lat_b64_ms, 2)} → ${fmt(pr.pruned_lat_b64_ms, 2)} ms (Test ROC ${fmt(pr.pruned_test_roc_auc, 4)}), whereas B=1 got slower (${fmt(pr.base_lat_b1_ms, 2)} → ${fmt(pr.pruned_lat_b1_ms, 2)} ms); 3-epoch fine-tuned, single seed 42.`}
                provenance="customcnn_tuned.json §pruning_50pct"
                tone="good"
              />
            </div>
          </section>
        );
      })()}

      {/* COLLAPSIBLE ARCHIVED MID-SEM LINK */}
      <footer className="border-t border-line pt-6">
        <details className="rounded-md border border-line bg-surface/50 px-4 py-3 text-xs text-muted">
          <summary className="cursor-pointer font-medium text-ink hover:text-accent">
            Archived mid-sem run ({archived.runs.length} legacy ResNet transfer variants on deprecated 3-strip split) &rarr;
          </summary>
          <p className="mt-2 leading-relaxed">
            {archived.note} Excluded from all active rankings and headline charts above.
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left font-mono text-[11px]">
              <thead>
                <tr className="border-b border-line text-muted">
                  <th className="py-1 pr-3">Variant</th>
                  <th className="py-1 pr-3">Seed</th>
                  <th className="py-1 pr-3 text-right">Legacy ROC-AUC</th>
                  <th className="py-1 pr-3 text-right">Legacy F1</th>
                  <th className="py-1 text-left">Legacy Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {archived.runs.map((ar) => (
                  <tr key={`${ar.model}_${ar.seed}`}>
                    <td className="py-1 pr-3">{ar.model}</td>
                    <td className="py-1 pr-3">{ar.seed}</td>
                    <td className="py-1 pr-3 text-right numeral">{fmt(ar.roc_auc, 4)}</td>
                    <td className="py-1 pr-3 text-right numeral">{fmt(ar.f1, 4)}</td>
                    <td className="py-1 text-left">{ar.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </footer>
    </div>
  );
}

"use client";

import React from "react";
import {
  getSegmentationUncertaintyData,
  getTrainingCurvesData,
  fmt,
} from "../../lib/data";
import { PageIntro } from "../../components/PageIntro";
import { SectionHeader } from "../../components/SectionHeader";
import { DataTable, ColumnDef } from "../../components/DataTable";
import { FigureCard } from "../../components/FigureCard";
import { StatCard } from "../../components/StatCard";

interface ConvergedRunRow {
  model: string;
  seed: number;
  best_epoch: number;
  val_auc: number;
  val_f1: number;
  tuned_th: number;
  train_time_s: number;
  test_roc_auc: number;
  test_pr_auc: number;
}

export default function TrainingPage() {
  const tc = getTrainingCurvesData();
  const seg = getSegmentationUncertaintyData();

  const runs: ConvergedRunRow[] = tc.runs;
  const optuna = seg.efficiency.optuna;

  const runCols: ColumnDef<ConvergedRunRow>[] = [
    { key: "model", label: "Model", render: (r) => <span className="font-semibold text-ink">{r.model}</span> },
    { key: "seed", label: "Seed", align: "right", render: (r) => <span className="text-muted">{r.seed}</span> },
    { key: "best_ep", label: "Best Ep", align: "right", sortable: true, numericValue: (r) => r.best_epoch, render: (r) => <span>{r.best_epoch}</span> },
    { key: "val_auc", label: "Val ROC-AUC", align: "right", sortable: true, higherIsBetter: true, numericValue: (r) => r.val_auc, render: (r, b) => <span className={b ? "font-bold text-accent" : "text-ink"}>{fmt(r.val_auc, 4)}</span> },
    { key: "tuned_th", label: "Val Th", align: "right", numericValue: (r) => r.tuned_th, render: (r) => <span className="text-muted">{fmt(r.tuned_th, 2)}</span> },
    { key: "test_roc", label: "Test ROC-AUC", align: "right", sortable: true, higherIsBetter: true, numericValue: (r) => r.test_roc_auc, render: (r, b) => <span className={b ? "font-bold text-accent" : "text-ink"}>{fmt(r.test_roc_auc, 4)}</span> },
    { key: "test_pr", label: "Test PR-AUC", align: "right", sortable: true, higherIsBetter: true, numericValue: (r) => r.test_pr_auc, render: (r, b) => <span className={b ? "font-bold text-ice-500" : "text-ink"}>{fmt(r.test_pr_auc, 4)}</span> },
    { key: "time", label: "GPU Time", align: "right", sortable: true, higherIsBetter: false, numericValue: (r) => r.train_time_s, render: (r) => <span className="text-muted">{fmt(r.train_time_s, 1)} s</span> },
  ];

  // Plot training loss convergence from frozen phase oracle 30-ep curves
  const threeChCurves = tc.oracle_curves.filter((c) => c.variant === "intensity_3ch");
  const fourChCurves = tc.oracle_curves.filter((c) => c.variant === "phase_oracle_4ch");

  return (
    <div className="space-y-12">
      <PageIntro
        eyebrow="TRAINING DYNAMICS & CONVERGENCE"
        title="Converged Checkpoints, Fixed 30-Epoch Trajectories, and HPO Summary"
        whatShows="Exact validation early-stopping epochs, validation thresholds, and GPU runtime for all 9 frozen patch CNN runs alongside full 30-epoch deterministic U-Net loss trajectories and U-Net Optuna HPO summary."
        takeaway="Validation ROC-AUC peaks cleanly within 6–17 epochs on frozen CustomCNN/ResNet models, while threshold tuning exhibits high variance due to strip-level prevalence differences."
        provenance="dashboard/public/data/training_curves.json & reports/real/efficiency_report.json"
      />

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <StatCard
          label="Frozen Patch Runs"
          value={String(runs.length)}
          unitOrNote="3 architectures × 3 random seeds (42, 123, 2024)"
          provenance="training_summary.json"
        />
        <StatCard
          label="U-Net Optuna Search"
          value={`${optuna.n_trials} trials`}
          unitOrNote={`Best Val Pixel PR-AUC = ${fmt(optuna.best_val_px_pr_auc, 4)} (base_ch=${optuna.best_params.base_ch}, lr=${optuna.best_params.lr.toExponential(2)})`}
          provenance="efficiency_report.json §optuna"
          tone="accent"
        />
        <StatCard
          label="Optuna Best Test Check"
          value={fmt(optuna.test_patch_mean_roc_auc, 4)}
          unitOrNote={`Single-seed Optuna patch mean ROC-AUC; Pixel PR-AUC ${fmt(optuna.test_metrics.pr_auc, 4)} (excluded from ranking).`}
          provenance="efficiency_report.json"
          tone="ice"
        />
      </div>

      <section className="space-y-4">
        <SectionHeader
          eyebrow="01 · CONVERGED PATCH MODEL CHECKPOINTS"
          title="Validation selection vs. held-out test metrics across all 9 frozen runs"
          subtitle="Validation thresholds (Tuned Th) are fixed exclusively on held-out Val Strips [2, 6, 17] prior to evaluating Test Strips [0, 8, 15]."
        />
        <DataTable
          rows={runs}
          columns={runCols}
          rowKey={(r) => `${r.model}_${r.seed}`}
          initialSortKey="test_roc"
          caption={tc.metadata.logging_granularity}
        />
      </section>

      <section className="space-y-4">
        <SectionHeader
          eyebrow="02 · DETERMINISTIC 30-EPOCH LOSS CURVES"
          title="Per-epoch optimization stability on 3-ch vs. 4-ch IceUNet"
          subtitle="Three individual seed trajectories (42, 123, 2024) recorded at every epoch with cuDNN deterministic mode."
        />

        <FigureCard
          figureLabel="Training Loss Curves · 3-ch Intensity vs. 4-ch Phase Oracle"
          title="Optimization converges monotonically without divergence across all seeds"
          caption="Solid ice lines show 3-channel intensity IceUNet seeds; terracotta lines show 4-channel circular phase diagnostic seeds."
          provenance="phase_oracle_diagnostic.json §curves"
        >
          <svg viewBox="0 0 600 220" role="img" aria-label="30-epoch training loss trajectories" className="w-full h-auto">
            {[0.2, 0.3, 0.4, 0.5, 0.6, 0.7].map((tick) => {
              const y = 180 - ((tick - 0.15) / 0.55) * 150;
              return (
                <g key={tick}>
                  <line x1="65" y1={y} x2="575" y2={y} stroke="var(--border)" strokeDasharray="2 3" />
                  <text x="58" y={y + 4} textAnchor="end" fontSize="10" fill="var(--text-muted)" className="font-mono">
                    {tick.toFixed(1)}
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
              Epoch (1–30)
            </text>
            <text x="16" y="105" transform="rotate(-90 16 105)" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
              Weighted BCE + SoftDice Loss
            </text>

            {[
              ...threeChCurves.map((c) => ({ c, color: "var(--ice)" })),
              ...fourChCurves.map((c) => ({ c, color: "var(--accent)" })),
            ].map(({ c, color }) => {
              const d = c.epochs
                .map((ep, idx) => {
                  const x = 65 + ((ep - 1) / 29) * 510;
                  const y = 180 - ((Math.min(0.7, Math.max(0.15, c.train_loss[idx])) - 0.15) / 0.55) * 150;
                  return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
                })
                .join(" ");
              return (
                <path
                  key={`${c.variant}_${c.seed}`}
                  d={d}
                  fill="none"
                  stroke={color}
                  strokeWidth="1.6"
                  opacity="0.85"
                />
              );
            })}
          </svg>
        </FigureCard>
      </section>

      {/* SECTION 3: CUSTOMCNN OPTUNA 20-TRIAL TRAJECTORY */}
      {(() => {
        const ct = seg.customcnn_tuned;
        const trials = ct.trials || [];
        return (
          <section className="space-y-4">
            <SectionHeader
              eyebrow="03 · CUSTOMCNN OPTUNA SEARCH (VALIDATION-ONLY)"
              title={`20-trial hyperparameter trajectory (Best Val ROC-AUC = ${fmt(ct.best_params.best_val_roc_auc, 4)})`}
              subtitle={`TPE search over lr, dropout, base_width, weight_decay, batch_size, and loss strictly without test access (${ct.summary.primary.roc_auc.mean.toFixed(4)} ± ${ct.summary.primary.roc_auc.std.toFixed(4)} 3-seed test mean vs ${ct.comparison_vs_baseline.baseline_roc_auc_mean.toFixed(4)} default).`}
            />

            <FigureCard
              figureLabel={`Optuna CustomCNN Study (${trials.length} Trials)`}
              title={`Trial #${ct.best_params.best_trial_number} (base_width=${ct.best_params.base_width}, ${ct.best_params.loss}) peaks on Val ROC-AUC`}
              caption="Terracotta circles indicate Focal loss trials; cyan squares indicate class-weighted BCE trials. Vertical axis scales tightly across [0.74, 0.80] Val ROC-AUC."
              provenance="reports/real/customcnn_tuned.json"
            >
              <svg viewBox="0 0 600 220" role="img" aria-label="CustomCNN 20-trial Optuna Validation ROC-AUC trajectory" className="w-full h-auto">
                {[0.75, 0.76, 0.77, 0.78, 0.79, 0.80].map((tick) => {
                  const y = 180 - ((tick - 0.74) / 0.06) * 150;
                  return (
                    <g key={tick}>
                      <line x1="65" y1={y} x2="575" y2={y} stroke="var(--border)" strokeDasharray="2 3" />
                      <text x="58" y={y + 4} textAnchor="end" fontSize="10" fill="var(--text-muted)" className="font-mono">
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                {[0, 4, 8, 12, 16, 19].map((tr) => {
                  const x = 75 + (tr / Math.max(1, trials.length - 1)) * 490;
                  return (
                    <text key={tr} x={x} y="198" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                      T{tr}
                    </text>
                  );
                })}
                <text x="320" y="214" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                  Optuna Trial Index (0–{trials.length - 1})
                </text>
                <text x="16" y="105" transform="rotate(-90 16 105)" textAnchor="middle" fontSize="10" fill="var(--text-muted)" className="font-mono">
                  Validation ROC-AUC (seed 42)
                </text>

                {trials.map((tr) => {
                  const x = 75 + (tr.trial / Math.max(1, trials.length - 1)) * 490;
                  const y = 180 - ((Math.min(0.80, Math.max(0.74, tr.val_roc_auc)) - 0.74) / 0.06) * 150;
                  const isBest = tr.trial === ct.best_params.best_trial_number;
                  const isFocal = tr.params.loss === "focal";
                  return (
                    <g key={tr.trial}>
                      <circle
                        cx={x}
                        cy={y}
                        r={isBest ? "6" : "4.2"}
                        fill={isFocal ? "var(--accent)" : "var(--ice)"}
                        stroke={isBest ? "var(--text)" : "var(--bg)"}
                        strokeWidth={isBest ? "2" : "1.2"}
                      />
                      {isBest && (
                        <text x={x} y={y - 10} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--accent)" className="font-mono">
                          T{tr.trial} ({tr.val_roc_auc.toFixed(4)})
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            </FigureCard>
          </section>
        );
      })()}
    </div>
  );
}

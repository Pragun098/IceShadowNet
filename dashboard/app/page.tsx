import React from "react";
import { ArrowRight } from "lucide-react";
import {
  getDatasetSummaryData,
  getPipelineStagesData,
  getResultsData,
  getSegmentationUncertaintyData,
  fmt,
  fmtPct,
  fmtSigned,
} from "../lib/data";
import { withBasePath } from "../lib/basePath";
import { StatCard } from "../components/StatCard";
import { Callout } from "../components/Callout";
import { SectionHeader } from "../components/SectionHeader";
import { Tooltip } from "../components/Tooltip";
import {
  PipelineInteractive,
  PipelineStepData,
  StoryProgressNav,
} from "../components/LandingInteractive";

function meanAndStd(vals: number[]) {
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const variance =
    vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / vals.length;
  return { mean, std: Math.sqrt(variance) };
}

export default function LandingPage() {
  const dataset = getDatasetSummaryData();
  const results = getResultsData();
  const seg = getSegmentationUncertaintyData();
  const pipeline = getPipelineStagesData();

  // Headline Card 1: 5-fold CV CustomCNN vs LogisticRegression + paired bootstrap delta
  const cvRows = seg.block6_stats.five_fold_cv;
  const cnnCv = meanAndStd(
    cvRows.filter((r) => r.model === "CustomCNN").map((r) => r.roc_auc)
  );
  const lrCv = meanAndStd(
    cvRows
      .filter((r) => r.model === "LogisticRegression")
      .map((r) => r.roc_auc)
  );
  const bootCnnVsLr = seg.block6_stats.paired_subblock_bootstrap.find(
    (b) => b.pair === "CustomCNN - LogisticRegression"
  )!;

  // Headline Card 2: De-duplicated Pixel PR-AUC & context baseline
  const pmd = seg.pixel_metrics_deduped;
  const ensPix = pmd.unet_3seed_ensemble;
  const histCtx = pmd.baselines_and_context.find(
    (b) => b.model.includes("HistGBDT") && b.model.includes("7x7+15x15")
  )!;

  // Headline Card 3: Ambiguity band impact (Circularity ablation + clean vs full CustomCNN)
  const cnnSummary = results.summary_by_config.CustomCNN;
  const agr = seg.circularity_ablation.agreement_stats;
  const testCounts = dataset.counts.test;
  const resSummary = results.summary_by_config.ResNet_scratch;

  // Other callout figures derived directly from JSON
  const selRows = seg.selective_redone.results;
  const aurcRand = selRows["Random"].aurc;
  const aurcConf = selRows["|p - 0.5|"].aurc;
  const aurcMcEnt = selRows["MC Entropy"].aurc;
  const aurcEns = selRows["Ensemble Variance"].aurc;

  const ora = seg.phase_oracle;
  const poDelta = ora.variance_analysis.paired_delta_4ch_minus_3ch.mean_pr_auc;
  const poRunSd =
    ora.variance_analysis.historical_nondeterministic_early_stop_spread
      .task662_run1_vs_run2_4ch_seed42_pr_diff;

  const g10 = seg.georef_10fold;
  const gs = seg.georef_summary;
  const ciCnnLr = `[${fmtSigned(bootCnnVsLr.delta_roc_ci[0], 4)}, ${fmtSigned(
    bootCnnVsLr.delta_roc_ci[1],
    4
  )}]`;
  const testStripsList = seg.block6_stats.per_strip_frozen.find(
    (r) => r.model === "CustomCNN"
  )!.strips;

  const pipelineStepData: PipelineStepData = {
    datasetLabel: results.metadata.dataset,
    nActiveRows: `${dataset.config.active_rows[0].toLocaleString("en-US")}–${dataset.config.active_rows[1].toLocaleString("en-US")}`,
    nStrips: dataset.config.n_strips,
    bufferPx: dataset.config.buffer_pixels,
    multilookWindow: dataset.config.multilook_window,
    cprThreshold: dataset.config.cpr_threshold,
    dopThreshold: dataset.config.dop_threshold,
    minPosPx: dataset.config.min_positive_pixels,
    stageRawImage: pipeline.stages[0].image_webp,
    stageCprImage: pipeline.stages[4].image_webp,
    stageMaskImage: pipeline.stages[6].image_webp,
    modelSpecs: [
      {
        name: "Logistic Regression",
        paramsLabel: `${dataset.model_params.LogisticRegression_features} features`,
        role: "Balanced linear classifier on patch mean [HH, HV, VV] log10 intensities.",
        primaryMetric: `5-fold CV ROC-AUC ${fmt(lrCv.mean, 4)} ± ${fmt(
          lrCv.std,
          4
        )}`,
      },
      {
        name: "CustomCNN (3-conv)",
        paramsLabel: `${dataset.model_params.CustomCNN.toLocaleString("en-US")} params`,
        role: "Compact 3-block spatial CNN with adaptive pooling & dropout.",
        primaryMetric: `5-fold CV ROC-AUC ${fmt(cnnCv.mean, 4)} ± ${fmt(
          cnnCv.std,
          4
        )}`,
      },
      {
        name: "IceUNet (3-seed)",
        paramsLabel: `${dataset.model_params.IceUNet.toLocaleString("en-US")} params`,
        role: "Pixel-level segmentation U-Net with MC Dropout (ensemble mean prob).",
        primaryMetric: `Deduped Pixel PR-AUC ${fmt(ensPix.pr_auc, 4)} (${fmt(
          ensPix.lift,
          1
        )}× prevalence)`,
      },
      {
        name: "ResNet-18 (scratch)",
        paramsLabel: `${dataset.model_params.ResNet_scratch.toLocaleString("en-US")} params`,
        role: "Full-capacity ResNet-18 trained from scratch on SAR inputs.",
        primaryMetric: `Held-out ROC-AUC ${fmt(
          resSummary.primary.roc_auc.mean,
          4
        )} ± ${fmt(resSummary.primary.roc_auc.std, 4)}`,
      },
    ],
    iceMap: {
      stripId: pipeline.ice_map.strip_id,
      stripRole: pipeline.ice_map.strip_role ?? "Best-case strip",
      stripRocAuc:
        seg.block6_stats.per_strip_frozen.find(
          (r) => r.model === "IceUNet_mean_prob"
        )!.strips["0"].roc_auc,
      stripPrAuc:
        seg.block6_stats.per_strip_frozen.find(
          (r) => r.model === "IceUNet_mean_prob"
        )!.strips["0"].pr_auc,
      stripPrev:
        seg.block6_stats.per_strip_frozen.find(
          (r) => r.model === "IceUNet_mean_prob"
        )!.strips["0"].prev,
      rowAbsStart: pipeline.ice_map.row_abs_start,
      rowAbsEnd: pipeline.ice_map.row_abs_end,
      widthM: pipeline.ice_map.width_m,
      heightM: pipeline.ice_map.height_m,
      mPerPx: pipeline.ice_map.m_per_px,
      scalebar250mPct:
        (pipeline.ice_map.scalebar_250m_px /
          pipeline.ice_map.display_size_px) *
        100,
      valTh: pipeline.ice_map.val_th,
      gtPosPx: pipeline.ice_map.gt_pos_pixels_in_window,
      ensProbMax: pipeline.ice_map.ens_prob_max,
      ensProbMean: pipeline.ice_map.ens_prob_mean,
      radarImage: pipeline.ice_map.radar_image,
      gtImage: pipeline.ice_map.gt_image,
      probImage: pipeline.ice_map.prob_image,
      anisotropyRatio: pipeline.ice_map.anisotropy_ratio,
      ensPrAuc: ensPix.pr_auc,
    },
    iceMaps: (["0", "8", "15"] as const).reduce(
      (acc, sid) => {
        const entry = pipeline.ice_maps[sid];
        const unetStrip = seg.block6_stats.per_strip_frozen.find(
          (r) => r.model === "IceUNet_mean_prob"
        )!.strips[sid];
        acc[sid] = {
          stripId: entry.strip_id,
          stripRole: entry.strip_role,
          stripRocAuc: unetStrip.roc_auc,
          stripPrAuc: unetStrip.pr_auc,
          stripPrev: unetStrip.prev,
          rowAbsStart: entry.row_abs_start,
          rowAbsEnd: entry.row_abs_end,
          widthM: entry.width_m,
          heightM: entry.height_m,
          mPerPx: entry.m_per_px,
          scalebar250mPct:
            (entry.scalebar_250m_px / entry.display_size_px) * 100,
          valTh: entry.val_th,
          gtPosPx: entry.gt_pos_pixels_in_window,
          ensProbMax: entry.ens_prob_max,
          ensProbMean: entry.ens_prob_mean,
          radarImage: entry.radar_image,
          gtImage: entry.gt_image,
          probImage: entry.prob_image,
          anisotropyRatio: entry.anisotropy_ratio,
          ensPrAuc: ensPix.pr_auc,
        };
        return acc;
      },
      {} as PipelineStepData["iceMaps"]
    ),
  };

  const exploreCards = [
    {
      href: "/results/",
      title: "Benchmark Results",
      summary:
        "Patch-level 5-fold CV, paired bootstrap ΔROC CIs, label-efficiency curves, and baseline comparisons.",
      stat: `${results.metadata.n_runs} frozen CNN runs`,
    },
    {
      href: "/segmentation/",
      title: "Segmentation & Uncertainty",
      summary:
        "De-duplicated pixel PR-AUC, context-window baselines, calibration reliability, pruning, and georef audits.",
      stat: `${(pmd.unique_test_pixels / 1e6).toFixed(2)}M unique px`,
    },
    {
      href: "/pipeline/",
      title: "DFSAR Signal Pipeline",
      summary:
        "All 8 preprocessing stages from raw complex SLC data to multilooked CPR/DOP masks and Grad-CAM attribution.",
      stat: `${pipeline.stages.length} visual stages`,
    },
    {
      href: "/patches/",
      title: "Test Patch Atlas",
      summary:
        "Search, sort, and inspect all held-out test patches across HH, HV, VV channels via compressed native sprites.",
      stat: `${testCounts.patches.toLocaleString("en-US")} test patches`,
    },
    {
      href: "/failure-cases/",
      title: "Failure & Ambiguity Audit",
      summary:
        "Why sub-threshold candidate ice pixels (1–4 px) drive false positives and how attribution maps shift.",
      stat: `${agr.fp_transition_count}/${agr.fp_count} FPs in band`,
    },
    {
      href: "/methods/",
      title: "Methods & Split Firewall",
      summary:
        "Interactive 20-strip spatial partition table, 256 px guard buffers, and anti-circularity design.",
      stat: `${dataset.config.n_strips} along-track strips`,
    },
  ];

  return (
    <div>
      {/* HERO */}
      <section className="pb-8 border-b border-line">
        <div className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 font-mono text-[11px] font-medium text-ink">
          Chandrayaan-2 DFSAR L-band · Empirical Benchmark
        </div>

        <h1 className="mt-3 font-display text-3xl sm:text-5xl font-bold tracking-tight text-ink">
          IceShadowNet
        </h1>

        <p className="mt-3 max-w-3xl text-base sm:text-lg leading-relaxed text-muted">
          Can deep convolutional networks locate candidate lunar subsurface ice
          signatures from raw SAR intensities alone—without circular polarimetric
          shortcuts?
        </p>

        {/* Visible required scope disclosure */}
        <p className="mt-3 inline-flex flex-wrap items-center gap-x-2 gap-y-1 rounded border border-line bg-surface px-3 py-1.5 font-mono text-xs text-ink">
          <span>
            Proxy labels (CPR &gt; {dataset.config.cpr_threshold.toFixed(1)}{" "}
            &amp; DOP &lt; {dataset.config.dop_threshold.toFixed(2)})
          </span>
          <span aria-hidden="true" className="text-muted">
            &middot;
          </span>
          <span>1 radar strip ({dataset.total.patches.toLocaleString("en-US")} patches)</span>
          <span aria-hidden="true" className="text-muted">
            &middot;
          </span>
          <span>
            {dataset.config.test_strips.length} held-out test strips (
            {dataset.config.test_strips.join(", ")})
          </span>
          <span aria-hidden="true" className="text-muted">
            &middot;
          </span>
          <strong className="text-accent">
            Single strip, along-track held-out generalization
          </strong>
        </p>

        {/* 3 Headline StatCards directly from JSON */}
        <div className="mt-6 grid grid-cols-1 md:grid-cols-3 gap-4">
          <StatCard
            label="5-Fold Patch CV (ROC-AUC)"
            tooltipTerm="ROC-AUC"
            value={`${fmt(cnnCv.mean, 4)} ± ${fmt(cnnCv.std, 4)}`}
            unitOrNote={`CustomCNN vs Logistic Regression (${fmt(
              lrCv.mean,
              4
            )} ± ${fmt(lrCv.std, 4)}). Paired Δ = ${fmtSigned(
              bootCnnVsLr.delta_roc_auc,
              4
            )} ${ciCnnLr} (CI crosses zero).`}
            provenance="reports/real/block6_stats.json"
            tone="accent"
          />

          <StatCard
            label="De-Duplicated Pixel PR-AUC"
            tooltipTerm="PR-AUC"
            value={`${fmt(ensPix.pr_auc, 4)} (${fmt(ensPix.lift, 1)}×)`}
            unitOrNote={`IceUNet 3-seed ensemble (Dice ${fmt(
              ensPix.dice,
              4
            )}, IoU ${fmt(ensPix.iou, 4)}) vs 7×7+15×15 HistGBDT (${fmt(
              histCtx.pr_auc,
              4
            )}). Random = ${fmtPct(pmd.unique_test_prevalence, 4)}.`}
            provenance="reports/real/pixel_metrics_deduped.json"
            tone="ice"
          />

          <StatCard
            label="Ambiguity Band Impact (ROC-AUC)"
            tooltipTerm="Ambiguity Band"
            value={`${fmt(cnnSummary.primary.roc_auc.mean, 4)} → ${fmt(
              cnnSummary.clean.roc_auc.mean,
              4
            )}`}
            unitOrNote={`Removing ${testCounts.ambig_1_4.toLocaleString("en-US")} ambiguous test patches (1–4 candidate-ice px, ${fmtPct(
              agr.fp_transition_fraction,
              1
            )} of FPs) lifts CustomCNN.`}
            provenance="reports/real/training_summary.json & circularity_ablation.json"
            tone="default"
          />
        </div>
      </section>

      {/* Sticky section progress bar */}
      <StoryProgressNav />

      {/* SECTION 01: PROBLEM */}
      <section id="problem" className="scroll-mt-28 space-y-6 pb-12 border-b border-line">
        <SectionHeader
          eyebrow="01 · PROBLEM"
          title="Separating circular polarimetric proxies from genuine radar texture"
          subtitle={`Across ${dataset.total.patches.toLocaleString("en-US")} overlapping 64×64 patches along ${dataset.config.n_strips} spatial strips separated by ${dataset.config.buffer_pixels} px buffers, models must infer candidate ice proxy labels using raw [HH, HV, VV] intensity while never touching CPR or DOP.`}
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 space-y-4">
            <div className="rounded-md border border-line bg-surface-elevated p-4 sm:p-5">
              <div className="flex items-center justify-between gap-2 text-xs font-semibold uppercase tracking-wider text-muted">
                <span>
                  20-Strip Along-Track Partition{" "}
                  <Tooltip term="Strip" />
                </span>
                <span className="font-mono numeral">
                  Buffer = {dataset.config.buffer_pixels} px (
                  {dataset.config.buffer_pixels / dataset.config.patch_size}×
                  patch)
                </span>
              </div>

              {/* Strip map purely from split_manifest counts */}
              <div className="mt-4 grid grid-cols-10 sm:grid-cols-20 gap-1">
                {dataset.strips.map((st) => {
                  const splitStyle =
                    st.split === "test"
                      ? "bg-accent text-white border-accent"
                      : st.split === "val"
                      ? "bg-warning-soft text-warning border-warning/40"
                      : "bg-surface text-muted border-line";
                  return (
                    <div
                      key={st.strip_id}
                      title={`Strip ${st.strip_id} (${st.split}): ${st.patches} patches, ${st.positives} positive`}
                      className={`flex flex-col items-center justify-center rounded border py-2 font-mono text-[10px] leading-tight numeral ${splitStyle}`}
                    >
                      <span className="font-semibold">{st.strip_id}</span>
                      <span className="text-[9px] opacity-80">
                        {st.split === "test"
                          ? "TST"
                          : st.split === "val"
                          ? "VAL"
                          : "TRN"}
                      </span>
                    </div>
                  );
                })}
              </div>

              <div className="mt-3 flex flex-wrap gap-4 text-xs text-muted">
                <span>
                  <span className="inline-block h-2.5 w-2.5 rounded-sm bg-surface border border-line mr-1.5 align-middle" />
                  Train ({dataset.config.train_strips.length} strips,{" "}
                  <span className="font-mono numeral">
                    {dataset.counts.train.patches.toLocaleString("en-US")}
                  </span>{" "}
                  patches)
                </span>
                <span>
                  <span className="inline-block h-2.5 w-2.5 rounded-sm bg-warning-soft border border-warning/40 mr-1.5 align-middle" />
                  Val ({dataset.config.val_strips.join(", ")},{" "}
                  <span className="font-mono numeral">
                    {dataset.counts.val.patches.toLocaleString("en-US")}
                  </span>
                  )
                </span>
                <span>
                  <span className="inline-block h-2.5 w-2.5 rounded-sm bg-accent mr-1.5 align-middle" />
                  Held-out Test ({dataset.config.test_strips.join(", ")},{" "}
                  <span className="font-mono numeral">
                    {dataset.counts.test.patches.toLocaleString("en-US")}
                  </span>
                  )
                </span>
              </div>
            </div>
          </div>

          <div className="lg:col-span-5 rounded-md border border-line bg-surface-elevated p-4 sm:p-5 space-y-3 text-sm">
            <h3 className="font-display text-lg font-semibold text-ink">
              Test Set Composition (N = {testCounts.patches.toLocaleString("en-US")})
            </h3>
            <p className="text-xs leading-relaxed text-muted">
              Only{" "}
              <span className="font-mono font-semibold text-ice-500 numeral">
                {testCounts.positives} ({fmtPct(testCounts.prevalence, 1)})
              </span>{" "}
              of test patches cross the &ge;{dataset.config.min_positive_pixels}{" "}
              px threshold for positive labels, while{" "}
              <span className="font-mono font-semibold text-warning numeral">
                {testCounts.ambig_1_4} (
                {fmtPct(testCounts.ambig_1_4 / testCounts.patches, 1)})
              </span>{" "}
              sit right inside the 1–4 px{" "}
              <span className="font-medium text-ink">
                ambiguity band
              </span>
              <Tooltip term="Ambiguity Band" />.
            </p>

            <div className="space-y-2 pt-1">
              {[
                {
                  label: `Zero-pixel negatives (0 px)`,
                  count: testCounts.zero_neg,
                  pct: (testCounts.zero_neg / testCounts.patches) * 100,
                  barClass: "bg-stone-500",
                },
                {
                  label: `Ambiguity band (1–4 px, labeled 0)`,
                  count: testCounts.ambig_1_4,
                  pct: (testCounts.ambig_1_4 / testCounts.patches) * 100,
                  barClass: "bg-warning",
                },
                {
                  label: `Candidate-ice positive (>=${dataset.config.min_positive_pixels} px)`,
                  count: testCounts.positives,
                  pct: (testCounts.positives / testCounts.patches) * 100,
                  barClass: "bg-ice-500",
                },
              ].map((bar) => (
                <div key={bar.label} className="space-y-1 text-xs">
                  <div className="flex justify-between">
                    <span className="text-ink">{bar.label}</span>
                    <span className="font-mono text-muted numeral">
                      {bar.count} ({bar.pct.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-surface">
                    <div
                      className={`h-full ${bar.barClass}`}
                      style={{ width: `${bar.pct.toFixed(1)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 02: PIPELINE */}
      <section id="pipeline" className="scroll-mt-28 space-y-6 py-12 border-b border-line">
        <SectionHeader
          eyebrow="02 · PIPELINE"
          title="Interactive four-step radar-to-ice-map workflow"
          subtitle="Step through raw calibrated backscatter, anti-circularity proxy labeling, evaluated models, and the distortion-corrected Strip 0 candidate ice signature map."
        />

        <PipelineInteractive data={pipelineStepData} />
      </section>

      {/* SECTION 03: FINDINGS */}
      <section id="findings" className="scroll-mt-28 space-y-6 py-12 border-b border-line">
        <SectionHeader
          eyebrow="03 · FINDINGS"
          title="Three empirical takeaways from frozen multi-seed experiments"
          subtitle="All claims below are restricted to strict JSON outputs audited against held-out strips without cherry-picking."
        />

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <Callout
            variant="finding"
            title="Deep CNNs tie simple linear baselines"
            provenance="reports/real/block6_stats.json"
          >
            Across 5-fold strip CV, CustomCNN (
            <span className="font-mono numeral">
              {fmt(cnnCv.mean, 4)} &plusmn; {fmt(cnnCv.std, 4)}
            </span>
            ) does not meaningfully exceed a 3-feature Logistic Regression (
            <span className="font-mono numeral">
              {fmt(lrCv.mean, 4)} &plusmn; {fmt(lrCv.std, 4)}
            </span>
            ). On {bootCnnVsLr.n_subblocks} paired spatial sub-blocks,{" "}
            <span className="font-mono numeral">
              &Delta;ROC-AUC = {fmtSigned(bootCnnVsLr.delta_roc_auc, 4)}
            </span>{" "}
            with 95% CI{" "}
            <span className="font-mono numeral">{ciCnnLr}</span>{" "}
            crossing zero.
          </Callout>

          <Callout
            variant="caveat"
            title={`Ambiguity band drives ${fmtPct(
              agr.fp_transition_fraction,
              1
            )} of FPs`}
            provenance="reports/real/circularity_ablation.json"
          >
            CustomCNN (seed 42) produces{" "}
            <span className="font-mono numeral">
              {agr.fp_transition_count} / {agr.fp_count}
            </span>{" "}
            false positives (<span className="font-mono numeral">
              {fmtPct(agr.fp_transition_fraction, 1)}
            </span>
            ) on patches containing 1–4 candidate-ice pixels just below the{" "}
            &ge;{dataset.config.min_positive_pixels} px cutoff. Dropping those{" "}
            <span className="font-mono numeral">{testCounts.ambig_1_4}</span>{" "}
            boundary patches raises CustomCNN ROC-AUC to{" "}
            <span className="font-mono numeral">
              {fmt(cnnSummary.clean.roc_auc.mean, 4)}
            </span>
            .
          </Callout>

          <Callout
            variant="negative-result"
            title="Uncertainty abstention & phase oracle fail to separate"
            provenance="reports/real/selective_redone.json & phase_oracle_diagnostic.json"
          >
            Abstaining by Ensemble Variance yields worse AURC (
            <span className="font-mono numeral">{fmt(aurcEns, 4)}</span>) than
            simple confidence{" "}
            <span className="font-mono numeral">
              |p &minus; 0.5| ({fmt(aurcConf, 4)})
            </span>{" "}
            or MC Entropy (
            <span className="font-mono numeral">{fmt(aurcMcEnt, 4)}</span>;
            Random ={" "}
            <span className="font-mono numeral">{fmt(aurcRand, 4)}</span>).
            Giving IceUNet a circular 4th CPR channel yields{" "}
            <span className="font-mono numeral">
              &Delta;PR-AUC {fmtSigned(poDelta, 4)}
            </span>
            —smaller than nondeterministic run spread ({" "}
            <span className="font-mono numeral">{fmt(poRunSd, 4)}</span>).
          </Callout>
        </div>
      </section>

      {/* SECTION 04: HONEST LIMITS */}
      <section id="limits" className="scroll-mt-28 space-y-6 py-12 border-b border-line">
        <SectionHeader
          eyebrow="04 · HONEST LIMITS"
          title="Constraints that bound scientific interpretation"
          subtitle="High patch ROC-AUC on Strip 0 does not imply physical ice discovery or cross-scene generalization."
        />

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="rounded-md border border-line bg-surface-elevated p-4 sm:p-5">
            <h3 className="font-display text-base font-semibold text-ink">
              1. Polarimetric Proxy Labels &ne; Ground Truth Ice
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              Training targets come from CPR &gt;{" "}
              {dataset.config.cpr_threshold.toFixed(1)} and DOP &lt;{" "}
              {dataset.config.dop_threshold.toFixed(2)}. Steep crater wall
              slopes and blocky ejecta can elevate CPR through geometric
              double-bounce even in ice-free regolith.
            </p>
          </div>

          <div className="rounded-md border border-line bg-surface-elevated p-4 sm:p-5">
            <h3 className="font-display text-base font-semibold text-ink">
              2. Severe Across-Strip Heterogeneity
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              CustomCNN pooled ROC-AUC hides large domain drift between test
              strips: Strip 0 achieves{" "}
              <span className="font-mono text-ink numeral">
                {fmt(testStripsList["0"].roc_auc, 4)}
              </span>
              , whereas Strip 8 drops to{" "}
              <span className="font-mono text-ink numeral">
                {fmt(testStripsList["8"].roc_auc, 4)}
              </span>{" "}
              and Strip 15 reaches{" "}
              <span className="font-mono text-ink numeral">
                {fmt(testStripsList["15"].roc_auc, 4)}
              </span>
              .
            </p>
          </div>

          <div className="rounded-md border border-line bg-surface-elevated p-4 sm:p-5">
            <h3 className="font-display text-base font-semibold text-ink">
              3. Miscalibrated Pixel Probabilities (BSS &lt; 0)
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              Class-weighted training inflates pixel posteriors against{" "}
              <span className="font-mono text-ink numeral">
                {fmtPct(pmd.unique_test_prevalence, 4)}
              </span>{" "}
              base prevalence: 3-seed IceUNet yields Brier Skill Score{" "}
              <span className="font-mono text-negative numeral">
                {fmt(
                  seg.uncertainty_hardened.calibration_brier.deep_ensemble
                    .brier_skill_score,
                  2
                )}
              </span>{" "}
              and pixel Dice{" "}
              <span className="font-mono text-ink numeral">
                {fmt(ensPix.dice, 4)}
              </span>
              .
            </p>
          </div>

          <div className="rounded-md border border-line bg-surface-elevated p-4 sm:p-5">
            <h3 className="font-display text-base font-semibold text-ink">
              4. External Georeferencing Offset
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              Independent 10-fold GCP LOOCV residual is{" "}
              <span className="font-mono text-ink numeral">
                {fmt(g10.ten_fold_median_m, 1)} m
              </span>
              , yet external Chandrayaan-2 SRI vs. LRO overlay exhibits{" "}
              <span className="font-mono text-warning numeral">
                {fmt(gs.swath_offset_median_m, 1)} m
              </span>{" "}
              median swath offset across{" "}
              <span className="font-mono text-ink numeral">
                {fmt(gs.overlap_pct, 1)}%
              </span>{" "}
              overlap.
            </p>
          </div>
        </div>
      </section>

      {/* SECTION 05: EXPLORE */}
      <section id="explore" className="scroll-mt-28 space-y-6 pt-12">
        <SectionHeader
          eyebrow="05 · EXPLORE"
          title="Inspect every table, sprite tile, and failure mode"
          subtitle="All benchmark views below pull straight from version-audited reports/real JSON exports."
        />

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {exploreCards.map((card) => (
            <a
              key={card.href}
              href={withBasePath(card.href)}
              className="group flex flex-col justify-between rounded-md border border-line bg-surface-elevated p-4 sm:p-5 transition-colors hover:border-accent hover:bg-surface"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11px] font-medium text-accent numeral">
                    {card.stat}
                  </span>
                  <ArrowRight
                    className="h-4 w-4 text-muted transition-transform group-hover:translate-x-0.5 group-hover:text-accent"
                    aria-hidden="true"
                  />
                </div>
                <h3 className="mt-2 font-display text-lg font-semibold text-ink group-hover:text-accent transition-colors">
                  {card.title}
                </h3>
                <p className="mt-1.5 text-xs leading-relaxed text-muted">
                  {card.summary}
                </p>
              </div>
            </a>
          ))}
        </div>
      </section>
    </div>
  );
}

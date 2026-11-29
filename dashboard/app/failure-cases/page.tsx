"use client";

import React from "react";
import {
  getGradCamData,
  getSegmentationUncertaintyData,
  getSpriteManifestData,
  fmt,
  fmtPct,
} from "../../lib/data";
import { withBasePath } from "../../lib/basePath";
import { PageIntro } from "../../components/PageIntro";
import { SectionHeader } from "../../components/SectionHeader";
import { StatCard } from "../../components/StatCard";
import { Callout } from "../../components/Callout";
import { FigureCard } from "../../components/FigureCard";
import { PatchSprite } from "../../components/PatchSprite";
import { ComparisonSlider } from "../../components/ComparisonSlider";
import { DataTable, ColumnDef } from "../../components/DataTable";

interface DisagreementCase {
  case_id: number;
  patch_index: number;
  case_type: string;
  sub_type: string;
  model_prob: number;
  rule_label: number;
  model_pred: number;
  pos_pixels: number;
  cpr_mean: number;
  dop_mean: number;
}

export default function FailureCasesPage() {
  const gradcam = getGradCamData();
  const seg = getSegmentationUncertaintyData();
  const spriteMeta = getSpriteManifestData();

  const cab = seg.circularity_ablation;
  const agr = cab.agreement_stats;
  const disagreements: DisagreementCase[] = cab.disagreement_cases;
  const failureSlots = gradcam.slots.filter((s) => s.slot.startsWith("failure_"));

  const disCols: ColumnDef<DisagreementCase>[] = [
    {
      key: "patch",
      label: "Patch #",
      sortable: true,
      numericValue: (r) => r.patch_index,
      render: (r) => <span className="font-mono font-semibold text-ink">#{r.patch_index}</span>,
    },
    {
      key: "type",
      label: "Disagreement Type",
      render: (r) => <span className="font-medium text-ink">{r.case_type}</span>,
    },
    {
      key: "sub",
      label: "Root Cause Bracket",
      render: (r) => <span className="text-muted text-xs">{r.sub_type}</span>,
    },
    {
      key: "prob",
      label: "CustomCNN p",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.model_prob,
      render: (r) => <span className="font-semibold text-accent">{fmt(r.model_prob, 4)}</span>,
    },
    {
      key: "pos_px",
      label: "Ice Proxy Px",
      align: "right",
      sortable: true,
      numericValue: (r) => r.pos_pixels,
      render: (r) => <span className="text-ice-500">{r.pos_pixels}</span>,
    },
    {
      key: "cpr",
      label: "CPR mean",
      align: "right",
      numericValue: (r) => r.cpr_mean,
      render: (r) => <span className="text-muted">{fmt(r.cpr_mean, 3)}</span>,
    },
    {
      key: "dop",
      label: "DOP mean",
      align: "right",
      numericValue: (r) => r.dop_mean,
      render: (r) => <span className="text-muted">{fmt(r.dop_mean, 3)}</span>,
    },
  ];

  return (
    <div className="space-y-12">
      <PageIntro
        eyebrow="FAILURE CASES & AMBIGUITY AUDIT"
        title="Why Confident Predictions Disagree With Proxy Label Boundaries"
        whatShows={`Model-vs-rule agreement counts across all N=${agr.total_test_patches.toLocaleString("en-US")} frozen test patches, the four highest-confidence Grad-CAM failure slots (#${failureSlots.map((s) => s.patch_idx).join(", #")}), and 8 boundary disagreement archetypes.`}
        takeaway={`${agr.fp_transition_count} of ${agr.fp_count} CustomCNN false positives (${fmtPct(agr.fp_transition_fraction, 1)}) contain 1–4 candidate-ice pixels right below the discrete >=5 px label boundary—not random background confusion.`}
        provenance="reports/real/circularity_ablation.json & dashboard/public/data/gradcam/manifest.json"
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Rule Agreement Rate"
          value={fmtPct(agr.agreement_rate, 1)}
          unitOrNote={`${agr.agreement_count.toLocaleString("en-US")} / ${agr.total_test_patches.toLocaleString("en-US")} (TP=${agr.tp_count}, TN=${agr.tn_count})`}
          provenance="circularity_ablation.json"
          tone="good"
        />
        <StatCard
          label="False Positives (FP)"
          value={String(agr.fp_count)}
          unitOrNote={`${agr.fp_transition_count} sit in 1–4 px band; only ${agr.fp_pure_negative_count} have 0 candidate-ice px.`}
          provenance="circularity_ablation.json"
          tone="warning"
        />
        <StatCard
          label="Transition Band of FP"
          tooltipTerm="Ambiguity Band"
          value={fmtPct(agr.fp_transition_fraction, 1)}
          unitOrNote="Disagreements caused by discrete >=5 px label cutoff."
          provenance="circularity_ablation.json"
          tone="accent"
        />
        <StatCard
          label="False Negatives (FN)"
          value={String(agr.fn_count)}
          unitOrNote="Mainly low-pixel-count positives near the >=5 px floor."
          provenance="circularity_ablation.json"
          tone="negative"
        />
      </div>

      <Callout
        variant="caveat"
        title="Discrete patch binarization creates unavoidable borderline errors"
        provenance="reports/real/circularity_ablation.json"
      >
        On raw intensities alone, a patch with 4 candidate-ice pixels looks virtually
        indistinguishable from a patch labeled positive with 5 candidate-ice pixels.
        Consequently, {agr.fp_transition_count} of {agr.fp_count} false alarms reflect
        quantization across the 5-pixel rule rather than total model breakdown.
      </Callout>

      {/* FROZEN TOP-4 FAILURE GRAD-CAM CASES */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="01 · HIGHEST-CONFIDENCE FAILURE MODES (N=2,018)"
          title={`CustomCNN seed 2024 top false positives (#${failureSlots[0]?.patch_idx}, #${failureSlots[1]?.patch_idx}) & false negatives (#${failureSlots[2]?.patch_idx}, #${failureSlots[3]?.patch_idx})`}
          subtitle="Slide between HH radar input and CustomCNN Grad-CAM saliency maps exported from frozen checkpoints."
        />

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {failureSlots.map((slot) => (
            <FigureCard
              key={slot.slot}
              figureLabel={`${slot.category} · Strip ${slot.strip_id}`}
              title={`Patch #${slot.patch_idx} — True=${slot.true_label}, p=${fmt(
                slot.trained_model.score,
                4
              )} (Untrained=${fmt(slot.untrained_model.score, 4)})`}
              caption={`Coordinates [${slot.coords[0]}, ${slot.coords[1]}]. Trained score vs. threshold ${fmt(
                slot.trained_model.threshold,
                2
              )}.`}
              provenance="gradcam/manifest.json"
            >
              <ComparisonSlider
                beforeImage={withBasePath(`/${slot.base_image}`)}
                afterImage={withBasePath(`/${slot.trained_model.gradcam_image}`)}
                beforeLabel="Raw HH Patch"
                afterLabel="Trained Grad-CAM"
              />
            </FigureCard>
          ))}
        </div>
      </section>

      {/* 8 DISAGREEMENT CASES TABLE + SPRITE GALLERY */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="02 · BOUNDARY DISAGREEMENT CASE STUDIES"
          title="Eight diagnostic patches contrasting CustomCNN vs. Polarimetric Proxy Rule"
          subtitle="Inspect HH backscatter textures directly alongside CPR/DOP stats."
        />

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2.5">
          {disagreements.map((dc) => (
            <div
              key={dc.case_id}
              className="rounded-md border border-line bg-surface-elevated p-2 text-center space-y-1.5 text-[11px]"
            >
              <PatchSprite
                patchIdx={dc.patch_index}
                channel="hh"
                size={84}
                cols={spriteMeta.cols}
                rows={spriteMeta.rows}
                perSheet={spriteMeta.per_sheet}
                className="mx-auto"
              />
              <div className="font-mono font-semibold text-ink numeral">
                #{dc.patch_index}
              </div>
              <div className="font-mono text-[10px] text-accent numeral">
                p={fmt(dc.model_prob, 2)} · {dc.pos_pixels}px
              </div>
            </div>
          ))}
        </div>

        <DataTable
          rows={disagreements}
          columns={disCols}
          rowKey={(r) => String(r.case_id)}
          caption="Exhaustive breakdown of representative FP/FN disagreement archetypes (reports/real/circularity_ablation.json)."
        />
      </section>
    </div>
  );
}

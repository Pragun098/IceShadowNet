"use client";

import React, { useState } from "react";
import { getGradCamData, getPipelineStagesData, fmt } from "../../lib/data";
import { withBasePath } from "../../lib/basePath";
import { PageIntro } from "../../components/PageIntro";
import { SectionHeader } from "../../components/SectionHeader";
import { FigureCard } from "../../components/FigureCard";
import { ComparisonSlider } from "../../components/ComparisonSlider";

const STAGE_DETAILS = [
  {
    stage: 1,
    tag: "INPUT CHANNEL 1",
    formula: "I_HH = log10(|S_HH|² + 1e-5)",
    summary: "Co-polarized horizontal radar return. Rough slopes and ejecta appear bright; shadows appear dark.",
  },
  {
    stage: 2,
    tag: "INPUT CHANNEL 2",
    formula: "I_HV = log10(|0.5 * (S_HV + S_VH)|² + 1e-5)",
    summary: "Symmetrized cross-polarized backscatter, carrying the primary volume-depolarization signal.",
  },
  {
    stage: 3,
    tag: "INPUT CHANNEL 3",
    formula: "I_VV = log10(|S_VV|² + 1e-5)",
    summary: "Co-polarized vertical return paired with HH and HV inside the 3-channel model input tensor.",
  },
  {
    stage: 4,
    tag: "DISPLAY / SMOOTHED",
    formula: "Uniform box filter (W = 7×7)",
    summary: "Spatial multilooking reduces coherent radar speckle prior to polarimetric covariance decomposition.",
  },
  {
    stage: 5,
    tag: "LABEL PROXY METRIC 1",
    formula: "CPR = <|S_RR|²> / <|S_RL|²>  (excluded from model inputs)",
    summary: "High CPR (> 1.0) indicates same-sense circular reflection characteristic of volume scattering or steep roughness.",
  },
  {
    stage: 6,
    tag: "LABEL PROXY METRIC 2",
    formula: "DOP = sqrt(S1² + S2² + S3²) / S0  (excluded from model inputs)",
    summary: "Low DOP (< 0.13) identifies strongly depolarized scattered radar echoes rather than clean specular returns.",
  },
  {
    stage: 7,
    tag: "SUPERVISION MASK",
    formula: "Y_pixel = (CPR > 1.0) & (DOP < 0.13)",
    summary: "Candidate ice proxy binary target mask (cyan). Strictly isolated from all classifier and U-Net input branches.",
  },
  {
    stage: 8,
    tag: "PATCH EXTRACTION",
    formula: "64×64 windows, stride=32, Y_patch = 1 iff sum(Y_pixel) >= 5",
    summary: "Cyan tiles highlight positive training/evaluation patches; dashed frames show background and ambiguity patches.",
  },
];

export default function PipelinePage() {
  const pipeline = getPipelineStagesData();
  const gradcam = getGradCamData();

  const [selectedStage, setSelectedStage] = useState(1);
  const [selectedSlotIdx, setSelectedSlotIdx] = useState(0);

  const stageObj =
    pipeline.stages.find((s) => s.stage === selectedStage) ?? pipeline.stages[0];
  const stageMeta =
    STAGE_DETAILS.find((d) => d.stage === selectedStage) ?? STAGE_DETAILS[0];

  const slots = gradcam.slots;
  const activeSlot = slots[selectedSlotIdx] ?? slots[0];

  return (
    <div className="space-y-12">
      <PageIntro
        eyebrow="DFSAR SIGNAL PIPELINE"
        title="From Raw Quad-Pol SLC to Proxy Labels & Grad-CAM Attribution"
        whatShows="All eight calibrated preprocessing transforms from Chandrayaan-2 DFSAR L1A complex data alongside a side-by-side Untrained vs. Trained CustomCNN Grad-CAM comparison across 28 frozen test patches."
        takeaway="Only stages 1–3 enter any model; stages 5–7 compute external CPR/DOP candidate-ice labels. Training sharpens Grad-CAM localization toward localized scatter hotspots."
        provenance="dashboard/public/data/pipeline_stages/manifest.json & gradcam/manifest.json"
      />

      {/* 8-STAGE INTERACTIVE EXPLORER */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="01 · PREPROCESSING STAGES (LINE 100,000 CROP)"
          title="Inspect each signal stage interactively"
          subtitle={`Crops are rotated 90 degrees so the along-track azimuth axis (${pipeline.crop_dimensions.original_height} lines) runs horizontally.`}
        />

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-1.5">
          {pipeline.stages.map((st) => {
            const active = st.stage === selectedStage;
            return (
              <button
                key={st.stage}
                type="button"
                onClick={() => setSelectedStage(st.stage)}
                className={`rounded-md border px-2.5 py-2 text-left transition-colors ${
                  active
                    ? "border-accent bg-accent text-white"
                    : "border-line bg-surface-elevated text-ink hover:bg-surface"
                }`}
              >
                <div className="font-mono text-[10px] opacity-80">STAGE {st.stage}</div>
                <div className="mt-0.5 truncate text-xs font-semibold">{st.name}</div>
              </button>
            );
          })}
        </div>

        <FigureCard
          figureLabel={`Stage ${stageObj.stage} · ${stageMeta.tag}`}
          title={stageObj.name}
          caption={`${stageMeta.summary} Scale range: ${fmt(stageObj.scale_min, 3)} to ${fmt(
            stageObj.scale_max,
            3
          )} (${stageObj.units}).`}
          whatAmILookingAt={`Formula: ${stageMeta.formula}. Image represents pure calibrated radar values stretched monotonically across percentiles without synthetic post-processing.`}
          provenance="pipeline_stages/manifest.json"
        >
          <img
            src={withBasePath(`/${stageObj.image_webp}`)}
            alt={stageObj.name}
            width={2048}
            height={464}
            className="w-full h-auto rounded border border-line bg-surface"
          />
        </FigureCard>
      </section>

      {/* UNTRAINED VS TRAINED GRAD-CAM SLIDER */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="02 · ATTRIBUTION CHECK (CUSTOMCNN SEED 2024)"
          title="Does training shift CustomCNN attention from speckle noise?"
          subtitle={`Compare random initialization (torch.manual_seed(2024)) against converged CustomCNN across ${slots.length} frozen test cases.`}
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-5 space-y-2">
            <label
              htmlFor="slot-select"
              className="block font-mono text-xs font-semibold uppercase tracking-wider text-muted"
            >
              Select Frozen Test Patch Slot
            </label>
            <select
              id="slot-select"
              value={selectedSlotIdx}
              onChange={(e) => setSelectedSlotIdx(Number(e.target.value))}
              className="w-full rounded-md border border-line bg-surface-elevated px-3 py-2 text-sm text-ink"
            >
              {slots.map((s, idx) => (
                <option key={s.slot} value={idx}>
                  {s.category} — Patch #{s.patch_idx} (Strip {s.strip_id}, p=
                  {s.trained_model.score.toFixed(3)})
                </option>
              ))}
            </select>

            <dl className="grid grid-cols-2 gap-3 rounded-md border border-line bg-surface-elevated p-4 font-mono text-xs">
              <div>
                <dt className="text-[11px] text-muted">Patch &amp; Strip</dt>
                <dd className="mt-0.5 font-semibold text-ink numeral">
                  #{activeSlot.patch_idx} (Strip {activeSlot.strip_id})
                </dd>
              </div>
              <div>
                <dt className="text-[11px] text-muted">True Label</dt>
                <dd className="mt-0.5 font-semibold text-ice-500">
                  {activeSlot.true_label === 1 ? "Candidate Ice (1)" : "Background (0)"}
                </dd>
              </div>
              <div>
                <dt className="text-[11px] text-muted">Untrained Score</dt>
                <dd className="mt-0.5 font-semibold text-muted numeral">
                  {fmt(activeSlot.untrained_model.score, 4)}
                </dd>
              </div>
              <div>
                <dt className="text-[11px] text-muted">Trained Score</dt>
                <dd className="mt-0.5 font-semibold text-accent numeral">
                  {fmt(activeSlot.trained_model.score, 4)}
                </dd>
              </div>
            </dl>

            <p className="text-xs leading-relaxed text-muted">
              Grad-CAM heatmaps are normalized per patch [0, 1] over Layer <code className="font-mono">conv3</code>.
              Saliency shows relative feature attribution within the CNN and is illustrative rather than standalone physical proof.
            </p>
          </div>

          <div className="lg:col-span-7">
            <FigureCard
              figureLabel={`Grad-CAM Comparison · ${activeSlot.category}`}
              title={`Patch #${activeSlot.patch_idx}: Untrained Init vs. Trained CustomCNN`}
              caption="Drag or use the accessible slider below to compare convolutional attribution before and after optimization."
              provenance="dashboard/public/data/gradcam/manifest.json"
            >
              <ComparisonSlider
                beforeImage={withBasePath(`/${activeSlot.untrained_model.gradcam_image}`)}
                afterImage={withBasePath(`/${activeSlot.trained_model.gradcam_image}`)}
                beforeLabel={`Untrained (p=${fmt(activeSlot.untrained_model.score, 3)})`}
                afterLabel={`Trained (p=${fmt(activeSlot.trained_model.score, 3)})`}
              />
            </FigureCard>
          </div>
        </div>
      </section>
    </div>
  );
}

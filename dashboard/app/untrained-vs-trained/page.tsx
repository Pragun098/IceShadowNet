"use client";

import React, { useMemo, useState } from "react";
import { getGradCamData, fmt } from "../../lib/data";
import { withBasePath } from "../../lib/basePath";
import { PageIntro } from "../../components/PageIntro";
import { ComparisonSlider } from "../../components/ComparisonSlider";
import { FigureCard } from "../../components/FigureCard";

type GroupFilter = "all" | "failure" | "tp" | "fp" | "fn" | "tn";

export default function UntrainedVsTrainedPage() {
  const gradcam = getGradCamData();
  const [group, setGroup] = useState<GroupFilter>("all");
  const [activeSlotIdx, setActiveSlotIdx] = useState<number>(0);

  const filtered = useMemo(() => {
    if (group === "all") return gradcam.slots;
    if (group === "failure") return gradcam.slots.filter((s) => s.slot.startsWith("failure_"));
    return gradcam.slots.filter((s) => s.slot.startsWith(`${group}_`));
  }, [gradcam.slots, group]);

  const activeSlot = filtered[activeSlotIdx] ?? filtered[0] ?? gradcam.slots[0];

  return (
    <div className="space-y-8">
      <PageIntro
        eyebrow="ATTRIBUTION SHIFT AUDIT"
        title="Untrained Random Init vs. Trained CustomCNN Grad-CAM Gallery"
        whatShows={`Complete ${gradcam.slots_count}-patch gallery comparing CustomCNN (seed 2024) at random initialization against converged weights across Failures, TP, FP, FN, and TN test slots.`}
        takeaway="Gradient-weighted class activation refocuses from diffuse speckle across random filters toward bright depolarized spatial features—though saliency cannot separate genuine subsurface scatterers from steep topographic clutter."
        provenance="dashboard/public/data/gradcam/manifest.json"
      />

      <div className="flex flex-wrap gap-1.5">
        {[
          { id: "all" as const, label: `All Slots (${gradcam.slots.length})` },
          { id: "failure" as const, label: "Top Failures (4)" },
          { id: "tp" as const, label: "True Positives (6)" },
          { id: "fp" as const, label: "False Positives (6)" },
          { id: "fn" as const, label: "False Negatives (6)" },
          { id: "tn" as const, label: "True Negatives (6)" },
        ].map((btn) => (
          <button
            key={btn.id}
            type="button"
            onClick={() => {
              setGroup(btn.id);
              setActiveSlotIdx(0);
            }}
            className={`rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
              group === btn.id
                ? "border-accent bg-accent text-white"
                : "border-line bg-surface-elevated text-ink hover:bg-surface"
            }`}
          >
            {btn.label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-2 gap-2 max-h-[540px] overflow-y-auto pr-1">
          {filtered.map((s, idx) => {
            const isSel = activeSlot.slot === s.slot;
            return (
              <button
                key={s.slot}
                type="button"
                onClick={() => setActiveSlotIdx(idx)}
                className={`rounded-md border p-2.5 text-left text-xs transition-all ${
                  isSel
                    ? "border-accent bg-surface ring-1 ring-accent"
                    : "border-line bg-surface-elevated hover:bg-surface"
                }`}
              >
                <div className="font-mono text-[10px] font-semibold uppercase text-accent">
                  {s.category}
                </div>
                <div className="mt-0.5 font-mono font-semibold text-ink numeral">
                  Patch #{s.patch_idx} (S{s.strip_id})
                </div>
                <div className="mt-1 font-mono text-[10px] text-muted numeral">
                  Init {fmt(s.untrained_model.score, 2)} &rarr;{" "}
                  <strong className="text-ink">{fmt(s.trained_model.score, 3)}</strong>
                </div>
              </button>
            );
          })}
        </div>

        <div className="lg:col-span-7">
          <FigureCard
            figureLabel={`${activeSlot.category} · Strip ${activeSlot.strip_id}`}
            title={`Patch #${activeSlot.patch_idx}: True Label = ${activeSlot.true_label}, Trained Prob = ${fmt(
              activeSlot.trained_model.score,
              4
            )}`}
            caption={`${gradcam.resolution}; Grad-CAM ${gradcam.heatmap_normalization} over conv3.`}
            provenance="gradcam/manifest.json"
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
    </div>
  );
}

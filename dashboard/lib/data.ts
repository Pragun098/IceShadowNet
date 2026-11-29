import datasetSummaryJson from "../public/data/dataset_summary.json";
import resultsJson from "../public/data/results.json";
import trainingCurvesJson from "../public/data/training_curves.json";
import perPatchScoresJson from "../public/data/per_patch_scores.json";
import gradCamJson from "../public/data/gradcam/manifest.json";
import pipelineStagesJson from "../public/data/pipeline_stages/manifest.json";
import metaJson from "../public/data/meta.json";
import segmentationUncertaintyJson from "../public/data/segmentation_uncertainty.json";
import archivedMidsemJson from "../public/data/archived_midsem.json";
import spriteManifestJson from "../public/data/patches/sprite_manifest.json";

export interface PatchRecord {
  patch_idx: number;
  coords: number[];
  strip_id: number;
  label: number;
  pos_px: number;
  ice_frac: number;
  cpr_mean: number;
  dop_mean: number;
  is_clean: boolean;
  sprite_sheet: number;
  sprite_row: number;
  sprite_col: number;
  image_path?: string;
  image_hh?: string;
  image_hv?: string;
  image_vv?: string;
  scores: Record<string, number>;
}

export function getDatasetSummaryData() {
  return datasetSummaryJson;
}

export function getResultsData() {
  return resultsJson;
}

export function getTrainingCurvesData() {
  return trainingCurvesJson;
}

export function getPatchScoresData() {
  return perPatchScoresJson as {
    metadata: {
      n_patches: number;
      n_pos: number;
      n_neg: number;
      n_runs_scored: number;
      scoring_device: string;
    };
    runs: string[];
    patches: PatchRecord[];
  };
}

export function getGradCamData() {
  return gradCamJson;
}

export function getPipelineStagesData() {
  return pipelineStagesJson;
}

export function getMetaData() {
  return metaJson;
}

export function getSegmentationUncertaintyData() {
  return segmentationUncertaintyJson;
}

export function getArchivedMidsemData() {
  return archivedMidsemJson;
}

export function getSpriteManifestData() {
  return spriteManifestJson;
}

export function fmt(val: number | null | undefined, digits = 3): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  return val.toFixed(digits);
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

export function fmtMeanStd(
  mean: number | null | undefined,
  std: number | null | undefined,
  digits = 4
): string {
  if (typeof mean !== "number" || !Number.isFinite(mean)) return "—";
  if (typeof std !== "number" || !Number.isFinite(std)) return mean.toFixed(digits);
  return `${mean.toFixed(digits)} ± ${std.toFixed(digits)}`;
}

export function fmtSigned(val: number | null | undefined, digits = 4): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  const prefix = val >= 0 ? "+" : "";
  return `${prefix}${val.toFixed(digits)}`;
}

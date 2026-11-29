"use client";

import React, { useEffect, useId, useRef, useState } from "react";
import { HelpCircle } from "lucide-react";

const GLOSSARY: Record<string, string> = {
  CPR: "Circular Polarization Ratio (RL / RR or dual-pol equivalent). Elevated values (> 1.0) indicate diffuse volume or double-bounce backscatter; steep slopes and blocky ejecta can also elevate CPR.",
  DOP: "Degree of Polarization (0 to 1). Low values (< 0.13) reflect depolarized diffuse scatter; values near 1 indicate smooth specular surface reflection.",
  "ROC-AUC":
    "Area Under the Receiver Operating Characteristic Curve (0.5 = coin flip, 1.0 = perfect ranking across thresholds). Threshold-free ranking metric.",
  "PR-AUC":
    "Area Under the Precision-Recall Curve. Baseline equals positive class prevalence; preferred over ROC-AUC for rare-target detection.",
  Dice: "Dice Similarity Coefficient (2 TP / (2 TP + FP + FN)), equivalent to F1 spatial overlap between predicted and proxy-labeled pixels or patches.",
  IoU: "Intersection over Union (TP / (TP + FP + FN)), measuring mask overlap between prediction and proxy label.",
  AURC: "Area Under the Risk-Coverage Curve for selective prediction. Lower is better: measures average error remaining as low-confidence samples are abstained.",
  ECE: "Expected Calibration Error. Measures average gap between predicted probability and empirical positive rate (0 = perfectly calibrated).",
  BSS: "Brier Skill Score (1 - BS / BS_ref). Positive beats constant prevalence prediction; negative values indicate worse calibration than base rate.",
  "Ambiguity Band":
    "Patches with 1 to 4 candidate-ice proxy pixels—just below the >= 5 px patch-positive threshold. Models experience most false positives across this label cliff.",
  Strip:
    "Vertical along-track partition of the Chandrayaan-2 SAR orbit (20 strips total, separated by 256 px guard buffers to prevent spatial leakage).",
  TPS: "Thin Plate Spline rubber-sheeting transform used to evaluate smooth geometric fit against control points.",
  NCC: "Normalized Cross-Correlation measuring sub-pixel shift between Chandrayaan-2 SAR and LRO reference imagery.",
  "Candidate Ice":
    "Radar proxy signature (CPR > 1.0 and DOP < 0.13), not direct confirmation of physical water ice.",
};

interface TooltipProps {
  term: string;
  definition?: string;
  className?: string;
}

export function Tooltip({
  term,
  definition,
  className = "",
}: TooltipProps) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLSpanElement>(null);
  const panelId = useId();

  const text =
    definition ??
    GLOSSARY[term] ??
    `Domain glossary term: ${term}. See Methods for detailed definition.`;

  useEffect(() => {
    if (!open) return;

    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setOpen(false);
      }
    }

    function handleClickOutside(e: MouseEvent) {
      if (
        containerRef.current &&
        !containerRef.current.contains(e.target as Node)
      ) {
        setOpen(false);
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handleClickOutside);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handleClickOutside);
    };
  }, [open]);

  return (
    <span
      ref={containerRef}
      className={`relative inline-flex items-center align-middle ${className}`}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-expanded={open}
        aria-describedby={open ? panelId : undefined}
        aria-label={`Explain ${term}`}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        onFocus={() => setOpen(true)}
        onBlur={(e) => {
          if (
            containerRef.current &&
            !containerRef.current.contains(e.relatedTarget as Node | null)
          ) {
            setOpen(false);
          }
        }}
        className="ml-1 inline-flex h-4 w-4 items-center justify-center rounded-full text-muted transition-colors hover:text-accent focus-visible:text-accent"
      >
        <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
      </button>

      {open && (
        <span
          id={panelId}
          role="tooltip"
          className="absolute bottom-full left-1/2 z-50 mb-2 w-72 max-w-[85vw] -translate-x-1/2 rounded-md border border-line bg-surface-elevated p-3 text-left text-xs font-normal leading-relaxed text-ink shadow-lg"
        >
          <span className="mb-1 block font-mono text-[11px] font-semibold uppercase tracking-wide text-accent">
            {term}
          </span>
          <span className="block text-muted">{text}</span>
        </span>
      )}
    </span>
  );
}

export default Tooltip;

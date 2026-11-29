import React from "react";
import Tooltip from "./Tooltip";

export type StatTone =
  | "default"
  | "accent"
  | "ice"
  | "good"
  | "warning"
  | "negative";

interface StatCardProps {
  label: string;
  value: string;
  unitOrNote?: string;
  provenance?: string;
  tone?: StatTone;
  tooltipTerm?: string;
  className?: string;
}

const TONE_CLASSES: Record<StatTone, string> = {
  default: "border-line bg-surface-elevated",
  accent: "border-line border-t-2 border-t-accent bg-surface-elevated",
  ice: "border-line border-t-2 border-t-ice-500 bg-surface-elevated",
  good: "border-line border-t-2 border-t-good bg-surface-elevated",
  warning: "border-line border-t-2 border-t-warning bg-surface-elevated",
  negative: "border-line border-t-2 border-t-negative bg-surface-elevated",
};

const VALUE_TONE_CLASSES: Record<StatTone, string> = {
  default: "text-ink",
  accent: "text-accent",
  ice: "text-ice-500",
  good: "text-good",
  warning: "text-warning",
  negative: "text-negative",
};

export function StatCard({
  label,
  value,
  unitOrNote,
  provenance,
  tone = "default",
  tooltipTerm,
  className = "",
}: StatCardProps) {
  return (
    <div
      className={`flex flex-col justify-between rounded-md border p-4 sm:p-5 transition-colors ${TONE_CLASSES[tone]} ${className}`}
    >
      <div>
        <div className="flex items-center justify-between gap-2 text-xs font-medium uppercase tracking-wider text-muted">
          <span className="inline-flex items-center">
            {label}
            {tooltipTerm && <Tooltip term={tooltipTerm} />}
          </span>
        </div>

        <div
          className={`mt-2 font-mono text-2xl sm:text-3xl font-semibold tracking-tight numeral ${VALUE_TONE_CLASSES[tone]}`}
        >
          {value}
        </div>

        {unitOrNote && (
          <p className="mt-1.5 text-xs leading-relaxed text-muted">
            {unitOrNote}
          </p>
        )}
      </div>

      {provenance && (
        <div className="mt-3 border-t border-line pt-2 font-mono text-[11px] text-muted">
          {provenance}
        </div>
      )}
    </div>
  );
}

export default StatCard;

import React from "react";

interface PatchSummary {
  patch_idx?: number;
  strip_id?: number;
  label?: number;
  prob?: number;
  cpr_mean?: number;
  dop_mean?: number;
}

interface PatchHoverCardProps {
  patch?: PatchSummary;
  onClose?: () => void;
  className?: string;
}

export function PatchHoverCard({
  patch,
  onClose,
  className = "",
}: PatchHoverCardProps) {
  if (!patch) return null;

  return (
    <div
      className={`rounded-md border border-line bg-surface-elevated p-3 text-xs text-ink shadow-md ${className}`}
    >
      <div className="flex items-center justify-between gap-2 border-b border-line pb-1.5">
        <span className="font-mono font-semibold text-accent">
          Patch #{patch.patch_idx ?? "—"}
        </span>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            className="text-muted hover:text-ink"
            aria-label="Close patch details"
          >
            &times;
          </button>
        )}
      </div>

      <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-[11px]">
        <dt className="text-muted">Strip</dt>
        <dd className="text-right numeral">{patch.strip_id ?? "—"}</dd>
        <dt className="text-muted">Proxy label</dt>
        <dd className="text-right numeral">
          {patch.label === 1 ? "Candidate Ice" : "Background"}
        </dd>
        {typeof patch.prob === "number" && (
          <>
            <dt className="text-muted">Model p</dt>
            <dd className="text-right numeral">{patch.prob.toFixed(3)}</dd>
          </>
        )}
        {typeof patch.cpr_mean === "number" && (
          <>
            <dt className="text-muted">CPR mean</dt>
            <dd className="text-right numeral">{patch.cpr_mean.toFixed(3)}</dd>
          </>
        )}
        {typeof patch.dop_mean === "number" && (
          <>
            <dt className="text-muted">DOP mean</dt>
            <dd className="text-right numeral">{patch.dop_mean.toFixed(3)}</dd>
          </>
        )}
      </dl>
    </div>
  );
}

export default PatchHoverCard;

import React from "react";
import { Info } from "lucide-react";

interface FigureCardProps {
  figureLabel?: string;
  title: string;
  children: React.ReactNode;
  caption: string;
  whatAmILookingAt?: string;
  provenance?: string;
  className?: string;
  contentClassName?: string;
}

export function FigureCard({
  figureLabel,
  title,
  children,
  caption,
  whatAmILookingAt,
  provenance,
  className = "",
  contentClassName = "",
}: FigureCardProps) {
  return (
    <figure
      className={`overflow-hidden rounded-md border border-line bg-surface-elevated ${className}`}
    >
      <div className="border-b border-line bg-surface/60 px-4 py-3 sm:px-5">
        {figureLabel && (
          <div className="font-mono text-[11px] font-semibold uppercase tracking-widest text-accent">
            {figureLabel}
          </div>
        )}
        <h3 className="mt-0.5 font-display text-base sm:text-lg font-semibold text-ink">
          {title}
        </h3>
      </div>

      <div className={`p-4 sm:p-5 ${contentClassName}`}>{children}</div>

      <figcaption className="space-y-2 border-t border-line bg-surface/40 px-4 py-3 text-xs leading-relaxed text-muted sm:px-5">
        <p className="text-ink/90">{caption}</p>

        {whatAmILookingAt && (
          <div className="flex items-start gap-2 rounded border border-line bg-surface-elevated/80 px-3 py-2 text-xs text-muted">
            <Info
              className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent"
              aria-hidden="true"
            />
            <div>
              <span className="font-semibold text-ink">
                What am I looking at?{" "}
              </span>
              <span>{whatAmILookingAt}</span>
            </div>
          </div>
        )}

        {provenance && (
          <div className="font-mono text-[11px] text-muted">
            Provenance: {provenance}
          </div>
        )}
      </figcaption>
    </figure>
  );
}

export default FigureCard;

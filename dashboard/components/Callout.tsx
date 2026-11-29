import React from "react";
import { AlertTriangle, CheckCircle2, MinusCircle } from "lucide-react";

export type CalloutVariant = "finding" | "caveat" | "negative-result";

interface CalloutProps {
  variant: CalloutVariant;
  title: string;
  children: React.ReactNode;
  provenance?: string;
  className?: string;
}

const VARIANT_CONFIG: Record<
  CalloutVariant,
  {
    wrapper: string;
    badge: string;
    label: string;
    Icon: React.ComponentType<{ className?: string }>;
  }
> = {
  finding: {
    wrapper: "border-line border-l-4 border-l-accent bg-surface",
    badge: "text-accent",
    label: "Key Finding",
    Icon: CheckCircle2,
  },
  caveat: {
    wrapper: "border-line border-l-4 border-l-warning bg-warning-soft",
    badge: "text-warning",
    label: "Methodological Caveat",
    Icon: AlertTriangle,
  },
  "negative-result": {
    wrapper: "border-line border-l-4 border-l-negative bg-negative-soft",
    badge: "text-negative",
    label: "Negative / Null Result",
    Icon: MinusCircle,
  },
};

export function Callout({
  variant,
  title,
  children,
  provenance,
  className = "",
}: CalloutProps) {
  const cfg = VARIANT_CONFIG[variant];
  const Icon = cfg.Icon;

  return (
    <aside
      aria-label={`${cfg.label}: ${title}`}
      className={`rounded-md border p-4 sm:p-5 ${cfg.wrapper} ${className}`}
    >
      <div className={`flex items-center gap-2 text-xs font-semibold uppercase tracking-wider ${cfg.badge}`}>
        <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
        <span>{cfg.label}</span>
      </div>

      <h3 className="mt-1.5 font-display text-lg font-semibold text-ink">
        {title}
      </h3>

      <div className="mt-1.5 text-sm leading-relaxed text-ink/90">
        {children}
      </div>

      {provenance && (
        <div className="mt-3 font-mono text-[11px] text-muted">
          Source: {provenance}
        </div>
      )}
    </aside>
  );
}

export default Callout;

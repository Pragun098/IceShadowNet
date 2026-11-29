import React from "react";
import { withBasePath } from "../lib/basePath";

interface PageIntroProps {
  eyebrow: string;
  title: string;
  whatShows: string;
  takeaway: string;
  provenance?: string;
}

export function PageIntro({
  eyebrow,
  title,
  whatShows,
  takeaway,
  provenance,
}: PageIntroProps) {
  return (
    <header className="mb-8 space-y-4 border-b border-line pb-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-xs font-semibold uppercase tracking-widest text-accent">
          {eyebrow}
        </span>
        <a
          href={withBasePath("/")}
          className="font-mono text-xs text-muted hover:text-accent transition-colors"
        >
          &larr; Back to Overview
        </a>
      </div>

      <h1 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-ink">
        {title}
      </h1>

      <div className="rounded-md border border-line border-l-4 border-l-accent bg-surface p-4 text-sm leading-relaxed space-y-1.5">
        <p className="text-ink">
          <strong className="font-semibold">What this page shows: </strong>
          <span className="text-muted">{whatShows}</span>
        </p>
        <p className="text-ink">
          <strong className="font-semibold text-accent">Takeaway: </strong>
          <span>{takeaway}</span>
        </p>
        {provenance && (
          <div className="pt-1 font-mono text-[11px] text-muted">
            Source of truth: {provenance}
          </div>
        )}
      </div>
    </header>
  );
}

export default PageIntro;

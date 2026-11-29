import React from "react";

interface SectionHeaderProps {
  eyebrow?: string;
  title: string;
  subtitle?: string;
  id?: string;
  className?: string;
}

export function SectionHeader({
  eyebrow,
  title,
  subtitle,
  id,
  className = "",
}: SectionHeaderProps) {
  return (
    <header className={`border-b border-line pb-4 ${className}`}>
      {eyebrow && (
        <p className="font-mono text-xs font-medium uppercase tracking-widest text-accent">
          {eyebrow}
        </p>
      )}
      <h2
        id={id}
        className="mt-1 font-display text-2xl sm:text-3xl font-semibold tracking-tight text-ink"
      >
        {title}
      </h2>
      {subtitle && (
        <p className="mt-2 max-w-3xl text-sm sm:text-base leading-relaxed text-muted">
          {subtitle}
        </p>
      )}
    </header>
  );
}

export default SectionHeader;

import React from "react";
import StatCard from "./StatCard";

interface SpotlightCardProps {
  label: string;
  value: string;
  subValue?: string;
  provenance?: string;
  highlight?: boolean;
  className?: string;
}

export function SpotlightCard({
  label,
  value,
  subValue,
  provenance,
  highlight = false,
  className = "",
}: SpotlightCardProps) {
  return (
    <StatCard
      label={label}
      value={value}
      unitOrNote={subValue}
      provenance={provenance}
      tone={highlight ? "accent" : "default"}
      className={className}
    />
  );
}

export default SpotlightCard;

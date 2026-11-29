import React from "react";
import { withBasePath } from "../lib/basePath";

export type SarChannel = "hh" | "hv" | "vv";

interface PatchSpriteProps {
  patchIdx: number;
  channel?: SarChannel;
  size?: number;
  cols?: number;
  rows?: number;
  perSheet?: number;
  className?: string;
  label?: string;
}

export function PatchSprite({
  patchIdx,
  channel = "hh",
  size = 96,
  cols = 12,
  rows = 12,
  perSheet = 144,
  className = "",
  label,
}: PatchSpriteProps) {
  const safeIdx = Math.max(0, Math.floor(patchIdx));
  const sheetIdx = Math.floor(safeIdx / perSheet);
  const inSheet = safeIdx % perSheet;
  const r = Math.floor(inSheet / cols);
  const c = inSheet % cols;

  const xPct = cols > 1 ? (c / (cols - 1)) * 100 : 0;
  const yPct = rows > 1 ? (r / (rows - 1)) * 100 : 0;
  const url = withBasePath(`/data/patches/sprite_${channel}_${sheetIdx}.webp`);

  return (
    <div
      role="img"
      aria-label={
        label ?? `Patch ${safeIdx} ${channel.toUpperCase()} backscatter tile`
      }
      style={{
        width: `${size}px`,
        height: `${size}px`,
        backgroundImage: `url("${url}")`,
        backgroundRepeat: "no-repeat",
        backgroundSize: `${cols * 100}% ${rows * 100}%`,
        backgroundPosition: `${xPct}% ${yPct}%`,
        imageRendering: "pixelated",
      }}
      className={`shrink-0 rounded border border-line bg-surface ${className}`}
    />
  );
}

export default PatchSprite;

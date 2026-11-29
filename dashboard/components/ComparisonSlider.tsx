"use client";

import React, { useRef, useState } from "react";

interface ComparisonSliderProps {
  beforeImage: string;
  afterImage: string;
  beforeLabel?: string;
  afterLabel?: string;
  className?: string;
}

export function ComparisonSlider({
  beforeImage,
  afterImage,
  beforeLabel = "Before",
  afterLabel = "After",
  className = "",
}: ComparisonSliderProps) {
  const [position, setPosition] = useState(50);
  const containerRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  function updateFromClientX(clientX: number) {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(Math.max(0, Math.min(100, Math.round(pct * 10) / 10)));
  }

  return (
    <div className={`space-y-2 ${className}`}>
      <div
        ref={containerRef}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current) return;
          updateFromClientX(e.clientX);
        }}
        onPointerUp={() => {
          draggingRef.current = false;
        }}
        onPointerCancel={() => {
          draggingRef.current = false;
        }}
        className="relative aspect-square w-full cursor-ew-resize select-none overflow-hidden rounded-md border border-line bg-surface"
      >
        <img
          src={afterImage}
          alt={afterLabel}
          className="h-full w-full object-contain"
          draggable={false}
        />

        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
        >
          <img
            src={beforeImage}
            alt={beforeLabel}
            className="h-full w-full object-contain"
            draggable={false}
          />
        </div>

        {/* Labels with readable dark glass backing so contrast holds in light and dark themes */}
        <span className="pointer-events-none absolute left-2.5 top-2.5 rounded border border-white/20 bg-stone-900/80 px-2 py-0.5 font-mono text-[11px] font-medium text-stone-100">
          {beforeLabel}
        </span>
        <span className="pointer-events-none absolute right-2.5 top-2.5 rounded border border-white/20 bg-stone-900/80 px-2 py-0.5 font-mono text-[11px] font-medium text-stone-100">
          {afterLabel}
        </span>

        {/* Divider line & thumb */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 w-0.5 bg-accent"
          style={{ left: `${position}%` }}
        >
          <div className="absolute left-1/2 top-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-accent bg-surface-elevated font-mono text-[10px] font-bold text-accent shadow">
            &harr;
          </div>
        </div>
      </div>

      {/* Keyboard accessible scrubber */}
      <div className="flex items-center gap-3 text-xs text-muted">
        <span className="shrink-0 font-mono text-[11px]">{beforeLabel}</span>
        <input
          type="range"
          min={0}
          max={100}
          step={1}
          value={position}
          aria-label={`Compare ${beforeLabel} and ${afterLabel}`}
          onChange={(e) => setPosition(Number(e.target.value))}
          className="h-1.5 w-full cursor-pointer accent-[var(--accent)]"
        />
        <span className="shrink-0 font-mono text-[11px]">{afterLabel}</span>
      </div>
    </div>
  );
}

export default ComparisonSlider;

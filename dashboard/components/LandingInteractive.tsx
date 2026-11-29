"use client";

import React, { useEffect, useState } from "react";
import { withBasePath } from "../lib/basePath";
import { FigureCard } from "./FigureCard";

export interface IceMapEntry {
  stripId: number;
  stripRole: string;
  stripRocAuc: number;
  stripPrAuc: number;
  stripPrev: number;
  rowAbsStart: number;
  rowAbsEnd: number;
  widthM: number;
  heightM: number;
  mPerPx: number;
  scalebar250mPct: number;
  valTh: number;
  gtPosPx: number;
  ensProbMax: number;
  ensProbMean: number;
  radarImage: string;
  gtImage: string;
  probImage: string;
  anisotropyRatio: number;
  ensPrAuc: number;
}

export interface PipelineStepData {
  datasetLabel: string;
  nActiveRows: string;
  nStrips: number;
  bufferPx: number;
  multilookWindow: number;
  cprThreshold: number;
  dopThreshold: number;
  minPosPx: number;
  stageRawImage: string;
  stageCprImage: string;
  stageMaskImage: string;
  modelSpecs: Array<{
    name: string;
    paramsLabel: string;
    role: string;
    primaryMetric: string;
  }>;
  iceMap: IceMapEntry;
  iceMaps: Record<"0" | "8" | "15", IceMapEntry>;
}

const SECTIONS = [
  { id: "problem", label: "Problem" },
  { id: "pipeline", label: "Pipeline" },
  { id: "findings", label: "Findings" },
  { id: "limits", label: "Limits" },
  { id: "explore", label: "Explore" },
];

export function StoryProgressNav() {
  const [active, setActive] = useState("problem");

  useEffect(() => {
    const els = SECTIONS.map((s) => document.getElementById(s.id)).filter(
      (el): el is HTMLElement => el !== null
    );
    if (els.length === 0) return;

    const obs = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setActive(entry.target.id);
          }
        }
      },
      { rootMargin: "-25% 0px -60% 0px", threshold: 0.05 }
    );
    for (const el of els) obs.observe(el);
    return () => obs.disconnect();
  }, []);

  return (
    <nav
      aria-label="Page sections"
      className="sticky top-14 z-30 -mx-4 sm:-mx-6 lg:-mx-8 mb-8 border-b border-line bg-canvas/95 px-4 sm:px-6 lg:px-8 py-2 backdrop-blur-sm"
    >
      <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar">
        {SECTIONS.map((sec, idx) => {
          const isCurrent = active === sec.id;
          return (
            <a
              key={sec.id}
              href={`#${sec.id}`}
              className={`inline-flex shrink-0 items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                isCurrent
                  ? "bg-accent text-white"
                  : "border border-line bg-surface-elevated text-muted hover:text-ink"
              }`}
            >
              <span className="font-mono text-[10px] opacity-80">
                0{idx + 1}
              </span>
              <span>{sec.label}</span>
            </a>
          );
        })}
      </div>
    </nav>
  );
}

export function PipelineInteractive({ data }: { data: PipelineStepData }) {
  const [step, setStep] = useState<number>(4);
  const [selectedStrip, setSelectedStrip] = useState<"0" | "8" | "15">("0");
  const [iceLayer, setIceLayer] = useState<"prob" | "gt" | "radar">("prob");

  const activeMap = data.iceMaps?.[selectedStrip] ?? data.iceMap;

  const activeIceSrc =
    iceLayer === "prob"
      ? withBasePath(`/${activeMap.probImage}`)
      : iceLayer === "gt"
      ? withBasePath(`/${activeMap.gtImage}`)
      : withBasePath(`/${activeMap.radarImage}`);

  return (
    <div className="space-y-6">
      {/* Interactive flow bar */}
      <div
        role="tablist"
        aria-label="Four pipeline stages"
        className="grid grid-cols-2 sm:grid-cols-4 gap-2"
      >
        {[
          { num: 1, tag: "RAW RADAR", sub: "HH / HV / VV log10" },
          { num: 2, tag: "LABEL", sub: "CPR > 1.0 & DOP < 0.13" },
          { num: 3, tag: "MODEL", sub: "3 baselines + 3 CNNs" },
          { num: 4, tag: "ICE MAP", sub: "Strip 0 / 8 / 15 (1:1)" },
        ].map((item, idx) => {
          const isSelected = step === item.num;
          return (
            <button
              key={item.num}
              type="button"
              role="tab"
              aria-selected={isSelected}
              onClick={() => setStep(item.num)}
              className={`relative flex flex-col items-start rounded-md border p-3 text-left transition-all ${
                isSelected
                  ? "border-accent bg-surface shadow-sm"
                  : "border-line bg-surface-elevated hover:bg-surface/60"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span
                  className={`font-mono text-[11px] font-semibold tracking-wider ${
                    isSelected ? "text-accent" : "text-muted"
                  }`}
                >
                  STEP 0{item.num}
                </span>
                {idx < 3 && (
                  <span
                    aria-hidden="true"
                    className="hidden sm:inline font-mono text-xs text-muted"
                  >
                    &rarr;
                  </span>
                )}
              </div>
              <div className="mt-1 font-display text-base font-semibold text-ink">
                {item.tag}
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-muted">
                {item.sub}
              </div>
            </button>
          );
        })}
      </div>

      {/* Dynamic Active Step Detail */}
      {step === 1 && (
        <FigureCard
          figureLabel="Pipeline Step 01 · Input Channels"
          title="Calibrated L-band SAR intensities are the sole model inputs"
          caption={`Models ingest strictly three log10-transformed backscatter channels [HH, HV, VV] from Chandrayaan-2 DFSAR L1A SLI (active lines ${data.nActiveRows}), keeping complex phase and polarimetric ratios out of model features.`}
          whatAmILookingAt="Horizontal strip crop rotated for display (along-track azimuth left-to-right). Bright ridges show high backscatter from rough crater ejecta and slopes; dark bands correspond to radar shadow."
          provenance="config.yaml & dashboard/public/data/pipeline_stages/manifest.json"
        >
          <img
            src={withBasePath(`/${data.stageRawImage}`)}
            alt="Raw Chandrayaan-2 DFSAR HH log10 radar backscatter strip"
            width={1600}
            height={363}
            className="w-full h-auto rounded border border-line bg-surface"
          />
        </FigureCard>
      )}

      {step === 2 && (
        <FigureCard
          figureLabel="Pipeline Step 02 · Anti-Circularity Firewall"
          title="Candidate ice proxy labels use CPR and DOP strictly outside model inputs"
          caption={`Using a ${data.multilookWindow}x${data.multilookWindow} complex Stokes multilook window, pixels satisfying CPR > ${data.cprThreshold.toFixed(
            1
          )} and DOP < ${data.dopThreshold.toFixed(
            2
          )} form binary target masks; patches with >= ${
            data.minPosPx
          } such pixels are labeled positive.`}
          whatAmILookingAt="Top: Circular Polarization Ratio (CPR) strip. Bottom: Resulting binary candidate ice signature overlay in cyan. Neither CPR nor DOP is ever fed to any classifier or U-Net."
          provenance="src/preprocessing/data_ops.py & config.yaml"
        >
          <div className="space-y-3">
            <div>
              <div className="mb-1 font-mono text-[11px] text-muted">
                Circular Polarization Ratio (CPR, {data.multilookWindow}x
                {data.multilookWindow} multilooked)
              </div>
              <img
                src={withBasePath(`/${data.stageCprImage}`)}
                alt="Circular Polarization Ratio map"
                width={1600}
                height={363}
                className="w-full h-auto rounded border border-line bg-surface"
              />
            </div>
            <div>
              <div className="mb-1 font-mono text-[11px] text-ice-500">
                Candidate ice signature proxy mask (cyan pixels = CPR &gt;{" "}
                {data.cprThreshold.toFixed(1)} &amp; DOP &lt;{" "}
                {data.dopThreshold.toFixed(2)})
              </div>
              <img
                src={withBasePath(`/${data.stageMaskImage}`)}
                alt="Binary candidate ice proxy signature mask"
                width={2048}
                height={464}
                className="w-full h-auto rounded border border-line bg-surface"
              />
            </div>
          </div>
        </FigureCard>
      )}

      {step === 3 && (
        <FigureCard
          figureLabel="Pipeline Step 03 · Architectures & Parameter Budget"
          title="Increasing parameter count from 3 to 11.2M adds negligible patch discrimination"
          caption="Models range from a 3-feature Logistic Regression on patch channel means to CustomCNN, pixel-wise IceUNet, and 11.2M-parameter ResNet-18. Deep CNNs do not statistically separate from linear baselines under 5-fold strip CV or paired sub-block bootstrap."
          whatAmILookingAt="Four evaluated model families showing exact trainable parameter counts derived from model definitions and their headline test discrimination scores."
          provenance="dashboard/public/data/dataset_summary.json & reports/real/block6_stats.json"
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {data.modelSpecs.map((m) => (
              <div
                key={m.name}
                className="rounded border border-line bg-surface/60 p-3.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-display text-base font-semibold text-ink">
                    {m.name}
                  </span>
                  <span className="rounded bg-surface-elevated px-2 py-0.5 font-mono text-[11px] text-accent border border-line numeral">
                    {m.paramsLabel}
                  </span>
                </div>
                <p className="mt-1 text-xs text-muted">{m.role}</p>
                <div className="mt-2 font-mono text-xs font-medium text-ink numeral">
                  {m.primaryMetric}
                </div>
              </div>
            ))}
          </div>
        </FigureCard>
      )}

      {step === 4 && (
        <FigureCard
          figureLabel={`Pipeline Step 04 · Isotropic 1:1 Physical Strip Map (${
            selectedStrip === "0"
              ? "best-case strip (Strip 0)"
              : `${activeMap.stripRole} (Strip ${activeMap.stripId})`
          })`}
          title={
            selectedStrip === "0"
              ? `Best-case strip (Strip 0, patch ROC ${activeMap.stripRocAuc.toFixed(
                  4
                )}) vs. pooled pixel PR-AUC ${activeMap.ensPrAuc.toFixed(4)}`
              : `Strip ${activeMap.stripId} (${activeMap.stripRole}, patch ROC ${activeMap.stripRocAuc.toFixed(
                  4
                )}) vs. pooled pixel PR-AUC ${activeMap.ensPrAuc.toFixed(4)}`
          }
          caption={`${
            selectedStrip === "0"
              ? "Default view shows the best-case strip (Strip 0); use the Strip 0 / 8 / 15 selector below to inspect the worst-case Strip 8 directly. "
              : ""
          }Frozen 3-seed IceUNet ensemble overlay vs. candidate ice signature (CPR>${data.cprThreshold.toFixed(
            1
          )} & DOP<${data.dopThreshold.toFixed(
            2
          )} proxy) over held-out Test Strip ${activeMap.stripId} (rows ${activeMap.rowAbsStart.toLocaleString(
            "en-US"
          )}–${activeMap.rowAbsEnd.toLocaleString(
            "en-US"
          )}, physical ${activeMap.widthM.toFixed(
            0
          )} m × ${activeMap.heightM.toFixed(
            0
          )} m square; Strip ${activeMap.stripId} patch ROC-AUC = ${activeMap.stripRocAuc.toFixed(
            4
          )}, PR-AUC = ${activeMap.stripPrAuc.toFixed(4)}).`}
          whatAmILookingAt={`Radar range-to-azimuth anisotropy (${activeMap.anisotropyRatio.toFixed(
            1
          )}×) is corrected to true 1:1 physical meters (${activeMap.mPerPx.toFixed(
            2
          )} m/px). Notice IceUNet fires warm terracotta/cyan bands across bright depolarized radar corridors while true candidate-ice proxy signatures occur as sparse isolated cyan points (${
            activeMap.gtPosPx
          } px in window; strip prevalence ${(activeMap.stripPrev * 100).toFixed(
            1
          )}%).`}
          provenance="dashboard/public/data/pipeline_stages/manifest.json & reports/real/block6_stats.json"
        >
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <div className="lg:col-span-7">
              <div className="relative mx-auto max-w-[440px] aspect-square overflow-hidden rounded border border-line bg-surface">
                <img
                  src={activeIceSrc}
                  alt={`Held-out Strip ${activeMap.stripId} physical 1:1 map (${iceLayer} view)`}
                  width={540}
                  height={540}
                  className="h-full w-full object-cover"
                />

                {/* Top-left coordinate badge */}
                <div className="pointer-events-none absolute left-2.5 top-2.5 rounded border border-white/20 bg-stone-900/80 px-2 py-1 font-mono text-[10px] text-stone-100 numeral">
                  Strip {activeMap.stripId} · {activeMap.widthM.toFixed(0)} m
                  &times; {activeMap.heightM.toFixed(0)} m · ROC{" "}
                  {activeMap.stripRocAuc.toFixed(3)}
                </div>

                {/* Bottom-left physical 250 m scale bar computed from mPerPx */}
                <div className="pointer-events-none absolute bottom-2.5 left-2.5 rounded border border-white/20 bg-stone-900/85 px-2.5 py-1.5 text-stone-100">
                  <div
                    style={{
                      width: `${Math.round(activeMap.scalebar250mPct)}%`,
                      minWidth: "72px",
                    }}
                    className="h-1 bg-white"
                  />
                  <div className="mt-1 font-mono text-[10px] numeral">
                    250 m scale ({activeMap.mPerPx.toFixed(2)} m/px · 1:1
                    corrected)
                  </div>
                </div>
              </div>
            </div>

            <div className="lg:col-span-5 space-y-4">
              <div>
                <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
                  Held-out Test Strip (per-strip IceUNet ROC-AUC)
                </div>
                <div className="mt-2 grid grid-cols-3 gap-1.5" role="group" aria-label="Select held-out test strip">
                  {(["0", "8", "15"] as const).map((sid) => {
                    const m = data.iceMaps?.[sid];
                    if (!m) return null;
                    const isSel = selectedStrip === sid;
                    const tag = sid === "0" ? "Best" : sid === "8" ? "Worst" : "Mid";
                    return (
                      <button
                        key={sid}
                        type="button"
                        aria-pressed={isSel}
                        onClick={() => setSelectedStrip(sid)}
                        className={`flex flex-col items-start rounded-md border px-2.5 py-1.5 text-left transition-colors ${
                          isSel
                            ? "border-accent bg-accent text-white"
                            : "border-line bg-surface-elevated text-ink hover:bg-surface"
                        }`}
                      >
                        <span className="text-xs font-semibold">
                          Strip {sid} ({tag})
                        </span>
                        <span
                          className={`font-mono text-[10px] numeral ${
                            isSel ? "text-white/90" : "text-muted"
                          }`}
                        >
                          ROC {m.stripRocAuc.toFixed(4)}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
                  Inspect Overlay Layer
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {[
                    {
                      id: "prob" as const,
                      label: "IceUNet 3-Seed Prob",
                    },
                    {
                      id: "gt" as const,
                      label: "Candidate Ice Proxy GT",
                    },
                    {
                      id: "radar" as const,
                      label: "HH Radar Base",
                    },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setIceLayer(opt.id)}
                      className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                        iceLayer === opt.id
                          ? "border-accent bg-accent text-white"
                          : "border-line bg-surface-elevated text-ink hover:bg-surface"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="rounded-md border border-line bg-surface/60 p-3.5 space-y-2.5 text-xs">
                <div className="font-semibold text-ink">Color Legend</div>
                <div className="flex items-center gap-2.5">
                  <span
                    aria-hidden="true"
                    className="h-3 w-5 shrink-0 rounded-sm bg-ice-500"
                  />
                  <span className="text-muted">
                    <strong className="text-ink">Candidate ice signature</strong>{" "}
                    (CPR &gt; {data.cprThreshold.toFixed(1)} &amp; DOP &lt;{" "}
                    {data.dopThreshold.toFixed(2)} proxy) or high-prob ensemble
                    peak (&ge; {activeMap.valTh.toFixed(2)})
                  </span>
                </div>
                <div className="flex items-center gap-2.5">
                  <span
                    aria-hidden="true"
                    className="h-3 w-5 shrink-0 rounded-sm bg-accent"
                  />
                  <span className="text-muted">
                    Elevated IceUNet probability plume (mean{" "}
                    <span className="font-mono numeral">
                      {activeMap.ensProbMean.toFixed(3)}
                    </span>
                    , max{" "}
                    <span className="font-mono numeral">
                      {activeMap.ensProbMax.toFixed(3)}
                    </span>
                    )
                  </span>
                </div>
                <div className="flex items-center gap-2.5">
                  <span
                    aria-hidden="true"
                    className="h-3 w-5 shrink-0 rounded-sm bg-stone-500"
                  />
                  <span className="text-muted">
                    HH log10 radar intensity (bright = rough backscatter, dark =
                    radar shadow)
                  </span>
                </div>
              </div>

              <dl className="grid grid-cols-2 gap-2 rounded-md border border-line bg-surface/40 p-3 font-mono text-xs">
                <div>
                  <dt className="text-[11px] text-muted">Physical extent</dt>
                  <dd className="mt-0.5 font-semibold text-ink numeral">
                    {activeMap.widthM.toFixed(0)} &times;{" "}
                    {activeMap.heightM.toFixed(0)} m
                  </dd>
                </div>
                <div>
                  <dt className="text-[11px] text-muted">GT proxy pixels</dt>
                  <dd className="mt-0.5 font-semibold text-ice-500 numeral">
                    {activeMap.gtPosPx} px
                  </dd>
                </div>
                <div>
                  <dt className="text-[11px] text-muted">Strip ROC-AUC</dt>
                  <dd className="mt-0.5 font-semibold text-ink numeral">
                    {activeMap.stripRocAuc.toFixed(4)}
                  </dd>
                </div>
                <div>
                  <dt className="text-[11px] text-muted">Strip PR-AUC</dt>
                  <dd className="mt-0.5 font-semibold text-ink numeral">
                    {activeMap.stripPrAuc.toFixed(4)}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </FigureCard>
      )}

      {/* Reduced-motion fallback: static 4-card summary when user prefers reduced motion */}
      <div className="reduced-motion-fallback hidden grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-2">
        <div className="rounded border border-line bg-surface-elevated p-3 text-xs">
          <div className="font-mono text-accent">01 · RAW RADAR</div>
          <p className="mt-1 text-muted">
            Log10 [HH, HV, VV] channels across active lines {data.nActiveRows}.
          </p>
        </div>
        <div className="rounded border border-line bg-surface-elevated p-3 text-xs">
          <div className="font-mono text-accent">02 · PROXY LABEL</div>
          <p className="mt-1 text-muted">
            CPR &gt; {data.cprThreshold.toFixed(1)} &amp; DOP &lt;{" "}
            {data.dopThreshold.toFixed(2)} computed externally; excluded from
            inputs.
          </p>
        </div>
        <div className="rounded border border-line bg-surface-elevated p-3 text-xs">
          <div className="font-mono text-accent">03 · MODELS</div>
          <p className="mt-1 text-muted">
            Linear, CNN, ResNet-18, and IceUNet trained on strip-buffered
            splits.
          </p>
        </div>
        <div className="rounded border border-line bg-surface-elevated p-3 text-xs">
          <div className="font-mono text-accent">04 · ICE MAP</div>
          <p className="mt-1 text-muted">
            1:1 physical overlay shows broad prediction plumes over sparse{" "}
            {data.iceMap.gtPosPx} px candidate-ice clusters.
          </p>
        </div>
      </div>
    </div>
  );
}

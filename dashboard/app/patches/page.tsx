"use client";

import React, { useMemo, useState } from "react";
import {
  getDatasetSummaryData,
  getPatchScoresData,
  getSpriteManifestData,
  PatchRecord,
  fmt,
} from "../../lib/data";
import { PageIntro } from "../../components/PageIntro";
import { PatchSprite, SarChannel } from "../../components/PatchSprite";
import { StatCard } from "../../components/StatCard";

const PAGE_SIZE = 48;

export default function PatchesPage() {
  const data = getPatchScoresData();
  const spriteMeta = getSpriteManifestData();
  const dataset = getDatasetSummaryData();

  const [channel, setChannel] = useState<SarChannel>("hh");
  const [stripFilter, setStripFilter] = useState<string>("all");
  const [subsetFilter, setSubsetFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<string>("patch_idx");
  const [query, setQuery] = useState<string>("");
  const [page, setPage] = useState<number>(1);
  const [selected, setSelected] = useState<PatchRecord>(data.patches[0]);

  const filtered = useMemo(() => {
    const q = query.trim();
    const list = data.patches.filter((p) => {
      if (stripFilter !== "all" && p.strip_id !== Number(stripFilter)) return false;
      if (subsetFilter === "pos" && p.label !== 1) return false;
      if (subsetFilter === "ambig" && !(p.pos_px >= 1 && p.pos_px <= 4)) return false;
      if (subsetFilter === "zero" && p.pos_px !== 0) return false;
      if (q && !String(p.patch_idx).includes(q)) return false;
      return true;
    });

    const sorted = [...list].sort((a, b) => {
      if (sortBy === "patch_idx") return a.patch_idx - b.patch_idx;
      if (sortBy === "pos_px") return b.pos_px - a.pos_px;
      if (sortBy === "cpr_mean") return b.cpr_mean - a.cpr_mean;
      if (sortBy === "dop_mean") return a.dop_mean - b.dop_mean;
      const sa = a.scores[sortBy] ?? 0;
      const sb = b.scores[sortBy] ?? 0;
      return sb - sa;
    });
    return sorted;
  }, [data.patches, stripFilter, subsetFilter, sortBy, query]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const visible = filtered.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  const ambigCount = data.patches.filter((p) => p.pos_px >= 1 && p.pos_px <= 4).length;
  const zeroCount = data.patches.filter((p) => p.pos_px === 0).length;

  return (
    <div className="space-y-8">
      <PageIntro
        eyebrow="TEST PATCH ATLAS"
        title={`Interactive Explorer Across All ${data.metadata.n_patches.toLocaleString("en-US")} Held-Out Patches`}
        whatShows={`Native 64×64 SAR patches packed into ${spriteMeta.n_sheets}×3 lossless-aligned sprite sheets across held-out Strips ${dataset.config.test_strips.join(", ")}, paired with per-patch scores across ${data.metadata.n_runs_scored} frozen runs.`}
        takeaway="Browse positive patches (>=5 candidate-ice pixels), sub-threshold 1–4 px ambiguity patches, and pure zero-pixel negatives side by side across HH, HV, and VV channels."
        provenance="dashboard/public/data/per_patch_scores.json & patches/sprite_manifest.json"
      />

      {/* SUMMARY METRICS */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <StatCard
          label="Frozen Test Patches"
          value={data.metadata.n_patches.toLocaleString("en-US")}
          unitOrNote={`Strips ${dataset.config.test_strips.join(", ")}`}
        />
        <StatCard
          label={`Positives (>=${dataset.config.min_positive_pixels} px)`}
          value={data.metadata.n_pos.toLocaleString("en-US")}
          tone="ice"
        />
        <StatCard
          label="Ambiguity Band (1–4 px)"
          tooltipTerm="Ambiguity Band"
          value={ambigCount.toLocaleString("en-US")}
          tone="warning"
        />
        <StatCard
          label="Clean Zero Negatives"
          value={zeroCount.toLocaleString("en-US")}
        />
      </div>

      {/* CONTROLS */}
      <div className="rounded-md border border-line bg-surface-elevated p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-xs">
        <div>
          <label htmlFor="ch-select" className="block font-mono text-[11px] uppercase text-muted mb-1">
            Radar Channel
          </label>
          <select
            id="ch-select"
            value={channel}
            onChange={(e) => setChannel(e.target.value as SarChannel)}
            className="w-full rounded border border-line bg-surface px-2.5 py-1.5 text-ink"
          >
            <option value="hh">HH (Co-pol H)</option>
            <option value="hv">HV (Cross-pol)</option>
            <option value="vv">VV (Co-pol V)</option>
          </select>
        </div>

        <div>
          <label htmlFor="strip-select" className="block font-mono text-[11px] uppercase text-muted mb-1">
            Held-Out Strip
          </label>
          <select
            id="strip-select"
            value={stripFilter}
            onChange={(e) => {
              setStripFilter(e.target.value);
              setPage(1);
            }}
            className="w-full rounded border border-line bg-surface px-2.5 py-1.5 text-ink"
          >
            <option value="all">All Strips ({dataset.config.test_strips.join(", ")})</option>
            {dataset.config.test_strips.map((sid) => (
              <option key={sid} value={String(sid)}>
                Strip #{sid}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="subset-select" className="block font-mono text-[11px] uppercase text-muted mb-1">
            Label Bracket
          </label>
          <select
            id="subset-select"
            value={subsetFilter}
            onChange={(e) => {
              setSubsetFilter(e.target.value);
              setPage(1);
            }}
            className="w-full rounded border border-line bg-surface px-2.5 py-1.5 text-ink"
          >
            <option value="all">All ({data.metadata.n_patches.toLocaleString("en-US")})</option>
            <option value="pos">Positive (&ge;{dataset.config.min_positive_pixels} px)</option>
            <option value="ambig">Ambiguity Band (1–4 px)</option>
            <option value="zero">Clean Zero (0 px)</option>
          </select>
        </div>

        <div>
          <label htmlFor="sort-select" className="block font-mono text-[11px] uppercase text-muted mb-1">
            Sort Order
          </label>
          <select
            id="sort-select"
            value={sortBy}
            onChange={(e) => {
              setSortBy(e.target.value);
              setPage(1);
            }}
            className="w-full rounded border border-line bg-surface px-2.5 py-1.5 text-ink"
          >
            <option value="patch_idx">Patch Index</option>
            <option value="CustomCNN_seed42">CustomCNN s42 (High first)</option>
            <option value="ResNet_scratch_seed42">ResNet_scratch s42</option>
            <option value="Logistic_Regression">Logistic Regression</option>
            <option value="pos_px">Candidate-Ice Pixel Count</option>
            <option value="cpr_mean">CPR mean</option>
            <option value="dop_mean">DOP mean (Low first)</option>
          </select>
        </div>

        <div>
          <label htmlFor="patch-search" className="block font-mono text-[11px] uppercase text-muted mb-1">
            Find Patch #
          </label>
          <input
            id="patch-search"
            type="text"
            value={query}
            placeholder="e.g. 565"
            onChange={(e) => {
              setQuery(e.target.value);
              setPage(1);
            }}
            className="w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-ink"
          />
        </div>
      </div>

      {/* MAIN GRID + INSPECTOR */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-8 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
            <span className="font-mono numeral">
              Showing {visible.length} of {filtered.length.toLocaleString("en-US")} matching patches (Page{" "}
              {safePage}/{totalPages})
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={safePage <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="rounded border border-line bg-surface-elevated px-2.5 py-1 text-ink disabled:opacity-40"
              >
                Prev
              </button>
              <button
                type="button"
                disabled={safePage >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="rounded border border-line bg-surface-elevated px-2.5 py-1 text-ink disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>

          <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
            {visible.map((p) => {
              const isSelected = selected.patch_idx === p.patch_idx;
              const badgeColor =
                p.label === 1
                  ? "text-ice-500 border-ice-500/40"
                  : p.pos_px >= 1
                  ? "text-warning border-warning/40"
                  : "text-muted border-line";
              return (
                <button
                  key={p.patch_idx}
                  type="button"
                  onClick={() => setSelected(p)}
                  className={`flex flex-col items-center rounded-md border p-1.5 text-left transition-all ${
                    isSelected
                      ? "border-accent bg-surface ring-1 ring-accent"
                      : "border-line bg-surface-elevated hover:bg-surface"
                  }`}
                >
                  <PatchSprite
                    patchIdx={p.patch_idx}
                    channel={channel}
                    size={84}
                    cols={spriteMeta.cols}
                    rows={spriteMeta.rows}
                    perSheet={spriteMeta.per_sheet}
                  />
                  <div className="mt-1.5 flex w-full items-center justify-between font-mono text-[10px] numeral">
                    <span className="font-semibold text-ink">#{p.patch_idx}</span>
                    <span className={`rounded border px-1 ${badgeColor}`}>
                      {p.pos_px}px
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* INSPECTOR PANEL */}
        <aside className="lg:col-span-4 rounded-md border border-line bg-surface-elevated p-4 sm:p-5 space-y-4 sticky top-20">
          <div className="flex items-center justify-between border-b border-line pb-2">
            <div>
              <div className="font-mono text-xs uppercase text-accent">
                Selected Patch Inspector
              </div>
              <h2 className="font-display text-xl font-semibold text-ink numeral">
                Patch #{selected.patch_idx}
              </h2>
            </div>
            <span
              className={`rounded px-2 py-0.5 font-mono text-[11px] font-semibold ${
                selected.label === 1
                  ? "bg-ice-soft text-ice-500"
                  : selected.pos_px >= 1
                  ? "bg-warning-soft text-warning"
                  : "bg-surface text-muted"
              }`}
            >
              {selected.label === 1
                ? "Candidate Ice (1)"
                : selected.pos_px >= 1
                ? `Ambiguous (${selected.pos_px} px)`
                : "Clean Zero (0)"}
            </span>
          </div>

          {/* Side-by-side HH / HV / VV native sprites */}
          <div className="grid grid-cols-3 gap-2">
            {(["hh", "hv", "vv"] as const).map((ch) => (
              <div key={ch} className="text-center">
                <PatchSprite
                  patchIdx={selected.patch_idx}
                  channel={ch}
                  size={88}
                  cols={spriteMeta.cols}
                  rows={spriteMeta.rows}
                  perSheet={spriteMeta.per_sheet}
                  className="mx-auto"
                />
                <div className="mt-1 font-mono text-[10px] uppercase text-muted">
                  {ch}
                </div>
              </div>
            ))}
          </div>

          <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 rounded border border-line bg-surface/60 p-3 font-mono text-xs">
            <dt className="text-muted">Strip / Coords</dt>
            <dd className="text-right text-ink numeral">
              S{selected.strip_id} [{selected.coords[0]}, {selected.coords[1]}]
            </dd>
            <dt className="text-muted">Proxy Ice Pixels</dt>
            <dd className="text-right text-ice-500 font-semibold numeral">
              {selected.pos_px} px ({(selected.ice_frac * 100).toFixed(2)}%)
            </dd>
            <dt className="text-muted">CPR mean</dt>
            <dd className="text-right text-ink numeral">{fmt(selected.cpr_mean, 4)}</dd>
            <dt className="text-muted">DOP mean</dt>
            <dd className="text-right text-ink numeral">{fmt(selected.dop_mean, 4)}</dd>
          </dl>

          <div className="space-y-1.5">
            <div className="font-mono text-[11px] font-semibold uppercase text-muted">
              Frozen Model Probability Scores
            </div>
            <div className="max-h-60 overflow-y-auto divide-y divide-line rounded border border-line bg-canvas px-3 py-1 font-mono text-xs">
              {Object.entries(selected.scores).map(([runKey, prob]) => (
                <div key={runKey} className="flex items-center justify-between py-1.5">
                  <span className="truncate pr-2 text-muted">{runKey}</span>
                  <span className="font-semibold text-ink numeral">
                    {prob.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}

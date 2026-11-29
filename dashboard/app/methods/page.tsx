"use client";

import React from "react";
import {
  getDatasetSummaryData,
  getSegmentationUncertaintyData,
  fmt,
  fmtPct,
} from "../../lib/data";
import { PageIntro } from "../../components/PageIntro";
import { SectionHeader } from "../../components/SectionHeader";
import { StatCard } from "../../components/StatCard";
import { Callout } from "../../components/Callout";
import { DataTable, ColumnDef } from "../../components/DataTable";
import { FigureCard } from "../../components/FigureCard";
import { Tooltip } from "../../components/Tooltip";

interface StripRow {
  strip_id: number;
  split: string;
  row_abs_start: number;
  row_abs_end: number;
  patches: number;
  positives: number;
  ambig_1_4: number;
  zero_neg: number;
  pos_rate: number;
}

interface AblationRow {
  model: string;
  config_name: string;
  in_channels: number;
  roc_auc_mean: number;
  roc_auc_std: number;
  pr_auc_mean: number;
  pr_auc_std: number;
  mcc_mean: number;
}

export default function MethodsPage() {
  const ds = getDatasetSummaryData();
  const seg = getSegmentationUncertaintyData();

  const ablationRows: AblationRow[] = seg.circularity_ablation.ablation_summary;
  const boundaryRows = Object.entries(
    seg.uncertainty_hardened.boundary_breakdown
  ).map(([region, vals]) => ({
    region,
    ...vals,
  }));

  const stripColumns: ColumnDef<StripRow>[] = [
    {
      key: "strip_id",
      label: "Strip",
      sortable: true,
      higherIsBetter: false,
      numericValue: (r) => r.strip_id,
      render: (r) => (
        <span className="font-mono font-semibold text-ink">#{r.strip_id}</span>
      ),
    },
    {
      key: "split",
      label: "Assigned Split",
      render: (r) => {
        const badge =
          r.split === "test"
            ? "bg-accent text-white"
            : r.split === "val"
            ? "bg-warning-soft text-warning border border-warning/40"
            : "bg-surface text-muted border border-line";
        return (
          <span className={`inline-block rounded px-2 py-0.5 font-mono text-[11px] font-semibold uppercase ${badge}`}>
            {r.split}
          </span>
        );
      },
    },
    {
      key: "rows",
      label: "Azimuth Row Range",
      render: (r) => (
        <span className="font-mono text-xs text-muted numeral">
          {r.row_abs_start.toLocaleString("en-US")}–{r.row_abs_end.toLocaleString("en-US")}
        </span>
      ),
    },
    {
      key: "patches",
      label: "Patches",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.patches,
      render: (r) => <span className="text-ink">{r.patches}</span>,
    },
    {
      key: "positives",
      label: `Pos (>=${ds.config.min_positive_pixels} px)`,
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.positives,
      render: (r) => <span className="font-semibold text-ice-500">{r.positives}</span>,
    },
    {
      key: "ambig",
      label: "Ambiguity (1–4 px)",
      align: "right",
      sortable: true,
      higherIsBetter: false,
      tooltipTerm: "Ambiguity Band",
      numericValue: (r) => r.ambig_1_4,
      render: (r) => <span className="text-warning">{r.ambig_1_4}</span>,
    },
    {
      key: "zero_neg",
      label: "Zero Neg (0 px)",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.zero_neg,
      render: (r) => <span className="text-muted">{r.zero_neg}</span>,
    },
    {
      key: "pos_rate",
      label: "Pos Rate",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.pos_rate,
      render: (r) => <span className="text-ink">{fmtPct(r.pos_rate, 1)}</span>,
    },
  ];

  const ablationColumns: ColumnDef<AblationRow>[] = [
    {
      key: "model",
      label: "Architecture",
      render: (r) => <span className="font-semibold text-ink">{r.model}</span>,
    },
    {
      key: "config",
      label: "Input Channels",
      render: (r) => <span className="text-ink">{r.config_name}</span>,
    },
    {
      key: "ch",
      label: "Ch",
      align: "right",
      numericValue: (r) => r.in_channels,
      render: (r) => <span className="text-muted">{r.in_channels}</span>,
    },
    {
      key: "roc",
      label: "Test ROC-AUC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.roc_auc_mean,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-ink"}>
          {fmt(r.roc_auc_mean, 4)} &plusmn; {fmt(r.roc_auc_std, 4)}
        </span>
      ),
    },
    {
      key: "pr",
      label: "Test PR-AUC",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.pr_auc_mean,
      render: (r, isBest) => (
        <span className={isBest ? "font-bold text-accent" : "text-ink"}>
          {fmt(r.pr_auc_mean, 4)} &plusmn; {fmt(r.pr_auc_std, 4)}
        </span>
      ),
    },
    {
      key: "mcc",
      label: "MCC mean",
      align: "right",
      sortable: true,
      higherIsBetter: true,
      numericValue: (r) => r.mcc_mean,
      render: (r) => <span className="text-muted">{fmt(r.mcc_mean, 4)}</span>,
    },
  ];

  return (
    <div className="space-y-10">
      <PageIntro
        eyebrow="METHODS & SPLIT FIREWALL"
        title="Deterministic Strip Buffering, Anti-Circularity, and Ambiguity Mechanics"
        whatShows="Exact spatial splitting rules across 20 along-track strips, the strict boundary separating radar intensity inputs from polarimetric proxy targets, and channel-ablation diagnostics."
        takeaway="Without 256 px guard buffers, adjacent overlapping patches share identical ground texture; without excluding CPR and DOP from inputs, models degenerate into circular threshold recovery."
        provenance="config.yaml, data/processed_real/split_manifest.json, reports/real/circularity_ablation.json"
      />

      {/* TOP STATS */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Active SAR Rows"
          value={`${(ds.config.active_rows[1] - ds.config.active_rows[0]).toLocaleString("en-US")}`}
          unitOrNote={`Lines ${ds.config.active_rows[0].toLocaleString("en-US")}–${ds.config.active_rows[1].toLocaleString("en-US")} along single quad-pol SLI swath.`}
          provenance="config.yaml"
        />
        <StatCard
          label="Guard Buffer"
          tooltipTerm="Strip"
          value={`${ds.config.buffer_pixels} px`}
          unitOrNote={`${ds.config.buffer_pixels / ds.config.patch_size}× patch width carved out between strips (${ds.config.stride} px extraction stride).`}
          provenance="config.yaml"
          tone="accent"
        />
        <StatCard
          label="Total Patches"
          value={ds.total.patches.toLocaleString("en-US")}
          unitOrNote={`Train ${ds.counts.train.patches.toLocaleString("en-US")} · Val ${ds.counts.val.patches.toLocaleString("en-US")} · Test ${ds.counts.test.patches.toLocaleString("en-US")}`}
          provenance="split_manifest.json"
        />
        <StatCard
          label="Test Ambiguity Band"
          tooltipTerm="Ambiguity Band"
          value={`${ds.counts.test.ambig_1_4} (${fmt(ds.counts.test.ambig_pct_total, 1)}%)`}
          unitOrNote={`Test patches containing 1–4 candidate-ice pixels below the >=${ds.config.min_positive_pixels} px cutoff.`}
          provenance="split_manifest.json"
          tone="warning"
        />
      </div>

      {/* ANTI-CIRCULARITY FIREWALL */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="01 · ANTI-CIRCULARITY FIREWALL"
          title="Complete mathematical separation of inputs vs. target proxy definitions"
          subtitle="Polarimetric ratios used to label pixels are blocked from entering neural networks."
        />

        <FigureCard
          figureLabel="Methods Schematic · Strict Input/Target Separation"
          title="Models observe strictly [HH, HV, VV] log10 intensities; labels rely on CPR & DOP"
          caption="Complex quad-pol SLC channels flow down two non-intersecting branches. Cross-channel depolarization (HV) supplies the dominant valid backscatter cue."
          whatAmILookingAt="Left branch: scalar backscatter intensities fed into CNNs/baselines. Right branch: 7x7 complex Stokes multilooking computing CPR and DOP strictly for binary supervision."
          provenance="src/preprocessing/data_ops.py & circularity_ablation.json"
        >
          <div className="grid grid-cols-1 md:grid-cols-11 gap-3 items-stretch text-xs">
            <div className="md:col-span-4 rounded-md border border-line bg-surface p-4 space-y-2">
              <div className="font-mono text-[11px] font-semibold uppercase text-good">
                Allowed Model Input Branch
              </div>
              <div className="font-display text-base font-semibold text-ink">
                Raw Intensity [HH, HV, VV]
              </div>
              <p className="text-muted leading-relaxed">
                Scalar log10(|S|² + &epsilon;) intensities per 64&times;64 patch, standardized per channel on-the-fly.
              </p>
              <div className="font-mono text-[11px] text-ink">
                No phase &middot; No ratios &middot; No CPR/DOP
              </div>
            </div>

            <div className="md:col-span-3 flex flex-col items-center justify-center rounded-md border-2 border-dashed border-negative/60 bg-negative-soft p-3 text-center">
              <div className="font-mono text-xs font-bold uppercase text-negative">
                STRICT FIREWALL
              </div>
              <p className="mt-1 text-[11px] text-muted">
                Zero feature leakage between branches
              </p>
            </div>

            <div className="md:col-span-4 rounded-md border border-ice-500/40 bg-ice-soft p-4 space-y-2">
              <div className="font-mono text-[11px] font-semibold uppercase text-ice-500">
                Supervision Proxy Branch
              </div>
              <div className="font-display text-base font-semibold text-ink">
                Candidate Ice Proxy Mask
              </div>
              <p className="text-muted leading-relaxed">
                <Tooltip term="CPR" /> &gt; {ds.config.cpr_threshold.toFixed(1)} &amp;{" "}
                <Tooltip term="DOP" /> &lt; {ds.config.dop_threshold.toFixed(2)} computed via{" "}
                {ds.config.multilook_window}&times;{ds.config.multilook_window} Stokes matrix. Patch = 1 iff &ge;{" "}
                {ds.config.min_positive_pixels} px.
              </p>
            </div>
          </div>
        </FigureCard>

        <DataTable
          rows={ablationRows}
          columns={ablationColumns}
          rowKey={(r) => `${r.model}_${r.config_name}`}
          initialSortKey="roc"
          caption="3-seed input-channel ablation proving cross-pol HV carries critical contrast relative to co-pol HH alone."
        />
      </section>

      {/* AMBIGUITY BAND & BOUNDARY DIAGNOSTICS */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="02 · AMBIGUITY BAND MECHANICS"
          title="Why 1–4 candidate-ice pixels create an unlearnable boundary cliff"
          subtitle="Any patch with 1–4 positive proxy pixels is labeled 0 cleanly by rule—yet models perceive almost identical sub-threshold radar signatures."
        />

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {["train", "val", "test"].map((sp) => {
            const c = ds.counts[sp as keyof typeof ds.counts];
            return (
              <div key={sp} className="rounded-md border border-line bg-surface-elevated p-4 space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold uppercase text-accent">
                    {sp} split
                  </span>
                  <span className="font-mono text-muted numeral">
                    N = {c.patches.toLocaleString("en-US")}
                  </span>
                </div>
                <div className="space-y-1.5">
                  <div className="flex justify-between">
                    <span className="text-muted">Clean Zero (0 px)</span>
                    <span className="font-mono text-ink numeral">{c.zero_neg.toLocaleString("en-US")}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-warning font-medium">Ambiguity Band (1–4 px)</span>
                    <span className="font-mono text-warning font-semibold numeral">
                      {c.ambig_1_4.toLocaleString("en-US")} ({fmt(c.ambig_pct_total, 1)}%)
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-ice-500 font-medium">Positive (&ge;{ds.config.min_positive_pixels} px)</span>
                    <span className="font-mono text-ice-500 font-semibold numeral">
                      {c.positives.toLocaleString("en-US")} ({fmtPct(c.prevalence, 1)})
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        <Callout
          variant="caveat"
          title="Boundary probability & uncertainty spike right around positive rings"
          provenance="reports/real/uncertainty_hardened.json §boundary_breakdown"
        >
          Across {boundaryRows.map((b) => `${b.region}: mean p=${fmt(b.mc_mean_p, 3)} (entropy ${fmt(b.mc_entropy, 3)}, ${b.n_px.toLocaleString("en-US")} px)`).join(" · ")}. Notice 1–2 px rings around candidate-ice cores maintain nearly the same predicted probability as positive interiors, inflating pixel false-positive counts.
        </Callout>
      </section>

      {/* FULL 20-STRIP TABLE */}
      <section className="space-y-4">
        <SectionHeader
          eyebrow="03 · COMPLETE 20-STRIP MANIFEST"
          title="Every along-track partition audited in split_manifest.json"
          subtitle="Sort any column to verify prevalence consistency and strip-level ambiguity proportions across Train (14 strips), Val (3 strips), and Held-out Test (3 strips)."
        />
        <DataTable
          rows={ds.strips}
          columns={stripColumns}
          rowKey={(r) => String(r.strip_id)}
          initialSortKey="strip_id"
          initialSortDir="asc"
          highlightBest={false}
          caption={`Total dataset: ${ds.total.patches.toLocaleString("en-US")} patches (${ds.total.positives.toLocaleString("en-US")} positives, ${fmtPct(ds.total.prevalence, 2)} prevalence).`}
        />
      </section>
    </div>
  );
}

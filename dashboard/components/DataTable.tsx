"use client";

import React, { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react";
import Tooltip from "./Tooltip";

export interface ColumnDef<T> {
  key: string;
  label: string;
  align?: "left" | "right";
  sortable?: boolean;
  tooltipTerm?: string;
  higherIsBetter?: boolean;
  numericValue?: (row: T) => number | null | undefined;
  render: (row: T, isBest: boolean) => React.ReactNode;
  headerClassName?: string;
  cellClassName?: string;
}

interface DataTableProps<T> {
  rows: T[];
  columns: ColumnDef<T>[];
  rowKey: (row: T, index: number) => string;
  caption?: string;
  highlightBest?: boolean;
  initialSortKey?: string;
  initialSortDir?: "asc" | "desc";
  emptyText?: string;
  className?: string;
}

export function DataTable<T extends object>({
  rows,
  columns,
  rowKey,
  caption,
  highlightBest = true,
  initialSortKey,
  initialSortDir = "desc",
  emptyText = "No rows available.",
  className = "",
}: DataTableProps<T>) {
  const [sortKey, setSortKey] = useState<string | null>(initialSortKey ?? null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">(initialSortDir);

  const bestValues = useMemo(() => {
    const map: Record<string, number | null> = {};
    if (!highlightBest || rows.length === 0) return map;

    for (const col of columns) {
      if (!col.numericValue || col.higherIsBetter === undefined) {
        map[col.key] = null;
        continue;
      }
      const vals = rows
        .map((r) => col.numericValue!(r))
        .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
      if (vals.length === 0) {
        map[col.key] = null;
      } else {
        map[col.key] = col.higherIsBetter ? Math.max(...vals) : Math.min(...vals);
      }
    }
    return map;
  }, [rows, columns, highlightBest]);

  const sortedRows = useMemo(() => {
    if (!sortKey) return rows;
    const col = columns.find((c) => c.key === sortKey);
    if (!col || !col.sortable || !col.numericValue) return rows;

    const getVal = col.numericValue;
    return [...rows].sort((a, b) => {
      const av = getVal(a);
      const bv = getVal(b);
      const aOk = typeof av === "number" && Number.isFinite(av);
      const bOk = typeof bv === "number" && Number.isFinite(bv);
      if (!aOk && !bOk) return 0;
      if (!aOk) return 1;
      if (!bOk) return -1;
      return sortDir === "asc" ? (av as number) - (bv as number) : (bv as number) - (av as number);
    });
  }, [rows, columns, sortKey, sortDir]);

  function toggleSort(col: ColumnDef<T>) {
    if (!col.sortable) return;
    if (sortKey === col.key) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(col.key);
      setSortDir(col.higherIsBetter === false ? "asc" : "desc");
    }
  }

  return (
    <div
      className={`overflow-hidden rounded-md border border-line bg-surface-elevated ${className}`}
    >
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-sm">
          {caption && (
            <caption className="border-b border-line bg-surface/50 px-4 py-2.5 text-left text-xs text-muted">
              {caption}
            </caption>
          )}
          <thead>
            <tr className="border-b border-line bg-surface text-xs font-semibold uppercase tracking-wider text-muted">
              {columns.map((col) => {
                const isSorted = sortKey === col.key;
                const alignClass =
                  col.align === "right" ? "text-right" : "text-left";
                const ariaSort: "ascending" | "descending" | "none" | undefined =
                  col.sortable
                    ? isSorted
                      ? sortDir === "asc"
                        ? "ascending"
                        : "descending"
                      : "none"
                    : undefined;

                return (
                  <th
                    key={col.key}
                    scope="col"
                    aria-sort={ariaSort}
                    className={`whitespace-nowrap px-4 py-3 ${alignClass} ${col.headerClassName ?? ""}`}
                  >
                    {col.sortable && col.numericValue ? (
                      <button
                        type="button"
                        onClick={() => toggleSort(col)}
                        className={`inline-flex items-center gap-1 font-semibold uppercase tracking-wider transition-colors hover:text-ink ${
                          isSorted ? "text-accent" : "text-muted"
                        }`}
                      >
                        <span>{col.label}</span>
                        {isSorted ? (
                          sortDir === "asc" ? (
                            <ArrowUp className="h-3 w-3" aria-hidden="true" />
                          ) : (
                            <ArrowDown className="h-3 w-3" aria-hidden="true" />
                          )
                        ) : (
                          <ArrowUpDown
                            className="h-3 w-3 opacity-60"
                            aria-hidden="true"
                          />
                        )}
                      </button>
                    ) : (
                      <span className="inline-flex items-center">
                        {col.label}
                      </span>
                    )}
                    {col.tooltipTerm && <Tooltip term={col.tooltipTerm} />}
                  </th>
                );
              })}
            </tr>
          </thead>

          <tbody className="divide-y divide-line">
            {sortedRows.length === 0 ? (
              <tr>
                <td
                  colSpan={columns.length}
                  className="px-4 py-8 text-center text-sm text-muted"
                >
                  {emptyText}
                </td>
              </tr>
            ) : (
              sortedRows.map((row, idx) => (
                <tr
                  key={rowKey(row, idx)}
                  className="transition-colors hover:bg-surface/50"
                >
                  {columns.map((col) => {
                    const best = bestValues[col.key];
                    const val = col.numericValue ? col.numericValue(row) : null;
                    const isBest =
                      typeof best === "number" &&
                      typeof val === "number" &&
                      Number.isFinite(val) &&
                      Math.abs(val - best) <= 1e-9;

                    return (
                      <td
                        key={col.key}
                        className={`whitespace-nowrap px-4 py-2.5 ${
                          col.align === "right" ? "text-right numeral" : "text-left"
                        } ${col.cellClassName ?? ""}`}
                      >
                        {col.render(row, isBest)}
                      </td>
                    );
                  })}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default DataTable;

"use client";

import React, { useEffect, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import { ChevronDown, FileText, Menu, X } from "lucide-react";
import { ThemeToggle } from "./ThemeToggle";
import { withBasePath } from "../lib/basePath";

const PRIMARY_LINKS = [
  { href: "/", label: "Overview" },
  { href: "/results/", label: "Results" },
  { href: "/segmentation/", label: "Segmentation" },
  { href: "/pipeline/", label: "Pipeline" },
];

const EXPLORE_LINKS = [
  {
    href: "/patches/",
    label: "Patch Atlas",
    desc: "Browse all 2,018 frozen test patches",
  },
  {
    href: "/failure-cases/",
    label: "Failure Cases",
    desc: "Grad-CAM & circularity boundary errors",
  },
  {
    href: "/methods/",
    label: "Methods & Splits",
    desc: "Strip buffer design & ambiguity band",
  },
  {
    href: "/training/",
    label: "Training & Oracle",
    desc: "Convergence & phase diagnostic curves",
  },
  {
    href: "/untrained-vs-trained/",
    label: "Untrained vs Trained",
    desc: "Visual attribution shift across epochs",
  },
];

function normalizePath(path: string): string {
  const clean = path.replace(/^\/IceShadowNet\/dashboard/, "") || "/";
  return clean.endsWith("/") ? clean : `${clean}/`;
}

export function Navbar() {
  const rawPathname = usePathname() || "/";
  const pathname = normalizePath(rawPathname);

  const [exploreOpen, setExploreOpen] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  const isExploreActive = EXPLORE_LINKS.some(
    (item) => pathname === normalizePath(item.href)
  );

  useEffect(() => {
    setExploreOpen(false);
    setMobileOpen(false);
  }, [rawPathname]);

  useEffect(() => {
    if (!exploreOpen && !mobileOpen) return;

    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setExploreOpen(false);
        setMobileOpen(false);
      }
    }

    function handleClickOutside(e: MouseEvent) {
      if (
        dropdownRef.current &&
        !dropdownRef.current.contains(e.target as Node)
      ) {
        setExploreOpen(false);
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handleClickOutside);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handleClickOutside);
    };
  }, [exploreOpen, mobileOpen]);

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-canvas/95 backdrop-blur-sm">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
        <a
          href={withBasePath("/")}
          className="flex shrink-0 items-center gap-2.5 text-ink hover:text-accent transition-colors"
        >
          <span
            aria-hidden="true"
            className="inline-flex h-7 w-7 items-center justify-center rounded border border-ice-500/40 bg-ice-soft font-mono text-xs font-bold text-ice-500"
          >
            IS
          </span>
          <span className="font-display text-lg font-semibold tracking-tight">
            IceShadowNet
          </span>
        </a>

        {/* Desktop navigation: max 5 top-level items */}
        <nav
          aria-label="Primary navigation"
          className="hidden md:flex items-center gap-1"
        >
          {PRIMARY_LINKS.map((item) => {
            const active = pathname === normalizePath(item.href);
            return (
              <a
                key={item.href}
                href={withBasePath(item.href)}
                aria-current={active ? "page" : undefined}
                className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                  active
                    ? "bg-surface text-accent"
                    : "text-muted hover:bg-surface/70 hover:text-ink"
                }`}
              >
                {item.label}
              </a>
            );
          })}

          <div ref={dropdownRef} className="relative">
            <button
              type="button"
              aria-expanded={exploreOpen}
              aria-haspopup="menu"
              onClick={() => setExploreOpen((prev) => !prev)}
              className={`inline-flex items-center gap-1 rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                isExploreActive || exploreOpen
                  ? "bg-surface text-accent"
                  : "text-muted hover:bg-surface/70 hover:text-ink"
              }`}
            >
              <span>Explore</span>
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform ${
                  exploreOpen ? "rotate-180" : ""
                }`}
                aria-hidden="true"
              />
            </button>

            {exploreOpen && (
              <div
                role="menu"
                aria-label="Explore deep views"
                className="absolute right-0 mt-1.5 w-64 rounded-md border border-line bg-surface-elevated p-1.5 shadow-lg"
              >
                {EXPLORE_LINKS.map((item) => {
                  const active = pathname === normalizePath(item.href);
                  return (
                    <a
                      key={item.href}
                      role="menuitem"
                      href={withBasePath(item.href)}
                      onClick={() => setExploreOpen(false)}
                      className={`block rounded px-3 py-2 text-left transition-colors ${
                        active
                          ? "bg-surface text-accent"
                          : "text-ink hover:bg-surface/70"
                      }`}
                    >
                      <div className="text-sm font-medium">{item.label}</div>
                      <div className="text-xs text-muted">{item.desc}</div>
                    </a>
                  );
                })}
              </div>
            )}
          </div>
        </nav>

        {/* Right utilities */}
        <div className="flex shrink-0 items-center gap-2">
          <a
            href="/IceShadowNet/"
            className="hidden sm:inline-flex items-center gap-1.5 rounded-md border border-line bg-surface-elevated px-2.5 py-1.5 text-xs font-medium text-ink transition-colors hover:border-accent hover:text-accent"
          >
            <FileText className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Paper</span>
          </a>

          <ThemeToggle />

          <button
            type="button"
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((prev) => !prev)}
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-line bg-surface-elevated text-ink md:hidden"
          >
            {mobileOpen ? (
              <X className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Menu className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Mobile menu drawer */}
      {mobileOpen && (
        <nav
          aria-label="Mobile navigation"
          className="border-t border-line bg-surface px-4 py-3 md:hidden"
        >
          <div className="space-y-1">
            {PRIMARY_LINKS.map((item) => {
              const active = pathname === normalizePath(item.href);
              return (
                <a
                  key={item.href}
                  href={withBasePath(item.href)}
                  aria-current={active ? "page" : undefined}
                  onClick={() => setMobileOpen(false)}
                  className={`block rounded-md px-3 py-2 text-sm font-medium ${
                    active ? "bg-surface-elevated text-accent" : "text-ink"
                  }`}
                >
                  {item.label}
                </a>
              );
            })}
          </div>

          <div className="mt-3 border-t border-line pt-3">
            <div className="px-3 pb-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-muted">
              Explore
            </div>
            <div className="space-y-1">
              {EXPLORE_LINKS.map((item) => {
                const active = pathname === normalizePath(item.href);
                return (
                  <a
                    key={item.href}
                    href={withBasePath(item.href)}
                    aria-current={active ? "page" : undefined}
                    onClick={() => setMobileOpen(false)}
                    className={`block rounded-md px-3 py-2 text-sm ${
                      active
                        ? "bg-surface-elevated font-medium text-accent"
                        : "text-ink/90"
                    }`}
                  >
                    {item.label}
                  </a>
                );
              })}
            </div>
          </div>

          <div className="mt-3 border-t border-line pt-3">
            <a
              href="/IceShadowNet/"
              className="flex items-center gap-2 rounded-md border border-line bg-surface-elevated px-3 py-2 text-sm font-medium text-ink"
            >
              <FileText className="h-4 w-4 text-accent" aria-hidden="true" />
              <span>Read Technical Paper</span>
            </a>
          </div>
        </nav>
      )}
    </header>
  );
}

export default Navbar;

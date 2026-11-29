import React from 'react';

export function Footer() {
  return (
    <footer className="border-t border-line bg-surface py-8 text-xs text-muted mt-12">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div className="space-y-1.5">
          <p className="font-serif font-semibold text-sm text-ink">
            IceShadowNet · Chandrayaan-2 DFSAR L-Band Benchmark
          </p>
          <p className="text-muted">
            Nishit Patel, Pragun Lal Shrestha, Pranav Adhikari, Sameera Simha J, Unique Bhakta Shrestha · School of Computer Science and Engineering, RV University, Bengaluru
          </p>
          <p className="text-[11px] font-mono text-muted">
            Proxy signatures (CPR &gt; 1.0 &amp; DOP &lt; 0.13) · Single strip, along-track held-out generalization · Release{' '}
            <code className="px-1 py-0.5 rounded bg-surface-alt text-ink">v1.0-endsem</code>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
          <a
            href="/IceShadowNet/"
            className="px-3 py-1.5 rounded-md border border-line bg-surface-elevated hover:border-accent text-ink transition-colors"
          >
            Research Paper ↗
          </a>
          <a
            href="https://github.com/nish-debug15/IceShadowNet"
            target="_blank"
            rel="noopener noreferrer"
            className="px-3 py-1.5 rounded-md border border-line bg-surface-elevated hover:border-accent text-ink transition-colors"
          >
            GitHub Repo ↗
          </a>
        </div>
      </div>
    </footer>
  );
}

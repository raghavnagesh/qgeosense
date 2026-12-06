"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BarChart3, Database, Globe2, LayoutDashboard, Map as MapIcon, Waves } from "lucide-react";
import { useDS } from "./DataSource";
import { Badge } from "./ui";

const NAV = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/map", label: "Risk Map", icon: MapIcon },
  { href: "/models", label: "Models", icon: BarChart3 },
  { href: "/evaluation", label: "Evaluation", icon: Activity },
  { href: "/data", label: "Data & Provenance", icon: Database },
];

export function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const { dsId, setDsId, hasReal, dataset } = useDS();
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col bg-ink-900 text-slate-300 md:flex">
        <div className="flex items-center gap-2.5 px-6 py-6">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-500/20 ring-1 ring-brand-400/40">
            <Waves className="h-5 w-5 text-brand-400" />
          </div>
          <div>
            <div className="text-base font-bold leading-tight text-white">QGeoSense</div>
            <div className="text-[11px] leading-tight text-slate-400">Flood-risk intelligence</div>
          </div>
        </div>
        <nav className="flex-1 space-y-1 px-3">
          {NAV.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? path === "/" : path.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                  active ? "bg-white/10 text-white" : "text-slate-400 hover:bg-white/5 hover:text-slate-100"
                }`}
              >
                <Icon className={`h-4 w-4 ${active ? "text-brand-400" : ""}`} />
                {label}
              </Link>
            );
          })}
        </nav>
        <div className="px-6 pb-6 text-[11px] leading-relaxed text-slate-500">
          RVCE &middot; CISSS CoE
          <br />
          Quantum-enhanced spatio-temporal flood risk prediction
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white/85 px-5 py-3 backdrop-blur md:px-8">
          <div className="flex items-center gap-2 md:hidden">
            <Waves className="h-5 w-5 text-brand-600" />
            <span className="font-bold">QGeoSense</span>
          </div>
          <nav className="flex gap-1 md:hidden">
            {NAV.map(({ href, label }) => (
              <Link key={href} href={href} className={`rounded-md px-2 py-1 text-xs ${path === href ? "bg-slate-900 text-white" : "text-slate-600"}`}>
                {label.split(" ")[0]}
              </Link>
            ))}
          </nav>
          <div className="hidden items-center gap-2 text-xs text-slate-500 md:flex">
            <Globe2 className="h-4 w-4" />
            {dataset ? <span className="max-w-md truncate">{dataset.title}</span> : <span>Loading dataset…</span>}
          </div>
          <div className="flex items-center gap-3">
            {dsId === "real" ? <Badge tone="green">REAL DATA</Badge> : <Badge tone="amber">SYNTHETIC DATA</Badge>}
            <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-medium">
              <button onClick={() => setDsId("synthetic")} className={`rounded-md px-3 py-1.5 ${dsId === "synthetic" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"}`}>
                Synthetic
              </button>
              <button
                disabled={!hasReal}
                title={hasReal ? "" : "Run scripts/download_real_data.py first"}
                onClick={() => setDsId("real")}
                className={`rounded-md px-3 py-1.5 ${dsId === "real" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"} ${!hasReal ? "cursor-not-allowed opacity-40" : ""}`}
              >
                Real
              </button>
            </div>
          </div>
        </header>
        <main className="mx-auto w-full max-w-7xl flex-1 px-5 py-8 md:px-8">{children}</main>
        <footer className="border-t border-slate-200 px-8 py-4 text-center text-xs text-slate-400">
          QGeoSense &middot; Summer Internship Review &middot; Weather data (when present) by Open-Meteo.com, Copernicus, NASA POWER
        </footer>
      </div>
    </div>
  );
}

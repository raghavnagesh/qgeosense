"use client";
import Link from "next/link";
import { ArrowRight, Atom, Database, GitBranch, Layers, Map as MapIcon, Network, Timer } from "lucide-react";
import { useDS } from "@/components/DataSource";
import { Badge, Card, Stat } from "@/components/ui";
import { fmt } from "@/lib/colors";

const STEPS = [
  { icon: Database, title: "Collect", text: "Rainfall, soil moisture, river flow, elevation on a spatial grid." },
  { icon: Timer, title: "Window", text: "Sliding 14-day sequences with a strict chronological split." },
  { icon: Network, title: "Encode", text: "GRU for time, graph convolution for neighbouring cells." },
  { icon: Atom, title: "Predict", text: "Classical head vs. a 4-qubit variational circuit." },
  { icon: Layers, title: "Evaluate", text: "ROC/PR-AUC, Brier, validation-chosen threshold." },
];

export default function Overview() {
  const { dataset, models, dsId, hasReal } = useDS();
  const list = models?.datasets[dsId] ?? [];
  const best = [...list].sort((a, b) => (b.test.roc_auc ?? 0) - (a.test.roc_auc ?? 0))[0];
  const hq = list.find((m) => m.key === "hqst");
  const hqq = list.find((m) => m.key === "hqst_quantum");
  const delta = hq?.test.roc_auc != null && hqq?.test.roc_auc != null ? hqq.test.roc_auc - hq.test.roc_auc : null;

  return (
    <div className="space-y-8">
      <section className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-ink-900 via-ink-800 to-cyan-900 px-8 py-12 text-white shadow-card">
        <div className="absolute -right-16 -top-16 h-72 w-72 rounded-full bg-brand-500/20 blur-3xl" />
        <div className="relative max-w-3xl">
          <Badge tone="cyan">Summer Internship · RVCE · CISSS CoE</Badge>
          <h1 className="mt-4 text-4xl font-extrabold tracking-tight">QGeoSense</h1>
          <p className="mt-3 text-lg text-slate-200">
            Quantum-enhanced spatio-temporal flood-risk prediction. A fair benchmark of GRU, graph neural networks and a 4-qubit variational head against classical baselines.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link href="/map" className="inline-flex items-center gap-2 rounded-xl bg-white px-4 py-2.5 text-sm font-semibold text-slate-900 hover:bg-slate-100">
              <MapIcon className="h-4 w-4" /> Open the risk map
            </Link>
            <Link href="/data" className="inline-flex items-center gap-2 rounded-xl bg-white/10 px-4 py-2.5 text-sm font-semibold text-white ring-1 ring-white/25 hover:bg-white/15">
              <Database className="h-4 w-4" /> See the data sources
            </Link>
          </div>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Dataset" value={dataset ? `${dataset.rows}×${dataset.cols}` : "…"} hint={dataset ? `${dataset.nDays} days · ${(dataset.labelRate * 100).toFixed(0)}% flagged cell-days` : ""} />
        <Stat label="Models benchmarked" value={list.length || "–"} hint="RF, XGBoost, GRU, GNN, HQST, HQST-Q" />
        <Stat label="Best ROC-AUC" value={best ? fmt(best.test.roc_auc, 3) : "–"} hint={best?.name} accent="text-brand-700" />
        <Stat
          label="Quantum Δ ROC-AUC"
          value={delta == null ? "–" : (delta > 0 ? "+" : "") + delta.toFixed(3)}
          hint="HQST-Quantum minus HQST"
          accent={delta == null ? undefined : Math.abs(delta) < 0.01 ? "text-amber-600" : delta > 0 ? "text-emerald-600" : "text-rose-600"}
        />
      </section>

      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">Pipeline</h2>
        <div className="grid gap-3 md:grid-cols-5">
          {STEPS.map((s, i) => (
            <Card key={s.title} className="p-4">
              <div className="flex items-center gap-2">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-50 text-brand-700"><s.icon className="h-4 w-4" /></span>
                <span className="text-xs text-slate-400">0{i + 1}</span>
              </div>
              <div className="mt-3 text-sm font-semibold text-slate-900">{s.title}</div>
              <p className="mt-1 text-xs leading-relaxed text-slate-500">{s.text}</p>
            </Card>
          ))}
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <Card className="p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900"><GitBranch className="h-4 w-4 text-brand-600" /> Key finding</div>
          <p className="mt-3 text-sm leading-relaxed text-slate-600">
            {delta == null
              ? "Train the models to see the headline comparison."
              : Math.abs(delta) < 0.01
              ? `On the ${dsId} data the 4-qubit head performs the same as the classical head (ΔROC-AUC ${delta > 0 ? "+" : ""}${delta.toFixed(3)}), i.e. no measurable quantum gain - in line with recent large-scale benchmarks.`
              : `On the ${dsId} data the quantum head differs from the classical head by ${delta > 0 ? "+" : ""}${delta.toFixed(3)} ROC-AUC. Repeat across seeds before drawing conclusions.`}
          </p>
          <Link href="/models" className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-brand-700 hover:underline">Compare all models <ArrowRight className="h-4 w-4" /></Link>
        </Card>
        <Card className="p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900"><Database className="h-4 w-4 text-brand-600" /> Data</div>
          <p className="mt-3 text-sm leading-relaxed text-slate-600">
            The main benchmark uses a seeded synthetic grid for full control. A real-data pilot built from ERA5-Land, GloFAS river discharge, Copernicus DEM and NASA POWER
            {hasReal ? " is loaded - use the Synthetic / Real switch in the top bar." : " can be downloaded with scripts/download_real_data.py."}
          </p>
          <Link href="/data" className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-brand-700 hover:underline">Data & provenance <ArrowRight className="h-4 w-4" /></Link>
        </Card>
      </section>
    </div>
  );
}

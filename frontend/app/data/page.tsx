"use client";
import { useState } from "react";
import { CheckCircle2, CircleDashed, ExternalLink } from "lucide-react";
import { useDS } from "@/components/DataSource";
import { Badge, Card, CardHeader, Code, PageTitle } from "@/components/ui";
import { PLANNED_SOURCES } from "@/lib/sources";
import { useJson } from "@/lib/useData";
import type { Manifest } from "@/lib/types";

const EDA = [
  ["rainfall_over_time.png", "Rainfall over time"],
  ["dist_rainfall.png", "Rainfall distribution"],
  ["dist_soil_moisture.png", "Soil moisture distribution"],
  ["dist_water_level.png", "Water level distribution"],
  ["flood_frequency_hist.png", "Flood frequency"],
  ["correlation_matrix.png", "Feature correlation"],
];
const REAL_PREV = [
  ["01_study_area_elevation.png", "Study area & elevation"],
  ["02_rainfall_era5_vs_nasa_power.png", "Two independent rainfall sources"],
  ["03_river_discharge_and_flood_label.png", "River discharge → flood label"],
  ["04_flood_label_snapshots.png", "Flood label through the event"],
  ["05_feature_overview.png", "Model input features"],
];

function Img({ src, caption }: { src: string; caption: string }) {
  const [ok, setOk] = useState(true);
  if (!ok) return null;
  return (
    <figure className="overflow-hidden rounded-xl bg-white ring-1 ring-slate-200">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt={caption} onError={() => setOk(false)} className="w-full" loading="lazy" />
      <figcaption className="border-t border-slate-100 px-3 py-2 text-xs text-slate-500">{caption}</figcaption>
    </figure>
  );
}

export default function DataPage() {
  const { index, dataset } = useDS();
  const { data: man } = useJson<Manifest>(index?.hasRealManifest ? "/data/real_manifest.json" : null);
  const [showAll, setShowAll] = useState(false);
  const downloaded = !!man;
  const sources = man?.sources ?? PLANNED_SOURCES;
  const c = man?.dataset;

  return (
    <div>
      <PageTitle
        title="Data & provenance"
        subtitle="Where every number comes from: real public datasets, what was downloaded and when, and exactly how the flood label is defined."
        right={downloaded ? <Badge tone="green">Real data downloaded</Badge> : <Badge tone="amber">Real data not downloaded yet</Badge>}
      />

      {!downloaded && (
        <Card className="mb-6 border-amber-200 bg-amber-50/50 p-5">
          <div className="text-sm font-semibold text-amber-900">Real data has not been downloaded on this machine yet</div>
          <p className="mt-1 text-sm text-amber-800">Run the downloader once (about 5–15 minutes, no API key needed). This page then fills in with the download log and previews.</p>
          <div className="mt-3"><Code>python scripts/download_real_data.py</Code></div>
        </Card>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        {sources.map((s) => (
          <Card key={s.id} className="p-5">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="text-sm font-semibold text-slate-900">{s.name}</div>
                <div className="text-xs text-slate-500">{s.provider}</div>
              </div>
              {downloaded ? <Badge tone="green"><CheckCircle2 className="mr-1 h-3 w-3" />downloaded</Badge> : <Badge><CircleDashed className="mr-1 h-3 w-3" />planned</Badge>}
            </div>
            <dl className="mt-3 grid grid-cols-[90px_1fr] gap-y-1 text-xs">
              <dt className="text-slate-400">Variables</dt><dd className="text-slate-700">{s.variables}</dd>
              <dt className="text-slate-400">Resolution</dt><dd className="text-slate-700">{s.resolution}</dd>
              <dt className="text-slate-400">Licence</dt><dd className="text-slate-700">{s.licence}</dd>
              <dt className="text-slate-400">Cite</dt><dd className="text-slate-700">{s.citation}</dd>
            </dl>
            <a href={s.url} target="_blank" rel="noreferrer" className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-brand-700 hover:underline">
              Documentation <ExternalLink className="h-3 w-3" />
            </a>
          </Card>
        ))}
      </div>

      {man && c && (
        <>
          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            <Card>
              <CardHeader title="Study area & dataset" subtitle={c.region_name} />
              <dl className="grid grid-cols-[130px_1fr] gap-y-2 p-5 text-sm">
                <dt className="text-slate-500">Bounding box</dt><dd>lat {c.bbox.lat_min}–{c.bbox.lat_max}, lon {c.bbox.lon_min}–{c.bbox.lon_max}</dd>
                <dt className="text-slate-500">Study period</dt><dd>{c.period[0]} → {c.period[1]} ({c.n_days} days)</dd>
                <dt className="text-slate-500">Grid</dt><dd>{c.rows} × {c.cols} = {c.n_nodes} cells</dd>
                <dt className="text-slate-500">Event</dt><dd>{c.event_name} ({c.event_window[0]} → {c.event_window[1]})</dd>
                <dt className="text-slate-500">Threshold baseline</dt><dd>{c.baseline[0]} → {c.baseline[1]}</dd>
                <dt className="text-slate-500">Flagged cell-days</dt>
                <dd>{(c.label_rate.overall * 100).toFixed(1)}% overall · train {(c.label_rate.train * 100).toFixed(1)}% · val {(c.label_rate.val * 100).toFixed(1)}% · test {(c.label_rate.test * 100).toFixed(1)}%</dd>
                <dt className="text-slate-500">Retrieved</dt><dd>{man.generated_utc.replace("T", " ").replace("+00:00", " UTC")}</dd>
              </dl>
            </Card>
            <Card>
              <CardHeader title="How the flood label is defined" subtitle="Be precise: this is a proxy, not an observed flood map." />
              <div className="space-y-4 p-5 text-sm leading-relaxed text-slate-700">
                <p>{c.label_definition}</p>
                {Object.keys(man.validation).length > 0 && (
                  <div className="rounded-xl bg-emerald-50 p-4 ring-1 ring-emerald-200">
                    <div className="text-xs font-semibold uppercase tracking-wide text-emerald-800">Cross-check of two independent sources</div>
                    <p className="mt-1 text-sm text-emerald-900">
                      Daily rainfall from ERA5-Land vs NASA POWER correlates at <b>r = {man.validation.pearson_r_domain_mean_rainfall}</b>
                      {man.validation.rmse_mm_per_day != null && <> (RMSE {man.validation.rmse_mm_per_day} mm/day over {man.validation.n_days_compared} days)</>}.
                    </p>
                  </div>
                )}
              </div>
            </Card>
          </div>

          <Card className="mt-6">
            <CardHeader title="Preview figures (generated from the downloaded data)" />
            <div className="grid gap-4 p-5 md:grid-cols-2">
              {REAL_PREV.map(([f, cap]) => <Img key={f} src={`/data/real_preview/${f}`} caption={cap} />)}
            </div>
          </Card>

          <Card className="mt-6">
            <CardHeader title="Download log" subtitle={`${man.requests.length} API requests — each with timestamp and SHA-256 of the raw response (kept in data/real/raw/api_cache)`}
              right={<button onClick={() => setShowAll((s) => !s)} className="rounded-md bg-slate-100 px-3 py-1.5 text-xs text-slate-700 hover:bg-slate-200">{showAll ? "show fewer" : `show all ${man.requests.length}`}</button>} />
            <div className="overflow-x-auto p-3">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-500"><tr className="border-b"><th className="px-2 py-2">Source</th><th>Request</th><th>Retrieved (UTC)</th><th className="text-right">KB</th><th className="pl-4">SHA-256</th></tr></thead>
                <tbody>
                  {(showAll ? man.requests : man.requests.slice(0, 8)).map((r, i) => (
                    <tr key={i} className="border-b border-slate-100 align-top">
                      <td className="px-2 py-1.5 font-medium">{r.tag}</td>
                      <td className="max-w-[360px] truncate py-1.5 font-mono text-[10px] text-slate-500" title={r.url}>{r.url}</td>
                      <td className="whitespace-nowrap py-1.5">{r.retrieved_utc.slice(0, 19).replace("T", " ")}</td>
                      <td className="py-1.5 text-right tabular-nums">{(r.bytes / 1024).toFixed(0)}</td>
                      <td className="py-1.5 pl-4 font-mono text-[10px] text-slate-500">{r.sha256.slice(0, 16)}…</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card className="mt-6">
            <CardHeader title="Files in data/real" subtitle="Everything the downloader wrote, with checksums in manifest.json" />
            <ul className="divide-y divide-slate-100 p-2 text-xs">
              {man.files.map((f) => (
                <li key={f.path} className="flex items-center justify-between gap-4 px-3 py-2">
                  <span className="font-mono text-slate-700">{f.path}</span>
                  <span className="tabular-nums text-slate-400">{(f.bytes / 1024).toFixed(0)} KB</span>
                </li>
              ))}
            </ul>
          </Card>

          <Card className="mt-6 border-amber-200">
            <CardHeader title="Limitations (state these openly)" />
            <ul className="list-disc space-y-1.5 p-5 pl-9 text-sm text-slate-700">
              {man.limitations.map((l, i) => <li key={i}>{l}</li>)}
            </ul>
          </Card>
        </>
      )}

      <Card className="mt-6">
        <CardHeader title="Synthetic vs. real data in this project" />
        <div className="overflow-x-auto p-3">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-slate-500"><tr className="border-b"><th className="px-3 py-2"></th><th>Synthetic</th><th>Real (Kerala 2018 pilot)</th></tr></thead>
            <tbody className="[&_td]:px-3 [&_td]:py-2 [&_tr]:border-b [&_tr]:border-slate-100 align-top">
              <tr><td className="font-medium">Origin</td><td>Seeded generator in <code>src/data</code></td><td>Public APIs (ERA5-Land, GloFAS, Copernicus DEM, NASA POWER)</td></tr>
              <tr><td className="font-medium">Grid</td><td>20 × 20, 90 days</td><td>{c ? `${c.rows} × ${c.cols}, ${c.n_days} days` : "10 × 10, 153 days (default)"}</td></tr>
              <tr><td className="font-medium">Inputs</td><td>rain, soil moisture, water level, NDVI, SAR</td><td>rain, soil moisture, river discharge, temperature, ET0</td></tr>
              <tr><td className="font-medium">Label</td><td>Bernoulli draw from a logistic risk score</td><td>River discharge above the cell's p95 baseline (proxy)</td></tr>
              <tr><td className="font-medium">Purpose</td><td>Controlled, reproducible benchmark of the quantum head</td><td>Pilot to check the pipeline on real hydro-meteorology</td></tr>
            </tbody>
          </table>
        </div>
      </Card>

      {dataset?.kind === "synthetic" && (
        <Card className="mt-6">
          <CardHeader title="Exploratory analysis (synthetic dataset)" />
          <div className="grid gap-4 p-5 sm:grid-cols-2 lg:grid-cols-3">
            {EDA.map(([f, cap]) => <Img key={f} src={`/data/figures/${f}`} caption={cap} />)}
          </div>
        </Card>
      )}
    </div>
  );
}
